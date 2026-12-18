"""SQLite Crash-Safe Persistent Replay Protection and Device State Store.

Backed by SQLite in WAL mode for crash safety and concurrent access.
Maintains three tables:
- devices: enrolled sender identities, public keys, lifecycle status, baseline RTT
- used_nonces: monotonic/unique nonce ledger for replay rejection across restarts
- sender_history: recent risk/outcome telemetry for Stage 1 context assessment
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

VALID_DEVICE_STATUSES = ("ACTIVE", "PROVISIONAL", "REVOKED")
_SUCCESS_OUTCOMES = frozenset({"ALLOW", "ALLOWED", "OK", "PASS", "SUCCESS", "ACCEPT", "ACCEPTED"})


class NonceStoreError(Exception):
    """Base exception for persistent security state errors."""


class ReplayError(NonceStoreError):
    """Raised when a duplicate nonce is detected."""


class FreshnessError(NonceStoreError):
    """Raised when a packet timestamp exceeds the permitted clock-skew window."""


class DeviceNotFoundError(NonceStoreError):
    """Raised when referencing an unregistered sender_id."""


class NonceStore:
    """Persistent SQLite-backed replay ledger, device registry, and sender telemetry store."""

    def __init__(self, db_path: str | Path = "security_state.db", timeout_sec: float = 10.0) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self.db_path,
            timeout=timeout_sec,
            isolation_level=None,  # Explicit transaction control
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA busy_timeout=5000;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS devices (
                    sender_id TEXT PRIMARY KEY,
                    pubkey_hex TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('ACTIVE','PROVISIONAL','REVOKED')),
                    baseline_rtt_ms REAL,
                    enrolled_at REAL
                );

                CREATE TABLE IF NOT EXISTS used_nonces (
                    nonce_hex TEXT PRIMARY KEY,
                    sender_id TEXT NOT NULL,
                    packet_ts REAL NOT NULL,
                    recorded_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sender_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sender_id TEXT NOT NULL,
                    event_ts REAL NOT NULL,
                    outcome TEXT NOT NULL,
                    risk_score REAL
                );

                CREATE INDEX IF NOT EXISTS idx_used_nonces_sender
                    ON used_nonces (sender_id);

                CREATE INDEX IF NOT EXISTS idx_sender_history_sender_ts
                    ON sender_history (sender_id, event_ts);
                """
            )

    def close(self) -> None:
        """Close the underlying SQLite connection safely."""
        with self._lock:
            if getattr(self, "_conn", None) is not None:
                self._conn.close()
                self._conn = None  # type: ignore[assignment]

    def __enter__(self) -> "NonceStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    # ------------------------------------------------------------------ Devices
    def register_device(
        self,
        sender_id: str,
        pubkey_hex: str,
        status: str = "ACTIVE",
        baseline_rtt_ms: Optional[float] = None,
        enrolled_at: Optional[float] = None,
    ) -> dict[str, Any]:
        """Enroll or update a device identity in the persistent registry."""
        if not sender_id:
            raise ValueError("sender_id must be non-empty.")
        if not pubkey_hex:
            raise ValueError("pubkey_hex must be non-empty.")
        if status not in VALID_DEVICE_STATUSES:
            raise ValueError(f"status must be one of {VALID_DEVICE_STATUSES}, got {status!r}.")

        ts = time.time() if enrolled_at is None else float(enrolled_at)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT INTO devices (sender_id, pubkey_hex, status, baseline_rtt_ms, enrolled_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(sender_id) DO UPDATE SET
                        pubkey_hex = excluded.pubkey_hex,
                        status = excluded.status,
                        baseline_rtt_ms = excluded.baseline_rtt_ms,
                        enrolled_at = excluded.enrolled_at
                    """,
                    (sender_id, pubkey_hex, status, baseline_rtt_ms, ts),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

        return self.get_device(sender_id)  # type: ignore[return-value]

    def set_device_status(self, sender_id: str, status: str) -> None:
        """Transition a registered device to ACTIVE, PROVISIONAL, or REVOKED."""
        if status not in VALID_DEVICE_STATUSES:
            raise ValueError(f"status must be one of {VALID_DEVICE_STATUSES}, got {status!r}.")

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    "UPDATE devices SET status = ? WHERE sender_id = ?",
                    (status, sender_id),
                )
                if cur.rowcount == 0:
                    self._conn.execute("ROLLBACK")
                    raise DeviceNotFoundError(f"Device {sender_id!r} is not registered.")
                self._conn.execute("COMMIT")
            except DeviceNotFoundError:
                raise
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_device(self, sender_id: str) -> Optional[dict[str, Any]]:
        """Fetch a device record by sender_id, or None if not enrolled."""
        with self._lock:
            row = self._conn.execute(
                "SELECT sender_id, pubkey_hex, status, baseline_rtt_ms, enrolled_at FROM devices WHERE sender_id = ?",
                (sender_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def list_devices(self) -> list[dict[str, Any]]:
        """List all enrolled devices."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT sender_id, pubkey_hex, status, baseline_rtt_ms, enrolled_at FROM devices ORDER BY sender_id"
            ).fetchall()
            return [dict(r) for r in rows]

    # -------------------------------------------------------------- Replay Guard
    def check_and_record_nonce(
        self,
        nonce_hex: str,
        sender_id: str,
        packet_ts: float,
        max_skew_sec: float = 300.0,
        now_ts: Optional[float] = None,
    ) -> None:
        """Verify timestamp freshness and atomically record a unique nonce.

        Raises:
            FreshnessError: if |now_ts - packet_ts| > max_skew_sec.
            ReplayError: if nonce_hex already exists in used_nonces.
        """
        if not nonce_hex:
            raise ValueError("nonce_hex must be non-empty.")
        if not sender_id:
            raise ValueError("sender_id must be non-empty.")

        current_ts = time.time() if now_ts is None else float(now_ts)
        pkt_ts = float(packet_ts)
        skew = abs(current_ts - pkt_ts)
        if skew > float(max_skew_sec):
            raise FreshnessError(
                f"Packet timestamp skew {skew:.2f}s exceeds max_skew_sec={max_skew_sec:.2f}s."
            )

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT INTO used_nonces (nonce_hex, sender_id, packet_ts, recorded_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (nonce_hex, sender_id, pkt_ts, current_ts),
                )
                self._conn.execute("COMMIT")
            except sqlite3.IntegrityError as exc:
                self._conn.execute("ROLLBACK")
                raise ReplayError(
                    f"Replay detected: nonce {nonce_hex!r} has already been used."
                ) from exc
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------ Context Telemetry
    def record_event(
        self,
        sender_id: str,
        outcome: str,
        risk_score: Optional[float] = None,
        event_ts: Optional[float] = None,
    ) -> int:
        """Persist an admission or security event into sender_history."""
        if not sender_id:
            raise ValueError("sender_id must be non-empty.")
        if not outcome:
            raise ValueError("outcome must be non-empty.")

        ts = time.time() if event_ts is None else float(event_ts)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    """
                    INSERT INTO sender_history (sender_id, event_ts, outcome, risk_score)
                    VALUES (?, ?, ?, ?)
                    """,
                    (sender_id, ts, str(outcome), risk_score),
                )
                self._conn.execute("COMMIT")
                return int(cur.lastrowid)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_recent_failure_rate(
        self,
        sender_id: str,
        window_sec: float = 300.0,
        now_ts: Optional[float] = None,
    ) -> float:
        """Return fraction [0.0, 1.0] of non-success events for sender_id in the lookback window."""
        current_ts = time.time() if now_ts is None else float(now_ts)
        cutoff = current_ts - float(window_sec)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT outcome FROM sender_history
                WHERE sender_id = ? AND event_ts >= ? AND event_ts <= ?
                """,
                (sender_id, cutoff, current_ts),
            ).fetchall()

        total = len(rows)
        if total == 0:
            return 0.0
        failures = sum(1 for r in rows if str(r["outcome"]).strip().upper() not in _SUCCESS_OUTCOMES)
        return failures / total
