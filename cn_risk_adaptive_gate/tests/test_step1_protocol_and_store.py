"""Automated test suite for Step 1: SXTV2 Framing Protocol & SQLite Nonce/Device Store."""

from __future__ import annotations

import os
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PACKAGE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_gate.nonce_store import (  # noqa: E402
    DeviceNotFoundError,
    FreshnessError,
    NonceStore,
    ReplayError,
)
from cn_gate.sxtv2_protocol import (  # noqa: E402
    MAGIC,
    PREFIX_FORMAT,
    PREFIX_SIZE,
    ProtocolError,
    SXTV2Frame,
    StreamFrameDecoder,
    measure_wire_overhead,
    pack_frame,
    read_frame_from_socket,
)


def _tcp_socket_pair() -> tuple[socket.socket, socket.socket]:
    """Create a connected IPv4 TCP socket pair on localhost."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]

    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client.connect(("127.0.0.1", port))
    server_conn, _ = listener.accept()
    listener.close()
    return client, server_conn


class TestSXTV2Protocol(unittest.TestCase):
    def setUp(self) -> None:
        self.sample_header = {
            "sender_id": "edge-xray-01",
            "nonce_hex": "00112233445566778899aabbccddeeff",
            "packet_ts": 1796215200.125,
            "seq": 42,
        }
        self.sample_cipher = os.urandom(4096 + 16)
        self.sample_sig = os.urandom(64)

    def test_pack_unpack_roundtrip_socket(self) -> None:
        wire = pack_frame(self.sample_header, self.sample_cipher, self.sample_sig)
        self.assertEqual(wire[:4], MAGIC)
        self.assertEqual(len(wire[:PREFIX_SIZE]), 16)

        client, server = _tcp_socket_pair()
        try:
            def _send():
                client.sendall(wire)
                client.shutdown(socket.SHUT_WR)

            t = threading.Thread(target=_send, daemon=True)
            t.start()
            frame = read_frame_from_socket(server)
            t.join(timeout=5)
        finally:
            client.close()
            server.close()

        self.assertIsInstance(frame, SXTV2Frame)
        self.assertEqual(frame.header, self.sample_header)
        self.assertEqual(frame.ciphertext, self.sample_cipher)
        self.assertEqual(frame.signature, self.sample_sig)

    def test_byte_by_byte_trickle_partial_reads(self) -> None:
        wire = pack_frame(self.sample_header, self.sample_cipher, self.sample_sig)

        # 1. StreamFrameDecoder 1-byte feed
        decoder = StreamFrameDecoder()
        decoded: list[SXTV2Frame] = []
        for i in range(len(wire)):
            decoded.extend(decoder.feed(wire[i : i + 1]))
        self.assertEqual(len(decoded), 1)
        self.assertEqual(decoded[0].header, self.sample_header)
        self.assertEqual(decoded[0].ciphertext, self.sample_cipher)
        self.assertEqual(decoded[0].signature, self.sample_sig)
        self.assertEqual(decoder.pending_bytes, 0)

        # 2. Real TCP socket receiving tiny fragmented chunks (1..7 bytes)
        client, server = _tcp_socket_pair()
        try:
            def _trickle():
                idx = 0
                step = 1
                while idx < len(wire):
                    end = min(len(wire), idx + step)
                    client.sendall(wire[idx:end])
                    idx = end
                    step = (step % 7) + 1
                    time.sleep(0.0002)
                client.shutdown(socket.SHUT_WR)

            t = threading.Thread(target=_trickle, daemon=True)
            t.start()
            frame = read_frame_from_socket(server)
            t.join(timeout=10)
        finally:
            client.close()
            server.close()

        self.assertEqual(frame.header, self.sample_header)
        self.assertEqual(frame.ciphertext, self.sample_cipher)
        self.assertEqual(frame.signature, self.sample_sig)

    def test_coalesced_back_to_back_frames(self) -> None:
        hdr1 = {"sender_id": "node-a", "seq": 1}
        hdr2 = {"sender_id": "node-b", "seq": 2}
        c1, s1 = b"\x01" * 128, b"\xaa" * 64
        c2, s2 = b"\x02" * 256, b"\xbb" * 64
        wire1 = pack_frame(hdr1, c1, s1)
        wire2 = pack_frame(hdr2, c2, s2)
        trailing_partial = pack_frame({"sender_id": "node-c", "seq": 3}, b"\x03" * 64, b"\xcc" * 64)[:25]

        # Stream decoder with coalesced + trailing partial frame
        decoder = StreamFrameDecoder()
        frames = decoder.feed(wire1 + wire2 + trailing_partial)
        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0].header, hdr1)
        self.assertEqual(frames[1].header, hdr2)
        self.assertEqual(decoder.pending_bytes, len(trailing_partial))

        # Socket reader sequential calls on coalesced TCP buffer
        client, server = _tcp_socket_pair()
        try:
            client.sendall(wire1 + wire2)
            client.shutdown(socket.SHUT_WR)
            f1 = read_frame_from_socket(server)
            f2 = read_frame_from_socket(server)
        finally:
            client.close()
            server.close()

        self.assertEqual(f1.header, hdr1)
        self.assertEqual(f1.ciphertext, c1)
        self.assertEqual(f2.header, hdr2)
        self.assertEqual(f2.ciphertext, c2)

    def test_malformed_magic_and_truncated_eof(self) -> None:
        bad_stream = b"BAD1" + b"\x00" * 32
        decoder = StreamFrameDecoder()
        with self.assertRaises(ProtocolError):
            decoder.feed(bad_stream)

        client, server = _tcp_socket_pair()
        try:
            client.sendall(b"SXT1\x00\x00\x00\x10")
            client.shutdown(socket.SHUT_WR)
            with self.assertRaises(ProtocolError):
                read_frame_from_socket(server)
        finally:
            client.close()
            server.close()

        # Valid prefix but truncated payload before EOF
        wire = pack_frame(self.sample_header, self.sample_cipher, self.sample_sig)
        client2, server2 = _tcp_socket_pair()
        try:
            client2.sendall(wire[:40])
            client2.shutdown(socket.SHUT_WR)
            with self.assertRaises(ProtocolError):
                read_frame_from_socket(server2)
        finally:
            client2.close()
            server2.close()

    def test_oversized_length_header_rejected_before_allocation(self) -> None:
        # Claim 500 MiB ciphertext in a 16-byte prefix without sending payload
        oversized_prefix = struct.pack(PREFIX_FORMAT, MAGIC, 64, 500 * 1024 * 1024, 64)
        decoder = StreamFrameDecoder(max_payload_bytes=1024 * 1024)
        with self.assertRaises(ProtocolError):
            decoder.feed(oversized_prefix)

        client, server = _tcp_socket_pair()
        try:
            client.sendall(oversized_prefix)
            client.shutdown(socket.SHUT_WR)
            with self.assertRaises(ProtocolError):
                read_frame_from_socket(server, max_payload_bytes=1024 * 1024)
        finally:
            client.close()
            server.close()

    def test_measure_wire_overhead(self) -> None:
        raw_png = os.urandom(120 * 1024)
        metrics = measure_wire_overhead(raw_png, self.sample_header)
        self.assertEqual(metrics["raw_png_bytes"], 120 * 1024)
        self.assertLess(metrics["sxtv2_bytes"], metrics["sxtv1_bytes"])
        self.assertLess(metrics["sxtv2_overhead_pct"], 1.0)
        self.assertGreater(metrics["sxtv1_overhead_pct"], 30.0)


class TestNonceStore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_security_state.db"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_wal_mode_and_nonce_persistence_across_restart(self) -> None:
        now = 1_796_215_200.0
        nonce = "aa" * 12

        store1 = NonceStore(self.db_path)
        mode = store1._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        self.assertEqual(mode.lower(), "wal")

        store1.check_and_record_nonce(nonce, "edge-01", packet_ts=now, max_skew_sec=300.0, now_ts=now)
        with self.assertRaises(ReplayError):
            store1.check_and_record_nonce(nonce, "edge-01", packet_ts=now, max_skew_sec=300.0, now_ts=now)
        store1.close()

        # Simulated server restart: reopen fresh NonceStore instance on same SQLite file
        store2 = NonceStore(self.db_path)
        try:
            with self.assertRaises(ReplayError):
                store2.check_and_record_nonce(
                    nonce, "edge-01", packet_ts=now + 5.0, max_skew_sec=300.0, now_ts=now + 5.0
                )
            # Distinct nonce still succeeds
            store2.check_and_record_nonce(
                "bb" * 12, "edge-01", packet_ts=now + 6.0, max_skew_sec=300.0, now_ts=now + 6.0
            )
        finally:
            store2.close()

    def test_freshness_window_rejection(self) -> None:
        now = 1_796_215_200.0
        with NonceStore(self.db_path) as store:
            with self.assertRaises(FreshnessError):
                store.check_and_record_nonce(
                    "cc" * 12,
                    "edge-01",
                    packet_ts=now - 450.0,
                    max_skew_sec=300.0,
                    now_ts=now,
                )

    def test_device_enrollment_provisional_and_revocation(self) -> None:
        with NonceStore(self.db_path) as store:
            rec = store.register_device(
                sender_id="xray-clinic-07",
                pubkey_hex="1234abcd" * 8,
                status="PROVISIONAL",
                baseline_rtt_ms=14.2,
                enrolled_at=1796215000.0,
            )
            self.assertEqual(rec["status"], "PROVISIONAL")
            self.assertAlmostEqual(rec["baseline_rtt_ms"], 14.2)

            store.set_device_status("xray-clinic-07", "ACTIVE")
            self.assertEqual(store.get_device("xray-clinic-07")["status"], "ACTIVE")  # type: ignore[index]

            store.set_device_status("xray-clinic-07", "REVOKED")
            self.assertEqual(store.get_device("xray-clinic-07")["status"], "REVOKED")  # type: ignore[index]

            with self.assertRaises(DeviceNotFoundError):
                store.set_device_status("unknown-device", "ACTIVE")

        # Verify persistence after restart
        with NonceStore(self.db_path) as store_reopened:
            dev = store_reopened.get_device("xray-clinic-07")
            self.assertIsNotNone(dev)
            self.assertEqual(dev["status"], "REVOKED")  # type: ignore[index]

    def test_sender_history_telemetry(self) -> None:
        now = 1_796_215_200.0
        with NonceStore(self.db_path) as store:
            self.assertEqual(store.get_recent_failure_rate("xray-02", window_sec=300.0, now_ts=now), 0.0)
            # Stale event outside 300s window (ignored)
            store.record_event("xray-02", "BLOCK", risk_score=0.95, event_ts=now - 600.0)
            # 4 recent events inside 300s window: 3 ALLOW, 1 REJECT -> failure rate = 0.25
            store.record_event("xray-02", "ALLOW", risk_score=0.05, event_ts=now - 60.0)
            store.record_event("xray-02", "ALLOW", risk_score=0.08, event_ts=now - 40.0)
            store.record_event("xray-02", "REJECT", risk_score=0.88, event_ts=now - 20.0)
            store.record_event("xray-02", "ALLOW", risk_score=0.10, event_ts=now - 5.0)

            rate = store.get_recent_failure_rate("xray-02", window_sec=300.0, now_ts=now)
            self.assertAlmostEqual(rate, 0.25)


if __name__ == "__main__":
    unittest.main(verbosity=2)
