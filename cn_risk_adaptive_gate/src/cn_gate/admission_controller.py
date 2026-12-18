"""Mandatory SecurityGate Core + 4-Tier Policy & Admission Controller.

Enforces strict non-bypassable execution sequence:
1. Stage 1 Context Risk Scoring (pre-decryption, never an authorization).
2. Mandatory SecurityGate Core (Ed25519, AES-256-GCM, NonceStore replay/freshness,
   100% full-grid 8x8 watermark, SHA-256 pixel digest). Any failure forces CRITICAL -> quarantine/.
3. Stage 2 Fused Risk Scoring + 4-Tier Policy Routing:
   - LOW      -> dip_inbox/
   - MEDIUM   -> enhanced_forensics/ secondary audit -> promote to dip_inbox/ or escalate to manual_review/
   - HIGH     -> manual_review/ (with spatial diagnostic map + forensic JSON)
   - CRITICAL -> quarantine/
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from .nonce_store import FreshnessError, NonceStore, ReplayError
from .risk_engine import (
    DEFAULT_THRESHOLDS,
    DEFAULT_WEIGHTS,
    Stage1Context,
    Stage2RiskResult,
    compute_stage1_context_risk,
    compute_stage2_fused_risk,
)
from .sxtv2_protocol import ProtocolError, SXTV2Frame, StreamFrameDecoder, canonical_image_id
from .watermark_core import (
    CryptoVerificationError,
    compute_pixel_sha256,
    decode_png_bytes,
    decrypt_and_verify_crypto,
    encode_png_bytes,
    verify_lsb_hmac_watermark,
)


@dataclass(frozen=True)
class AdmissionDecision:
    """Complete audit record for a single packet processed by AdmissionController."""

    sender_id: str
    nonce_hex: str
    mode: str
    security_gate_passed: bool
    failure_reason: Optional[str]
    tier: str
    destination_folder: str
    artifact_path: str
    receipt_path: str
    audit_tag: str
    stage1: Optional[Stage1Context]
    stage2: Optional[Stage2RiskResult]
    watermark_blocks_checked_pct: float
    failed_block_ratio: float


class AdmissionController:
    """Non-bypassable SecurityGate and 4-tier policy router."""

    def __init__(
        self,
        nonce_store: NonceStore,
        runtime_dir: str | Path,
        aes_key: bytes,
        watermark_key: bytes,
        mode: str = "hybrid",
        weights: Sequence[float] = DEFAULT_WEIGHTS,
        thresholds: Tuple[float, float, float] = DEFAULT_THRESHOLDS,
        max_skew_sec: float = 300.0,
        block_size: int = 8,
    ) -> None:
        self.nonce_store = nonce_store
        self.runtime_dir = Path(runtime_dir)
        self.aes_key = bytes(aes_key)
        self.watermark_key = bytes(watermark_key)
        self.mode = mode
        self.weights = tuple(float(w) for w in weights)
        self.thresholds = thresholds
        self.max_skew_sec = float(max_skew_sec)
        self.block_size = int(block_size)

        self.dip_inbox_dir = self.runtime_dir / "dip_inbox"
        self.enhanced_forensics_dir = self.runtime_dir / "enhanced_forensics"
        self.manual_review_dir = self.runtime_dir / "manual_review"
        self.quarantine_dir = self.runtime_dir / "quarantine"
        for d in (
            self.dip_inbox_dir,
            self.enhanced_forensics_dir,
            self.manual_review_dir,
            self.quarantine_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def _quarantine(
        self,
        sender_id: str,
        nonce_hex: str,
        reason: str,
        current_ts: float,
        stage1: Optional[Stage1Context],
        stage2: Optional[Stage2RiskResult] = None,
        watermark_checked_pct: float = 0.0,
        failed_block_ratio: float = 0.0,
        tamper_mask: Optional[np.ndarray] = None,
    ) -> AdmissionDecision:
        if sender_id and sender_id != "unknown":
            self.nonce_store.record_event(
                sender_id=sender_id,
                outcome="QUARANTINE",
                risk_score=1.0,
                event_ts=current_ts,
            )

        safe_nonce = nonce_hex[:16] if nonce_hex else f"ts_{int(current_ts * 1000)}"
        incident_path = self.quarantine_dir / f"{sender_id}_{safe_nonce}_incident.json"
        payload: dict[str, Any] = {
            "timestamp": current_ts,
            "sender_id": sender_id,
            "nonce_hex": nonce_hex,
            "mode": self.mode,
            "tier": "CRITICAL",
            "security_gate_passed": False,
            "failure_reason": reason,
            "watermark_blocks_checked_pct": watermark_checked_pct,
            "failed_block_ratio": failed_block_ratio,
        }
        if stage1 is not None:
            payload["stage1"] = stage1.__dict__
        if stage2 is not None:
            payload["stage2"] = stage2.__dict__
        if tamper_mask is not None:
            payload["failed_block_coords"] = np.argwhere(tamper_mask).tolist()

        incident_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return AdmissionDecision(
            sender_id=sender_id,
            nonce_hex=nonce_hex,
            mode=self.mode,
            security_gate_passed=False,
            failure_reason=reason,
            tier="CRITICAL",
            destination_folder="quarantine",
            artifact_path=str(incident_path),
            receipt_path=str(incident_path),
            audit_tag="QUARANTINED",
            stage1=stage1,
            stage2=stage2,
            watermark_blocks_checked_pct=watermark_checked_pct,
            failed_block_ratio=failed_block_ratio,
        )

    def process_frame(
        self,
        frame_or_bytes: SXTV2Frame | bytes,
        sender_pubkey: Optional[Ed25519PublicKey] = None,
        observed_rtt_ms: Optional[float] = None,
        burst_rate_per_min: float = 0.0,
        now_ts: Optional[float] = None,
    ) -> AdmissionDecision:
        """Process one SXTV2 frame through Stage 1, Mandatory SecurityGate, and Stage 2 routing."""
        current_ts = time.time() if now_ts is None else float(now_ts)

        # Parse wire frame if raw bytes provided
        if isinstance(frame_or_bytes, (bytes, bytearray, memoryview)):
            try:
                frames = StreamFrameDecoder().feed(frame_or_bytes)
                if len(frames) != 1:
                    raise ProtocolError(f"Expected 1 frame, decoded {len(frames)}.")
                frame = frames[0]
            except ProtocolError as exc:
                return self._quarantine("unknown", "", f"Protocol framing error: {exc}", current_ts, None)
        else:
            frame = frame_or_bytes

        hdr = frame.header
        sender_id = str(hdr.get("sender_id", "unknown"))
        nonce_hex = str(hdr.get("nonce_hex", ""))
        packet_ts = float(hdr.get("packet_ts", 0.0))

        # ------------------------------------------------------------------
        # Stage 1: Preliminary Pre-Decryption Context Risk
        # ------------------------------------------------------------------
        device_rec = self.nonce_store.get_device(sender_id)
        recent_fail_rate = self.nonce_store.get_recent_failure_rate(sender_id, window_sec=300.0, now_ts=current_ts)
        baseline_rtt = device_rec.get("baseline_rtt_ms") if device_rec else None
        clock_skew = abs(current_ts - packet_ts)

        stage1 = compute_stage1_context_risk(
            device_record=device_rec,
            recent_failure_rate=recent_fail_rate,
            observed_rtt_ms=observed_rtt_ms,
            baseline_rtt_ms=baseline_rtt,
            clock_skew_sec=clock_skew,
            burst_rate_per_min=burst_rate_per_min,
        )

        # ------------------------------------------------------------------
        # Mandatory SecurityGate Core (NEVER bypassed, regardless of r_ctx)
        # ------------------------------------------------------------------
        if device_rec is None:
            return self._quarantine(sender_id, nonce_hex, "Unregistered sender_id rejected by SecurityGate.", current_ts, stage1)
        if str(device_rec.get("status", "")).upper() == "REVOKED":
            return self._quarantine(sender_id, nonce_hex, "Revoked sender_id rejected by SecurityGate.", current_ts, stage1)

        # Resolve Ed25519 public key from argument or device registry
        pubkey = sender_pubkey
        if pubkey is None and device_rec is not None:
            try:
                pubkey = Ed25519PublicKey.from_public_bytes(bytes.fromhex(device_rec["pubkey_hex"]))
            except Exception:
                pubkey = None
        if pubkey is None:
            return self._quarantine(sender_id, nonce_hex, "Missing or invalid sender Ed25519 public key.", current_ts, stage1)

        # Check 1 & 2: Ed25519 signature + AES-256-GCM AEAD decryption & AAD
        try:
            plaintext_png = decrypt_and_verify_crypto(frame, self.aes_key, pubkey)
        except CryptoVerificationError as exc:
            return self._quarantine(sender_id, nonce_hex, str(exc), current_ts, stage1)

        # Check 3: SQLite NonceStore replay & freshness guard
        try:
            self.nonce_store.check_and_record_nonce(
                nonce_hex=nonce_hex,
                sender_id=sender_id,
                packet_ts=packet_ts,
                max_skew_sec=self.max_skew_sec,
                now_ts=current_ts,
            )
        except (ReplayError, FreshnessError, ValueError) as exc:
            return self._quarantine(sender_id, nonce_hex, str(exc), current_ts, stage1)

        # Decode image and run Check 4: 100% full-grid 8x8 watermark verification
        try:
            image_id = canonical_image_id(hdr)
        except ProtocolError as exc:
            return self._quarantine(sender_id, nonce_hex, str(exc), current_ts, stage1)

        try:
            img_u8 = decode_png_bytes(plaintext_png)
        except Exception as exc:
            return self._quarantine(sender_id, nonce_hex, f"Invalid PNG payload: {exc}", current_ts, stage1)

        wm_valid, failed_ratio, tamper_mask = verify_lsb_hmac_watermark(
            img_u8, self.watermark_key, block_size=self.block_size, image_id=image_id
        )
        if not wm_valid:
            return self._quarantine(
                sender_id,
                nonce_hex,
                f"Watermark verification failed on {failed_ratio * 100:.2f}% of 8x8 blocks.",
                current_ts,
                stage1,
                watermark_checked_pct=100.0,
                failed_block_ratio=failed_ratio,
                tamper_mask=tamper_mask,
            )

        # Check 5: Exact pixel SHA-256 digest verification
        expected_sha = str(hdr.get("pixel_sha256", ""))
        actual_sha = compute_pixel_sha256(img_u8)
        if not expected_sha or actual_sha != expected_sha:
            return self._quarantine(
                sender_id,
                nonce_hex,
                f"Pixel SHA-256 mismatch (expected {expected_sha[:12]}..., got {actual_sha[:12]}...).",
                current_ts,
                stage1,
                watermark_checked_pct=100.0,
                failed_block_ratio=failed_ratio,
            )

        # ------------------------------------------------------------------
        # Stage 2: Post-Verification Risk Fusion & 4-Tier Policy Routing
        # ------------------------------------------------------------------
        stage2 = compute_stage2_fused_risk(
            stage1=stage1,
            decoded_image_u8=img_u8,
            header_dict=hdr,
            mode=self.mode,
            weights=self.weights,
            thresholds=self.thresholds,
            failed_block_ratio=failed_ratio,
        )

        safe_nonce = nonce_hex[:16]
        stem = f"{sender_id}_{safe_nonce}"

        if stage2.tier == "LOW":
            if not stage2.metadata_consistent:
                return self._quarantine(
                    sender_id, nonce_hex, "Metadata dimension mismatch.", current_ts, stage1, stage2, 100.0, failed_ratio
                )
            png_path = self.dip_inbox_dir / f"{stem}.png"
            rcpt_path = self.dip_inbox_dir / f"{stem}_receipt.json"
            png_path.write_bytes(encode_png_bytes(img_u8))
            audit_tag = "BASELINE_PASS" if self.mode == "baseline" else "LOW_RISK_OK"
            rcpt_path.write_text(
                json.dumps({"sender_id": sender_id, "nonce_hex": nonce_hex, "tier": "LOW", "audit_tag": audit_tag, "stage2": stage2.__dict__}, indent=2),
                encoding="utf-8",
            )
            self.nonce_store.record_event(sender_id, "ALLOW", risk_score=stage2.r_fused, event_ts=current_ts)
            return AdmissionDecision(
                sender_id, nonce_hex, self.mode, True, None, "LOW", "dip_inbox",
                str(png_path), str(rcpt_path), audit_tag, stage1, stage2, 100.0, failed_ratio,
            )

        if stage2.tier == "MEDIUM":
            ef_png = self.enhanced_forensics_dir / f"{stem}.png"
            ef_png.write_bytes(encode_png_bytes(img_u8))
            # Secondary forensic cross-audit: LSB histogram balance & metadata consistency
            secondary_clean = stage2.metadata_consistent and (0.40 <= stage2.lsb_ones_ratio <= 0.60)
            if secondary_clean:
                png_path = self.dip_inbox_dir / f"{stem}.png"
                rcpt_path = self.dip_inbox_dir / f"{stem}_receipt.json"
                png_path.write_bytes(ef_png.read_bytes())
                rcpt_path.write_text(
                    json.dumps({"sender_id": sender_id, "nonce_hex": nonce_hex, "tier": "MEDIUM", "audit_tag": "ENHANCED_OK", "stage2": stage2.__dict__}, indent=2),
                    encoding="utf-8",
                )
                self.nonce_store.record_event(sender_id, "ALLOW", risk_score=stage2.r_fused, event_ts=current_ts)
                return AdmissionDecision(
                    sender_id, nonce_hex, self.mode, True, None, "MEDIUM", "dip_inbox",
                    str(png_path), str(rcpt_path), "ENHANCED_OK", stage1, stage2, 100.0, failed_ratio,
                )
            else:
                mr_path = self.manual_review_dir / f"{stem}_forensic.json"
                mr_path.write_text(
                    json.dumps({"sender_id": sender_id, "nonce_hex": nonce_hex, "tier": "MEDIUM", "audit_tag": "ENHANCED_ESCALATED", "stage2": stage2.__dict__}, indent=2),
                    encoding="utf-8",
                )
                self.nonce_store.record_event(sender_id, "MANUAL_REVIEW", risk_score=stage2.r_fused, event_ts=current_ts)
                return AdmissionDecision(
                    sender_id, nonce_hex, self.mode, True, None, "MEDIUM", "manual_review",
                    str(ef_png), str(mr_path), "ENHANCED_ESCALATED", stage1, stage2, 100.0, failed_ratio,
                )

        if stage2.tier == "HIGH":
            mr_png = self.manual_review_dir / f"{stem}.png"
            mr_json = self.manual_review_dir / f"{stem}_forensic.json"
            mr_png.write_bytes(encode_png_bytes(img_u8))
            mr_json.write_text(
                json.dumps(
                    {
                        "sender_id": sender_id,
                        "nonce_hex": nonce_hex,
                        "tier": "HIGH",
                        "audit_tag": "HELD_MANUAL_REVIEW",
                        "stage1": stage1.__dict__,
                        "stage2": stage2.__dict__,
                        "tamper_map_shape": list(tamper_mask.shape),
                        "failed_block_coords": np.argwhere(tamper_mask).tolist(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            self.nonce_store.record_event(sender_id, "MANUAL_REVIEW", risk_score=stage2.r_fused, event_ts=current_ts)
            return AdmissionDecision(
                sender_id, nonce_hex, self.mode, True, None, "HIGH", "manual_review",
                str(mr_png), str(mr_json), "HELD_MANUAL_REVIEW", stage1, stage2, 100.0, failed_ratio,
            )

        # CRITICAL tier from Stage 2 score (R >= tau_3)
        return self._quarantine(
            sender_id,
            nonce_hex,
            f"Fused risk score {stage2.r_fused:.4f} >= CRITICAL threshold {self.thresholds[2]}.",
            current_ts,
            stage1,
            stage2,
            100.0,
            failed_ratio,
        )
