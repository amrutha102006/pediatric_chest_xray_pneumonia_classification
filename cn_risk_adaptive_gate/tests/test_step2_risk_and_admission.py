"""Automated test suite for Step 2: Watermark Core, Two-Stage Risk Engine, and 4-Tier Admission."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PACKAGE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_gate import (  # noqa: E402
    VALID_RISK_MODES,
    AdmissionController,
    NonceStore,
    StreamFrameDecoder,
    compute_pixel_sha256,
    embed_lsb_hmac_watermark,
    encode_png_bytes,
    pack_frame,
    pack_signed_encrypted_frame,
    verify_lsb_hmac_watermark,
)


def _synthetic_xray(h: int = 128, w: int = 128, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(30, 210, size=(h, w), dtype=np.uint8)
    return base


class TestStep2RiskAndAdmission(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        self.db_path = self.root / "security_state.db"
        self.runtime_dir = self.root / "runtime_gate_dirs"
        self.aes_key = os.urandom(32)
        self.wm_key = os.urandom(32)
        self.priv = Ed25519PrivateKey.generate()
        self.pub = self.priv.public_key()
        self.pub_hex = self.pub.public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
        self.now_ts = 1_796_250_000.0

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _build_signed_packet(
        self,
        sender_id: str,
        nonce_hex: str,
        packet_ts: float,
        img_wm: np.ndarray,
        priv_key: Ed25519PrivateKey | None = None,
        image_id: str | None = None,
    ) -> bytes:
        png_bytes = encode_png_bytes(img_wm)
        uid = image_id or nonce_hex
        header = {
            "sender_id": sender_id,
            "nonce_hex": nonce_hex,
            "image_id": uid,
            "packet_ts": packet_ts,
            "height": int(img_wm.shape[0]),
            "width": int(img_wm.shape[1]),
            "pixel_sha256": compute_pixel_sha256(img_wm),
        }
        return pack_signed_encrypted_frame(header, png_bytes, self.aes_key, priv_key or self.priv)

    def test_clean_lan_active_device_low_risk_inbox(self) -> None:
        img = embed_lsb_hmac_watermark(_synthetic_xray(), self.wm_key, image_id="scan-lan-01")
        wire = self._build_signed_packet("xray-lan-01", "11" * 12, self.now_ts - 0.5, img, image_id="scan-lan-01")
        with NonceStore(self.db_path) as store:
            store.register_device("xray-lan-01", self.pub_hex, status="ACTIVE", baseline_rtt_ms=10.0)
            ctrl = AdmissionController(store, self.runtime_dir, self.aes_key, self.wm_key, mode="hybrid")
            dec = ctrl.process_frame(wire, observed_rtt_ms=12.0, burst_rate_per_min=3.0, now_ts=self.now_ts)

        self.assertTrue(dec.security_gate_passed)
        self.assertEqual(dec.tier, "LOW")
        self.assertEqual(dec.destination_folder, "dip_inbox")
        self.assertEqual(dec.watermark_blocks_checked_pct, 100.0)
        self.assertEqual(dec.failed_block_ratio, 0.0)
        self.assertTrue(Path(dec.artifact_path).exists())

    def test_benign_wan_rtt_not_falsely_escalated(self) -> None:
        img = embed_lsb_hmac_watermark(_synthetic_xray(seed=11), self.wm_key, image_id="scan-wan-01")
        wire = self._build_signed_packet("xray-wan-01", "22" * 12, self.now_ts - 1.0, img, image_id="scan-wan-01")
        with NonceStore(self.db_path) as store:
            store.register_device("xray-wan-01", self.pub_hex, status="ACTIVE", baseline_rtt_ms=10.0)
            ctrl = AdmissionController(store, self.runtime_dir, self.aes_key, self.wm_key, mode="hybrid")
            dec = ctrl.process_frame(wire, observed_rtt_ms=30.0, burst_rate_per_min=5.0, now_ts=self.now_ts)

        self.assertEqual(dec.tier, "LOW")
        self.assertEqual(dec.destination_folder, "dip_inbox")
        self.assertEqual(dec.stage1.r_net, 0.0)  # type: ignore[union-attr]

    def test_provisional_device_medium_enhanced_forensics_promoted(self) -> None:
        img = embed_lsb_hmac_watermark(_synthetic_xray(seed=19), self.wm_key, image_id="scan-prov-01")
        wire = self._build_signed_packet("xray-prov-01", "33" * 12, self.now_ts - 90.0, img, image_id="scan-prov-01")
        with NonceStore(self.db_path) as store:
            store.register_device("xray-prov-01", self.pub_hex, status="PROVISIONAL", baseline_rtt_ms=12.0)
            ctrl = AdmissionController(store, self.runtime_dir, self.aes_key, self.wm_key, mode="hybrid")
            dec = ctrl.process_frame(wire, observed_rtt_ms=15.0, burst_rate_per_min=2.0, now_ts=self.now_ts)

        self.assertTrue(dec.security_gate_passed)
        self.assertEqual(dec.tier, "MEDIUM")
        self.assertEqual(dec.destination_folder, "dip_inbox")
        self.assertEqual(dec.audit_tag, "ENHANCED_OK")
        self.assertTrue((self.runtime_dir / "enhanced_forensics" / "xray-prov-01_3333333333333333.png").exists())

    def test_high_failure_burst_context_routed_to_manual_review(self) -> None:
        img = embed_lsb_hmac_watermark(_synthetic_xray(seed=23), self.wm_key, image_id="scan-burst-01")
        wire = self._build_signed_packet("xray-burst-01", "44" * 12, self.now_ts - 150.0, img, image_id="scan-burst-01")
        with NonceStore(self.db_path) as store:
            store.register_device("xray-burst-01", self.pub_hex, status="PROVISIONAL", baseline_rtt_ms=10.0)
            for idx in range(4):
                store.record_event("xray-burst-01", "QUARANTINE", risk_score=0.95, event_ts=self.now_ts - (idx + 1) * 10.0)
            ctrl = AdmissionController(store, self.runtime_dir, self.aes_key, self.wm_key, mode="hybrid")
            dec = ctrl.process_frame(wire, observed_rtt_ms=650.0, burst_rate_per_min=100.0, now_ts=self.now_ts)

        self.assertTrue(dec.security_gate_passed)
        self.assertEqual(dec.tier, "HIGH")
        self.assertEqual(dec.destination_folder, "manual_review")
        self.assertFalse((self.runtime_dir / "dip_inbox" / "xray-burst-01_4444444444444444.png").exists())
        self.assertTrue(Path(dec.receipt_path).exists())

    def test_localized_16x16_tamper_caught_with_zero_context_risk(self) -> None:
        img_wm = embed_lsb_hmac_watermark(_synthetic_xray(seed=31), self.wm_key, image_id="scan-patch-01")
        tampered = img_wm.copy()
        tampered[40:56, 40:56] = np.clip(tampered[40:56, 40:56].astype(int) + 40, 0, 255).astype(np.uint8)
        # Even if attacker recomputed pixel_sha256 for the tampered image, 100% watermark check catches it!
        wire = self._build_signed_packet("xray-lan-02", "55" * 12, self.now_ts, tampered, image_id="scan-patch-01")

        with NonceStore(self.db_path) as store:
            store.register_device("xray-lan-02", self.pub_hex, status="ACTIVE", baseline_rtt_ms=10.0)
            ctrl = AdmissionController(store, self.runtime_dir, self.aes_key, self.wm_key, mode="hybrid")
            dec = ctrl.process_frame(wire, observed_rtt_ms=10.0, burst_rate_per_min=1.0, now_ts=self.now_ts)

        self.assertFalse(dec.security_gate_passed)
        self.assertEqual(dec.stage1.r_ctx, 0.0)  # type: ignore[union-attr]
        self.assertEqual(dec.tier, "CRITICAL")
        self.assertEqual(dec.destination_folder, "quarantine")
        self.assertEqual(dec.watermark_blocks_checked_pct, 100.0)
        self.assertGreater(dec.failed_block_ratio, 0.0)

    def test_crypto_bitflip_bad_signature_and_replay_forced_critical(self) -> None:
        img_wm = embed_lsb_hmac_watermark(_synthetic_xray(seed=37), self.wm_key, image_id="scan-sec-01")
        wire = self._build_signed_packet("xray-sec-01", "66" * 12, self.now_ts, img_wm, image_id="scan-sec-01")
        frame = StreamFrameDecoder().feed(wire)[0]

        with NonceStore(self.db_path) as store:
            store.register_device("xray-sec-01", self.pub_hex, status="ACTIVE", baseline_rtt_ms=10.0)
            ctrl = AdmissionController(store, self.runtime_dir, self.aes_key, self.wm_key, mode="hybrid")

            # 1. Ciphertext bit-flip
            bad_cipher = bytearray(frame.ciphertext)
            bad_cipher[len(bad_cipher) // 2] ^= 0xFF
            dec_flip = ctrl.process_frame(pack_frame(frame.header, bytes(bad_cipher), frame.signature), now_ts=self.now_ts)
            self.assertEqual(dec_flip.tier, "CRITICAL")
            self.assertEqual(dec_flip.destination_folder, "quarantine")

            # 2. Bad Ed25519 signature
            bad_sig = bytearray(frame.signature)
            bad_sig[0] ^= 0xFF
            dec_sig = ctrl.process_frame(pack_frame(frame.header, frame.ciphertext, bytes(bad_sig)), now_ts=self.now_ts)
            self.assertEqual(dec_sig.tier, "CRITICAL")
            self.assertEqual(dec_sig.destination_folder, "quarantine")

            # 3. Valid first transmission succeeds, then replay fails
            dec_ok = ctrl.process_frame(wire, now_ts=self.now_ts)
            self.assertTrue(dec_ok.security_gate_passed)
            dec_replay = ctrl.process_frame(wire, now_ts=self.now_ts + 1.0)
            self.assertFalse(dec_replay.security_gate_passed)
            self.assertEqual(dec_replay.tier, "CRITICAL")
            self.assertEqual(dec_replay.destination_folder, "quarantine")

    def test_all_four_modes_run_cleanly_on_identical_inputs(self) -> None:
        img_wm = embed_lsb_hmac_watermark(_synthetic_xray(seed=41), self.wm_key, image_id="scan-modes-01")
        all_valid, ratio, _ = verify_lsb_hmac_watermark(img_wm, self.wm_key, image_id="scan-modes-01")
        self.assertTrue(all_valid)
        self.assertEqual(ratio, 0.0)

        for idx, mode in enumerate(VALID_RISK_MODES):
            sub_dir = self.root / f"rt_{mode}"
            db = self.root / f"db_{mode}.db"
            wire = self._build_signed_packet("xray-mode-01", f"{idx + 70:02x}" * 12, self.now_ts - 90.0, img_wm, image_id="scan-modes-01")
            with NonceStore(db) as store:
                store.register_device("xray-mode-01", self.pub_hex, status="PROVISIONAL", baseline_rtt_ms=10.0)
                ctrl = AdmissionController(store, sub_dir, self.aes_key, self.wm_key, mode=mode)
                dec = ctrl.process_frame(wire, observed_rtt_ms=25.0, burst_rate_per_min=5.0, now_ts=self.now_ts)
                self.assertTrue(dec.security_gate_passed)
                self.assertEqual(dec.mode, mode)

    def test_holliman_memon_collage_splice_rejected(self) -> None:
        host_wm = embed_lsb_hmac_watermark(_synthetic_xray(seed=51), self.wm_key, image_id="scan-host-A")
        donor_wm = embed_lsb_hmac_watermark(_synthetic_xray(seed=52), self.wm_key, image_id="scan-donor-B")
        # Splice donor 48x48 8x8-aligned region at identical (b_r, b_c) coordinates
        collage = host_wm.copy()
        collage[32:80, 32:80] = donor_wm[32:80, 32:80]
        # Attacker holds valid AES, Ed25519, and SHA-256 capabilities
        wire = self._build_signed_packet("xray-lan-03", "88" * 12, self.now_ts, collage, image_id="scan-host-A")
        with NonceStore(self.db_path) as store:
            store.register_device("xray-lan-03", self.pub_hex, status="ACTIVE", baseline_rtt_ms=10.0)
            ctrl = AdmissionController(store, self.runtime_dir, self.aes_key, self.wm_key, mode="hybrid")
            dec = ctrl.process_frame(wire, observed_rtt_ms=10.0, burst_rate_per_min=1.0, now_ts=self.now_ts)

        self.assertFalse(dec.security_gate_passed)
        self.assertEqual(dec.tier, "CRITICAL")
        self.assertEqual(dec.destination_folder, "quarantine")
        self.assertGreater(dec.failed_block_ratio, 0.0)

        with self.assertRaises(ValueError):
            embed_lsb_hmac_watermark(_synthetic_xray(seed=53), self.wm_key, image_id="")
        with self.assertRaises(ValueError):
            verify_lsb_hmac_watermark(host_wm, self.wm_key, image_id=None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
