"""Comprehensive Attack & Transform Suite for Step 3A (Tracks B and H).

Generates deterministic wire-level cryptographic attacks, pixel-level tamper
injections with exact binary ground-truth masks, and geometric/photometric
transforms to characterize fragile LSB-HMAC watermark boundaries honestly.
"""

from __future__ import annotations

import copy
import io
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import cv2
import numpy as np
from PIL import Image
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from .sxtv2_protocol import SXTV2Frame, StreamFrameDecoder, pack_frame
from .watermark_core import (
    compute_pixel_sha256,
    encode_png_bytes,
    pack_signed_encrypted_frame,
)


@dataclass(frozen=True)
class AttackSample:
    """Generated attack/transform sample with exact ground-truth tamper mask."""

    category: str
    attack_name: str
    strength: str
    wire_bytes: bytes
    tampered_image: Optional[np.ndarray]
    gt_mask_px: Optional[np.ndarray]
    sender_pubkey: Any
    expected_tampered: bool = True


def build_clean_wire(
    img_wm: np.ndarray,
    sender_id: str,
    nonce_hex: str,
    packet_ts: float,
    aes_key: bytes,
    priv_key: Ed25519PrivateKey,
    image_id: Optional[str] = None,
) -> tuple[bytes, dict[str, Any]]:
    """Build a valid signed + encrypted SXTV2 wire frame for a watermarked image."""
    uid = image_id.strip() if isinstance(image_id, str) and image_id.strip() else nonce_hex
    hdr = {
        "sender_id": sender_id,
        "nonce_hex": nonce_hex,
        "image_id": uid,
        "packet_ts": float(packet_ts),
        "height": int(img_wm.shape[0]),
        "width": int(img_wm.shape[1]),
        "pixel_sha256": compute_pixel_sha256(img_wm),
    }
    wire = pack_signed_encrypted_frame(hdr, encode_png_bytes(img_wm), aes_key, priv_key)
    return wire, hdr


def apply_pixel_patch(
    img: np.ndarray,
    patch_size: int,
    delta: int = 45,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject a localized square intensity patch and return (tampered_img, gt_mask)."""
    h, w = img.shape
    ps = min(patch_size, h, w)
    if rng is None:
        r0 = max(0, (h - ps) // 2)
        c0 = max(0, (w - ps) // 2)
    else:
        r0 = int(rng.integers(0, max(1, h - ps + 1)))
        c0 = int(rng.integers(0, max(1, w - ps + 1)))
    out = img.copy()
    patch = out[r0 : r0 + ps, c0 : c0 + ps].astype(np.int16)
    # Shift up or down so pixels always change visibly even near 255
    signed_delta = np.where(patch + delta > 255, -delta, delta)
    out[r0 : r0 + ps, c0 : c0 + ps] = np.clip(patch + signed_delta, 0, 255).astype(np.uint8)
    mask = np.zeros((h, w), dtype=bool)
    mask[r0 : r0 + ps, c0 : c0 + ps] = True
    return out, mask


def generate_track_b_attacks(
    img_wm: np.ndarray,
    other_img_wm: np.ndarray,
    sender_id: str,
    nonce_base: str,
    packet_ts: float,
    aes_key: bytes,
    priv_key: Ed25519PrivateKey,
    rogue_priv_key: Ed25519PrivateKey,
    img_id: Optional[str] = None,
) -> list[AttackSample]:
    """Generate all Track B attack categories and photometric/geometric transforms."""
    h, w = img_wm.shape
    pub = priv_key.public_key()
    rogue_pub = rogue_priv_key.public_key()
    host_uid = img_id.strip() if isinstance(img_id, str) and img_id.strip() else f"{nonce_base}_host"
    samples: list[AttackSample] = []

    def _nonce(idx: int) -> str:
        return f"{idx:02x}" + nonce_base[2:]

    def _repack_pixel_attack(
        idx: int,
        cat: str,
        name: str,
        strength: str,
        atk_img: np.ndarray,
        gt_mask: np.ndarray,
    ) -> AttackSample:
        # Attacker modifies pixels and re-signs/re-encrypts (testing 100% watermark defense)
        wire, _ = build_clean_wire(
            atk_img, sender_id, _nonce(idx), packet_ts, aes_key, priv_key, image_id=host_uid
        )
        return AttackSample(cat, name, strength, wire, atk_img, gt_mask, pub, True)

    # 1. Crypto / Protocol attacks
    base_wire, base_hdr = build_clean_wire(
        img_wm, sender_id, _nonce(1), packet_ts, aes_key, priv_key, image_id=host_uid
    )
    fr: SXTV2Frame = StreamFrameDecoder().feed(base_wire)[0]

    bad_c = bytearray(fr.ciphertext)
    bad_c[len(bad_c) // 2] ^= 0xFF
    samples.append(AttackSample("Crypto_Protocol", "ciphertext_bitflip", "1B", pack_frame(fr.header, bytes(bad_c), fr.signature), None, None, pub, True))

    tampered_hdr = copy.deepcopy(base_hdr)
    tampered_hdr["height"] = h + 16
    samples.append(AttackSample("Crypto_Protocol", "header_tamper", "field_edit", pack_frame(tampered_hdr, fr.ciphertext, fr.signature), None, None, pub, True))

    samples.append(AttackSample("Crypto_Protocol", "unknown_sender", "unregistered", build_clean_wire(img_wm, "rogue-unknown-99", _nonce(3), packet_ts, aes_key, rogue_priv_key, image_id=host_uid)[0], None, None, rogue_pub, True))

    samples.append(AttackSample("Crypto_Protocol", "compromised_signing_key", "wrong_ed25519", build_clean_wire(img_wm, sender_id, _nonce(4), packet_ts, aes_key, rogue_priv_key, image_id=host_uid)[0], None, None, pub, True))

    # 2. Pixel / Watermark attacks
    rng = np.random.default_rng(123)
    lsb_img = img_wm.copy()
    noise_mask = rng.random((h, w)) < 0.10
    lsb_img[noise_mask] ^= 0x01
    samples.append(_repack_pixel_attack(10, "Pixel_Tamper", "lsb_noise", "10pct", lsb_img, noise_mask))

    for idx_p, ps in enumerate((16, 48, 96), start=11):
        p_img, p_mask = apply_pixel_patch(img_wm, ps, delta=45)
        samples.append(_repack_pixel_attack(idx_p, "Pixel_Tamper", "local_patch", f"{ps}x{ps}", p_img, p_mask))

    # Holliman-Memon collage splice: copy 8x8-aligned blocks from another validly
    # watermarked scan at identical (b_r, b_c) coordinates, then re-sign/encrypt.
    for idx_col, ps_col in enumerate((16, 48, 96), start=16):
        ps_aligned = min(ps_col, h, w)
        r0 = ((max(0, (h - ps_aligned) // 2)) // 8) * 8
        c0 = ((max(0, (w - ps_aligned) // 2)) // 8) * 8
        col_img = img_wm.copy()
        col_img[r0 : r0 + ps_aligned, c0 : c0 + ps_aligned] = other_img_wm[
            r0 : r0 + ps_aligned, c0 : c0 + ps_aligned
        ]
        col_mask = np.zeros((h, w), dtype=bool)
        col_mask[r0 : r0 + ps_aligned, c0 : c0 + ps_aligned] = True
        samples.append(
            _repack_pixel_attack(
                idx_col, "Pixel_Tamper", "collage_block_splice", f"{ps_aligned}x{ps_aligned}", col_img, col_mask
            )
        )

    # Copy-move 48x48
    cm_img = img_wm.copy()
    ps_cm = min(48, h // 3, w // 3)
    cm_img[h - ps_cm - 8 : h - 8, w - ps_cm - 8 : w - 8] = img_wm[8 : 8 + ps_cm, 8 : 8 + ps_cm]
    cm_mask = np.zeros((h, w), dtype=bool)
    cm_mask[h - ps_cm - 8 : h - 8, w - ps_cm - 8 : w - 8] = True
    samples.append(_repack_pixel_attack(14, "Pixel_Tamper", "copy_move", f"{ps_cm}x{ps_cm}", cm_img, cm_mask))

    # Full image replacement (unwatermarked / foreign radiograph)
    rep_img = cv2.resize(other_img_wm, (w, h), interpolation=cv2.INTER_LINEAR)
    rep_img = (rep_img & 0xFE)  # foreign image lacks valid sender HMAC LSBs
    samples.append(_repack_pixel_attack(15, "Pixel_Tamper", "image_replacement", "100pct", rep_img, np.ones((h, w), dtype=bool)))

    # 3. Geometric transforms (honest fragile LSB boundary characterization)
    for idx_c, pct in enumerate((5, 15), start=20):
        dy, dx = max(1, int(h * pct / 200.0)), max(1, int(w * pct / 200.0))
        cropped = img_wm[dy : h - dy, dx : w - dx]
        restored = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
        samples.append(_repack_pixel_attack(idx_c, "Geometric_Transform", "crop", f"{pct}pct", restored, np.ones((h, w), dtype=bool)))

    for idx_r, scale in enumerate((0.75, 1.25), start=22):
        scaled = cv2.resize(img_wm, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_LINEAR)
        restored = cv2.resize(scaled, (w, h), interpolation=cv2.INTER_LINEAR)
        samples.append(_repack_pixel_attack(idx_r, "Geometric_Transform", "resize", f"{scale}x", restored, np.ones((h, w), dtype=bool)))

    for idx_rot, deg in enumerate((2, 10), start=24):
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, 1.0)
        rot_img = cv2.warpAffine(img_wm, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        samples.append(_repack_pixel_attack(idx_rot, "Geometric_Transform", "rotate", f"{deg}deg", rot_img, np.ones((h, w), dtype=bool)))

    # 4. Photometric & Lossy Compression transforms
    b_plus = np.clip(img_wm.astype(np.int16) + round(0.15 * 255), 0, 255).astype(np.uint8)
    samples.append(_repack_pixel_attack(30, "Photometric_Transform", "brightness", "+15pct", b_plus, np.ones((h, w), dtype=bool)))

    b_minus = np.clip(img_wm.astype(np.int16) - round(0.15 * 255), 0, 255).astype(np.uint8)
    samples.append(_repack_pixel_attack(31, "Photometric_Transform", "brightness", "-15pct", b_minus, np.ones((h, w), dtype=bool)))

    c_plus = np.clip((img_wm.astype(np.float32) - 128.0) * 1.15 + 128.0, 0, 255).astype(np.uint8)
    samples.append(_repack_pixel_attack(32, "Photometric_Transform", "contrast", "+15pct", c_plus, np.ones((h, w), dtype=bool)))

    for idx_j, qf in enumerate((95, 75, 50), start=33):
        jbuf = io.BytesIO()
        Image.fromarray(img_wm, mode="L").save(jbuf, format="JPEG", quality=qf)
        jbuf.seek(0)
        j_img = np.asarray(Image.open(jbuf).convert("L"), dtype=np.uint8)
        samples.append(_repack_pixel_attack(idx_j, "Lossy_Compression", "jpeg", f"QF={qf}", j_img, np.ones((h, w), dtype=bool)))

    return samples
