"""Mandatory Cryptographic & Fragile Watermark Core for CN Risk-Adaptive Gate.

Provides:
- Deterministic 8x8 block LSB-HMAC-SHA256 fragile watermark embedding and 100% full-grid verification.
- Exact pixel SHA-256 digest computation.
- Ed25519 signature + AES-256-GCM AEAD encryption/decryption wrapped in SXTV2 binary frames.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import struct
from typing import Any, Mapping, Optional, Tuple

import numpy as np
from PIL import Image
from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .sxtv2_protocol import SXTV2Frame, pack_frame


class CryptoVerificationError(Exception):
    """Raised when Ed25519 signature or AES-256-GCM AEAD verification fails."""


def _validate_gray_u8(image_gray_u8: np.ndarray) -> np.ndarray:
    arr = np.asarray(image_gray_u8)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}.")
    if arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got dtype {arr.dtype}.")
    return np.ascontiguousarray(arr)


def _block_hmac_bits(
    block_msb: np.ndarray,
    block_row: int,
    block_col: int,
    secret_key: bytes,
    image_id: str,
) -> np.ndarray:
    """Compute deterministic HMAC-SHA256 tag bits for a single block bound to image_id."""
    if not isinstance(image_id, str) or not image_id.strip():
        raise ValueError("image_id must be a non-empty string to bind scan identity.")
    id_bytes = image_id.strip().encode("utf-8")
    msg = (
        struct.pack("!III", block_row, block_col, len(id_bytes))
        + id_bytes
        + np.ascontiguousarray(block_msb).tobytes()
    )
    digest = hmac.new(secret_key, msg, hashlib.sha256).digest()
    bits = np.unpackbits(np.frombuffer(digest, dtype=np.uint8))
    n_px = block_msb.size
    if n_px <= bits.size:
        return bits[:n_px]
    # Repeat deterministically only if block_size > 16
    reps = (n_px + bits.size - 1) // bits.size
    return np.tile(bits, reps)[:n_px]


def embed_lsb_hmac_watermark(
    image_gray_u8: np.ndarray,
    secret_key: bytes,
    block_size: int = 8,
    image_id: Optional[str] = None,
) -> np.ndarray:
    """Embed an 8x8 block-level LSB-HMAC fragile watermark bound to image_id across 100% of blocks."""
    if block_size <= 0:
        raise ValueError("block_size must be positive.")
    if not isinstance(secret_key, (bytes, bytearray)) or len(secret_key) == 0:
        raise ValueError("secret_key must be non-empty bytes.")
    if not isinstance(image_id, str) or not image_id.strip():
        raise ValueError("image_id is required to bind scan identity against collage attacks.")

    img = _validate_gray_u8(image_gray_u8).copy()
    key = bytes(secret_key)
    uid = image_id.strip()
    h, w = img.shape

    for r_idx, r in enumerate(range(0, h, block_size)):
        r_end = min(h, r + block_size)
        for c_idx, c in enumerate(range(0, w, block_size)):
            c_end = min(w, c + block_size)
            block_msb = img[r:r_end, c:c_end] & 0xFE
            tag_bits = _block_hmac_bits(block_msb, r_idx, c_idx, key, uid).reshape(block_msb.shape)
            img[r:r_end, c:c_end] = block_msb | tag_bits.astype(np.uint8)

    return img


def verify_lsb_hmac_watermark(
    image_gray_u8: np.ndarray,
    secret_key: bytes,
    block_size: int = 8,
    image_id: Optional[str] = None,
) -> Tuple[bool, float, np.ndarray]:
    """Verify 100% of all blocks (zero sampling/skipping) against the image_id-bound LSB-HMAC watermark.

    Returns:
        (all_valid, failed_block_ratio, block_tamper_mask)
        where block_tamper_mask[br, bc] is True iff block (br, bc) failed verification.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive.")
    if not isinstance(secret_key, (bytes, bytearray)) or len(secret_key) == 0:
        raise ValueError("secret_key must be non-empty bytes.")
    if not isinstance(image_id, str) or not image_id.strip():
        raise ValueError("image_id is required to verify scan identity against collage attacks.")

    img = _validate_gray_u8(image_gray_u8)
    key = bytes(secret_key)
    uid = image_id.strip()
    h, w = img.shape
    n_rows = (h + block_size - 1) // block_size
    n_cols = (w + block_size - 1) // block_size
    tamper_mask = np.zeros((n_rows, n_cols), dtype=bool)

    for r_idx, r in enumerate(range(0, h, block_size)):
        r_end = min(h, r + block_size)
        for c_idx, c in enumerate(range(0, w, block_size)):
            c_end = min(w, c + block_size)
            block = img[r:r_end, c:c_end]
            block_msb = block & 0xFE
            observed_lsb = (block & 0x01).ravel()
            expected_lsb = _block_hmac_bits(block_msb, r_idx, c_idx, key, uid)
            if not np.array_equal(observed_lsb, expected_lsb):
                tamper_mask[r_idx, c_idx] = True

    failed_ratio = float(tamper_mask.mean()) if tamper_mask.size > 0 else 0.0
    all_valid = bool(not tamper_mask.any())
    return all_valid, failed_ratio, tamper_mask


# Canonical aliases
embed_fragile_watermark = embed_lsb_hmac_watermark
verify_fragile_watermark = verify_lsb_hmac_watermark


def compute_pixel_sha256(image_gray_u8: np.ndarray) -> str:
    """Compute exact SHA-256 hex digest over contiguous uint8 grayscale pixels."""
    img = _validate_gray_u8(image_gray_u8)
    return hashlib.sha256(img.tobytes()).hexdigest()


def encode_png_bytes(image_gray_u8: np.ndarray) -> bytes:
    """Losslessly encode a 2D uint8 grayscale image to PNG bytes."""
    img = _validate_gray_u8(image_gray_u8)
    buf = io.BytesIO()
    Image.fromarray(img, mode="L").save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def decode_png_bytes(png_bytes: bytes) -> np.ndarray:
    """Decode lossless PNG bytes back into a 2D uint8 grayscale array."""
    buf = io.BytesIO(png_bytes)
    with Image.open(buf) as pil_img:
        arr = np.asarray(pil_img.convert("L"), dtype=np.uint8)
    return np.ascontiguousarray(arr)


def canonical_aad_bytes(header_dict: Mapping[str, Any]) -> bytes:
    """Serialize frame header deterministically for AES-GCM AAD and Ed25519 signing."""
    return json.dumps(
        dict(header_dict),
        separators=(",", ":"),
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")


def pack_signed_encrypted_frame(
    header_dict: Mapping[str, Any],
    plaintext_bytes: bytes,
    aes_key: bytes,
    ed25519_private_key: Ed25519PrivateKey,
) -> bytes:
    """Encrypt plaintext with AES-256-GCM, sign (AAD || ciphertext) with Ed25519, and pack SXTV2."""
    nonce_hex = str(header_dict.get("nonce_hex", ""))
    try:
        nonce = bytes.fromhex(nonce_hex)
    except ValueError as exc:
        raise ValueError(f"Invalid nonce_hex in header: {nonce_hex!r}") from exc
    if len(nonce) != 12:
        raise ValueError(f"AES-256-GCM requires a 12-byte (24-hex) nonce, got {len(nonce)} bytes.")

    aad = canonical_aad_bytes(header_dict)
    ciphertext = AESGCM(aes_key).encrypt(nonce, plaintext_bytes, aad)
    signature = ed25519_private_key.sign(aad + ciphertext)
    return pack_frame(header_dict, ciphertext, signature)


def decrypt_and_verify_crypto(
    frame: SXTV2Frame,
    aes_key: bytes,
    ed25519_public_key: Ed25519PublicKey,
) -> bytes:
    """Verify Ed25519 signature over (AAD || ciphertext) and decrypt AES-256-GCM payload."""
    aad = canonical_aad_bytes(frame.header)
    try:
        ed25519_public_key.verify(frame.signature, aad + frame.ciphertext)
    except InvalidSignature as exc:
        raise CryptoVerificationError("Ed25519 signature verification failed.") from exc

    nonce_hex = str(frame.header.get("nonce_hex", ""))
    try:
        nonce = bytes.fromhex(nonce_hex)
    except ValueError as exc:
        raise CryptoVerificationError(f"Malformed nonce_hex in header: {nonce_hex!r}") from exc
    if len(nonce) != 12:
        raise CryptoVerificationError(f"Invalid AES-GCM nonce length: {len(nonce)} bytes.")

    try:
        return AESGCM(aes_key).decrypt(nonce, frame.ciphertext, aad)
    except InvalidTag as exc:
        raise CryptoVerificationError("AES-256-GCM AEAD authentication tag mismatch.") from exc
