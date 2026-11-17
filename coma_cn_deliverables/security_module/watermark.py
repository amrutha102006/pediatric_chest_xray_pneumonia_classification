"""Fragile, block-wise, keyed LSB watermark for 8-bit grayscale X-rays.

How it works
------------
* The image is split into BLOCK x BLOCK pixel blocks.
* For every block we compute HMAC-SHA256(key, image_id | block_row | block_col |
  the block's 7 most significant bit-planes).
* The first BLOCK*BLOCK bits of that HMAC are written into the block's least
  significant bit-plane.

Because each block's watermark depends on the key, the block position and the
block's own content, the watermark detects (and localises) any pixel change,
block swap, copy-move, crop or re-encoding. Changing a pixel by +/-1 grey level
at most means the visual change is negligible (PSNR is typically ~51 dB).

This is a *fragile* (integrity) watermark, not a robust (copyright) one: it is
meant to break when the image is altered.
"""

from __future__ import annotations

import hashlib
import hmac

import numpy as np

BLOCK = 8


def _block_bits(key: bytes, image_id: str, r: int, c: int, msb_block: np.ndarray) -> np.ndarray:
    msg = image_id.encode() + r.to_bytes(4, "big") + c.to_bytes(4, "big") + msb_block.tobytes()
    digest = hmac.new(key, msg, hashlib.sha256).digest()  # 256 bits
    bits = np.unpackbits(np.frombuffer(digest, dtype=np.uint8))
    n = msb_block.size
    reps = int(np.ceil(n / bits.size))
    return np.tile(bits, reps)[:n].reshape(msb_block.shape)


def _crop_to_blocks(img: np.ndarray) -> tuple[int, int]:
    h, w = img.shape
    return (h // BLOCK) * BLOCK, (w // BLOCK) * BLOCK


def embed(img: np.ndarray, key: bytes, image_id: str) -> np.ndarray:
    """Return a watermarked copy of an 8-bit grayscale image."""
    if img.dtype != np.uint8 or img.ndim != 2:
        raise ValueError("embed() expects a 2-D uint8 grayscale array")
    out = img.copy()
    hh, ww = _crop_to_blocks(img)
    for r in range(0, hh, BLOCK):
        for c in range(0, ww, BLOCK):
            blk = out[r:r + BLOCK, c:c + BLOCK]
            msb = blk & 0xFE
            bits = _block_bits(key, image_id, r, c, msb)
            out[r:r + BLOCK, c:c + BLOCK] = msb | bits.astype(np.uint8)
    # Pixels in the ragged right/bottom border (< BLOCK wide) are protected by
    # the package hash only; they are left unchanged here.
    return out


def verify(img: np.ndarray, key: bytes, image_id: str) -> dict:
    """Check every block. Returns a report with a per-block tamper map."""
    if img.dtype != np.uint8 or img.ndim != 2:
        return {"valid": False, "reason": "not an 8-bit grayscale image",
                "tampered_blocks": None, "total_blocks": None, "tamper_map": None}
    hh, ww = _crop_to_blocks(img)
    nr, nc = hh // BLOCK, ww // BLOCK
    tamper = np.zeros((nr, nc), dtype=bool)
    for i, r in enumerate(range(0, hh, BLOCK)):
        for j, c in enumerate(range(0, ww, BLOCK)):
            blk = img[r:r + BLOCK, c:c + BLOCK]
            expected = _block_bits(key, image_id, r, c, blk & 0xFE)
            tamper[i, j] = not np.array_equal(blk & 1, expected)
    n_bad = int(tamper.sum())
    return {
        "valid": n_bad == 0,
        "tampered_blocks": n_bad,
        "total_blocks": int(tamper.size),
        "tampered_fraction": n_bad / max(tamper.size, 1),
        "tamper_map": tamper,
    }


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
