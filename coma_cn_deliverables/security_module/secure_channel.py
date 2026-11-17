"""CN / security layer: watermark -> encrypt -> sign -> (transmit) -> verify -> decrypt -> DIP.

Sender side (hospital client)            Receiver side (server, before DIP)
-----------------------------            ---------------------------------
1. load X-ray (JPEG/PNG/DICOM)            1. parse package, check format/version
2. embed keyed fragile watermark          2. Ed25519 signature check   (sender authenticity)
3. SHA-256 of watermarked pixels          3. AES-256-GCM decrypt       (ciphertext integrity)
4. AES-256-GCM encrypt (header = AAD)     4. replay check (nonce seen? timestamp age?)
5. Ed25519 sign header + ciphertext       5. watermark verified block by block (pixel integrity)
                                          6. SHA-256 of pixels == signed header hash
                                          7a. all pass  -> write plaintext to DIP inbox
                                          7b. any fail  -> discard plaintext, keep only the
                                              rejected package in quarantine, log reason

Key roles (kept separate on purpose):
* transport_key  (AES-256)   - confidentiality in transit / at rest
* watermark_key  (HMAC key)  - known only to the acquisition device and the gate;
                               an insider who has the transport key but not this key
                               cannot alter pixels without being detected
* sender signing key (Ed25519) - proves which client produced the package

TLS should still be used for the network hop; this module adds end-to-end
protection that survives storage, queues and proxies.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from . import watermark

MAGIC = b"SXRY1"
MAX_AGE_SECONDS = 24 * 3600


# ----------------------------------------------------------------- keys
@dataclass
class KeyRing:
    transport_key: bytes
    watermark_key: bytes
    signing_key: Ed25519PrivateKey

    @property
    def verify_key(self) -> Ed25519PublicKey:
        return self.signing_key.public_key()

    @classmethod
    def generate(cls) -> "KeyRing":
        return cls(AESGCM.generate_key(bit_length=256), os.urandom(32),
                   Ed25519PrivateKey.generate())

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "transport.key").write_bytes(self.transport_key)
        (folder / "watermark.key").write_bytes(self.watermark_key)
        (folder / "signing_ed25519.pem").write_bytes(self.signing_key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption()))

    @classmethod
    def load(cls, folder: Path) -> "KeyRing":
        sk = serialization.load_pem_private_key(
            (folder / "signing_ed25519.pem").read_bytes(), password=None)
        return cls((folder / "transport.key").read_bytes(),
                   (folder / "watermark.key").read_bytes(), sk)


# ----------------------------------------------------------------- helpers
def load_grayscale(path: Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() in {".dcm", ".dicom"}:
        import pydicom  # optional dependency

        ds = pydicom.dcmread(str(path))
        arr = ds.pixel_array.astype(np.float64)
        arr = (arr - arr.min()) / max(arr.max() - arr.min(), 1e-9) * 255.0
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = 255.0 - arr
        return arr.astype(np.uint8)
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")  # lossless: keeps the watermark
    return buf.getvalue()


def _sha256(data: bytes) -> str:
    h = hashes.Hash(hashes.SHA256())
    h.update(data)
    return h.finalize().hex()


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


def _unb64(s: str) -> bytes:
    return base64.b64decode(s.encode())


# ----------------------------------------------------------------- sender
def protect(image_path: Path, keys: KeyRing, sender_id: str = "hospital-client-01") -> bytes:
    """Watermark, encrypt and sign one X-ray. Returns the package bytes."""
    t0 = time.perf_counter()
    original = load_grayscale(image_path)
    image_id = uuid.uuid4().hex
    wm = watermark.embed(original, keys.watermark_key, image_id)
    t_wm = time.perf_counter()

    pixels = wm.tobytes()
    header = {
        "version": 1,
        "image_id": image_id,
        "sender_id": sender_id,
        "source_name": Path(image_path).name,
        "shape": list(wm.shape),
        "dtype": "uint8",
        "pixel_sha256": _sha256(pixels),
        "watermark": {"scheme": "keyed-fragile-lsb", "block": watermark.BLOCK},
        "created_utc": time.time(),
        "nonce": _b64(os.urandom(12)),
    }
    header_bytes = json.dumps(header, sort_keys=True).encode()
    ciphertext = AESGCM(keys.transport_key).encrypt(
        _unb64(header["nonce"]), _png_bytes(wm), header_bytes)
    t_enc = time.perf_counter()
    signature = keys.signing_key.sign(header_bytes + ciphertext)
    t_sig = time.perf_counter()

    body = {
        "header": header,
        "ciphertext": _b64(ciphertext),
        "signature": _b64(signature),
        "_timing_ms": {"watermark": 1e3 * (t_wm - t0), "encrypt": 1e3 * (t_enc - t_wm),
                        "sign": 1e3 * (t_sig - t_enc)},
        "_psnr_db": watermark.psnr(original, wm),
    }
    return MAGIC + json.dumps(body).encode()


# ----------------------------------------------------------------- receiver
class SecurityGate:
    """Receiver-side gate. Only packages that pass every check reach the DIP module."""

    def __init__(self, transport_key: bytes, watermark_key: bytes,
                 trusted_senders: dict[str, Ed25519PublicKey],
                 dip_inbox: Path, quarantine: Path, audit_log: Path):
        self.transport_key = transport_key
        self.watermark_key = watermark_key
        self.trusted = trusted_senders
        self.dip_inbox = Path(dip_inbox)
        self.quarantine = Path(quarantine)
        self.audit_log = Path(audit_log)
        self.seen_nonces: set[str] = set()
        for p in (self.dip_inbox, self.quarantine, self.audit_log.parent):
            p.mkdir(parents=True, exist_ok=True)

    def _log(self, rec: dict) -> dict:
        rec["checked_utc"] = time.time()
        with self.audit_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    def _reject(self, pkg: bytes, name: str, code: str, detail: str, extra=None) -> dict:
        qpath = self.quarantine / f"{name}.rejected"
        qpath.write_bytes(pkg)  # keep evidence; plaintext is never written
        rec = {"package": name, "status": "REJECTED", "reason_code": code,
               "detail": detail, "quarantined_as": str(qpath), "dip_ready_path": None}
        if extra:
            rec.update(extra)
        return self._log(rec)

    def receive(self, pkg: bytes, name: str) -> dict:
        t0 = time.perf_counter()
        # 1. format
        if not pkg.startswith(MAGIC):
            return self._reject(pkg, name, "MALFORMED_PACKAGE", "magic bytes missing")
        try:
            body = json.loads(pkg[len(MAGIC):])
            header = body["header"]
            header_bytes = json.dumps(header, sort_keys=True).encode()
            ciphertext = _unb64(body["ciphertext"])
            signature = _unb64(body["signature"])
        except Exception as e:  # noqa: BLE001
            return self._reject(pkg, name, "MALFORMED_PACKAGE", str(e))

        # 3. sender authenticity
        vk = self.trusted.get(header.get("sender_id"))
        if vk is None:
            return self._reject(pkg, name, "UNKNOWN_SENDER", header.get("sender_id", "?"))
        try:
            vk.verify(signature, header_bytes + ciphertext)
        except InvalidSignature:
            return self._reject(pkg, name, "SIGNATURE_INVALID",
                                "header or ciphertext changed after signing, or forged sender")

        # 4. decrypt (GCM tag also authenticates header as AAD)
        try:
            png = AESGCM(self.transport_key).decrypt(_unb64(header["nonce"]), ciphertext, header_bytes)
        except InvalidTag:
            return self._reject(pkg, name, "DECRYPTION_FAILED_TAMPERED",
                                "AES-GCM authentication tag mismatch")
        # 5. replay / freshness (checked only on authenticated packages)
        if header["nonce"] in self.seen_nonces:
            return self._reject(pkg, name, "REPLAY_DETECTED", "nonce already used")
        if time.time() - float(header["created_utc"]) > MAX_AGE_SECONDS:
            return self._reject(pkg, name, "STALE_PACKAGE", "older than allowed window")
        self.seen_nonces.add(header["nonce"])
        t_dec = time.perf_counter()

        img = np.asarray(Image.open(io.BytesIO(png)), dtype=np.uint8)
        if list(img.shape) != header["shape"]:
            return self._reject(pkg, name, "SHAPE_MISMATCH", f"{img.shape} vs {header['shape']}")

        # 6. hash
        hash_ok = _sha256(img.tobytes()) == header["pixel_sha256"]

        # 7. watermark
        wm = watermark.verify(img, self.watermark_key, header["image_id"])
        t_wm = time.perf_counter()
        timing = {"decrypt_ms": 1e3 * (t_dec - t0), "watermark_check_ms": 1e3 * (t_wm - t_dec)}

        if not wm["valid"]:
            frac = wm["tampered_fraction"]
            code = "WATERMARK_MISSING_OR_INVALID" if frac > 0.5 else "TAMPERING_DETECTED"
            del img, png  # discard decrypted pixels
            return self._reject(pkg, name, code,
                                f"{wm['tampered_blocks']}/{wm['total_blocks']} blocks failed "
                                f"({100*frac:.2f}%)",
                                {"tampered_blocks": wm["tampered_blocks"],
                                 "total_blocks": wm["total_blocks"], "timing": timing,
                                 "tamper_map": wm["tamper_map"].astype(int).tolist()
                                 if wm["tampered_blocks"] else None})
        if not hash_ok:
            del img, png
            return self._reject(pkg, name, "HASH_MISMATCH",
                                "pixels differ from signed hash (border region or re-encoding)",
                                {"timing": timing})

        # 8. accepted -> hand to DIP
        out = self.dip_inbox / f"{Path(header['source_name']).stem}__{header['image_id'][:8]}.png"
        Image.fromarray(img).save(out)
        meta = {"image_id": header["image_id"], "sender_id": header["sender_id"],
                "source_name": header["source_name"], "shape": header["shape"],
                "pixel_sha256": header["pixel_sha256"]}
        out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        return self._log({"package": name, "status": "ACCEPTED", "reason_code": "OK",
                          "detail": "signature, GCM tag, hash and watermark verified",
                          "dip_ready_path": str(out), "timing": timing,
                          "tampered_blocks": 0, "total_blocks": wm["total_blocks"]})
