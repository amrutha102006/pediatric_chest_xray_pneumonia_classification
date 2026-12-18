"""SXTV2 Binary Length-Prefixed Framing Protocol.

Wire layout (big-endian network byte order):
    +--------+------------+------------+---------+--------------+------------------+-----------------+
    | Magic  | header_len | cipher_len | sig_len | header_bytes | ciphertext_bytes | signature_bytes |
    | 4B     | 4B uint32  | 4B uint32  | 4B u32  | UTF-8 JSON   | Raw AES-GCM+Tag  | Raw Ed25519 sig |
    +--------+------------+------------+---------+--------------+------------------+-----------------+
    |<---------- 16-byte prefix (!4sIII) -------->|
"""

from __future__ import annotations

import base64
import json
import socket
import struct
from dataclasses import dataclass
from typing import Any, Mapping, Optional

MAGIC: bytes = b"SXT2"
PREFIX_FORMAT: str = "!4sIII"
PREFIX_SIZE: int = struct.calcsize(PREFIX_FORMAT)  # 16 bytes
DEFAULT_MAX_PAYLOAD_BYTES: int = 20 * 1024 * 1024  # 20 MiB
MAX_HEADER_BYTES: int = 1 * 1024 * 1024            # 1 MiB safety cap for JSON header


class ProtocolError(Exception):
    """Raised when a binary SXTV2 frame or TCP stream is malformed or oversized."""


@dataclass(frozen=True)
class SXTV2Frame:
    """Decoded SXTV2 binary wire frame."""

    header: dict[str, Any]
    ciphertext: bytes
    signature: bytes

    def to_bytes(self) -> bytes:
        """Serialize this frame back into SXTV2 binary wire bytes."""
        return pack_frame(self.header, self.ciphertext, self.signature)


def canonical_image_id(header_dict: Mapping[str, Any]) -> str:
    """Resolve the canonical scan identifier bound into fragile watermark HMAC tags.

    Checks 'image_id', 'scan_uid', and 'nonce_hex' in priority order inside the
    authenticated SXTV2 header so every watermark tag binds to a specific scan.
    """
    for key in ("image_id", "scan_uid", "nonce_hex"):
        val = header_dict.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    raise ProtocolError("SXTV2 header missing canonical 'image_id', 'scan_uid', or 'nonce_hex'.")


def _validate_length_bounds(
    header_len: int,
    cipher_len: int,
    sig_len: int,
    max_payload_bytes: int,
) -> int:
    """Validate prefix lengths before allocating payload buffers."""
    if header_len == 0:
        raise ProtocolError("Invalid SXTV2 frame: header_len must be > 0.")
    if header_len > MAX_HEADER_BYTES:
        raise ProtocolError(
            f"Header length {header_len} exceeds maximum allowed {MAX_HEADER_BYTES} bytes."
        )
    total_payload = header_len + cipher_len + sig_len
    if total_payload > max_payload_bytes:
        raise ProtocolError(
            f"Total payload size {total_payload} bytes exceeds limit {max_payload_bytes} bytes."
        )
    return total_payload


def _decode_payload(header_bytes: bytes, ciphertext_bytes: bytes, signature_bytes: bytes) -> SXTV2Frame:
    """Parse UTF-8 JSON header and wrap raw cryptographic bytes into SXTV2Frame."""
    try:
        header_text = header_bytes.decode("utf-8")
        header_obj = json.loads(header_text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"Malformed UTF-8 JSON header: {exc}") from exc

    if not isinstance(header_obj, dict):
        raise ProtocolError("Invalid SXTV2 header: top-level JSON value must be an object.")

    return SXTV2Frame(
        header=header_obj,
        ciphertext=bytes(ciphertext_bytes),
        signature=bytes(signature_bytes),
    )


def pack_frame(
    header_dict: Mapping[str, Any],
    ciphertext_bytes: bytes | bytearray | memoryview,
    signature_bytes: bytes | bytearray | memoryview,
) -> bytes:
    """Pack metadata header, raw ciphertext, and raw signature into an SXTV2 binary frame."""
    if not isinstance(header_dict, Mapping):
        raise TypeError("header_dict must be a mapping/dict.")
    if not isinstance(ciphertext_bytes, (bytes, bytearray, memoryview)):
        raise TypeError("ciphertext_bytes must be a bytes-like object.")
    if not isinstance(signature_bytes, (bytes, bytearray, memoryview)):
        raise TypeError("signature_bytes must be a bytes-like object.")

    header_bytes = json.dumps(
        dict(header_dict),
        separators=(",", ":"),
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")

    cipher_raw = bytes(ciphertext_bytes)
    sig_raw = bytes(signature_bytes)

    header_len = len(header_bytes)
    cipher_len = len(cipher_raw)
    sig_len = len(sig_raw)

    if header_len > 0xFFFFFFFF or cipher_len > 0xFFFFFFFF or sig_len > 0xFFFFFFFF:
        raise ProtocolError("Frame component exceeds 32-bit unsigned integer length limit.")

    prefix = struct.pack(PREFIX_FORMAT, MAGIC, header_len, cipher_len, sig_len)
    return prefix + header_bytes + cipher_raw + sig_raw


class StreamFrameDecoder:
    """Stateful incremental decoder for SXTV2 frames over a TCP byte stream.

    Handles:
    - Partial reads (arbitrary 1..N byte chunks),
    - Coalesced multi-frame chunks (preserving trailing partial frame bytes),
    - Early validation of magic bytes and length caps before large buffer allocation.
    """

    def __init__(self, max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES) -> None:
        if max_payload_bytes <= 0:
            raise ValueError("max_payload_bytes must be positive.")
        self.max_payload_bytes = int(max_payload_bytes)
        self._buffer = bytearray()
        self._expected_lengths: Optional[tuple[int, int, int, int]] = None

    @property
    def pending_bytes(self) -> int:
        """Return number of unparsed bytes currently held in the stream buffer."""
        return len(self._buffer)

    def clear(self) -> None:
        """Reset buffered state."""
        self._buffer.clear()
        self._expected_lengths = None

    def _inspect_prefix(self) -> Optional[tuple[int, int, int, int]]:
        """Validate magic immediately (>=4B) and parse 16B prefix when available."""
        if self._expected_lengths is not None:
            return self._expected_lengths

        if len(self._buffer) >= len(MAGIC) and self._buffer[:4] != MAGIC:
            bad_magic = bytes(self._buffer[:4])
            raise ProtocolError(f"Invalid magic prefix: expected {MAGIC!r}, got {bad_magic!r}.")

        if len(self._buffer) < PREFIX_SIZE:
            return None

        magic, header_len, cipher_len, sig_len = struct.unpack_from(PREFIX_FORMAT, self._buffer, 0)
        if magic != MAGIC:
            raise ProtocolError(f"Invalid magic prefix: expected {MAGIC!r}, got {magic!r}.")

        total_payload = _validate_length_bounds(
            header_len, cipher_len, sig_len, self.max_payload_bytes
        )
        self._expected_lengths = (header_len, cipher_len, sig_len, total_payload)
        return self._expected_lengths

    def decode_one(self) -> Optional[SXTV2Frame]:
        """Attempt to decode a single complete frame from the internal buffer."""
        lengths = self._inspect_prefix()
        if lengths is None:
            return None

        header_len, cipher_len, sig_len, total_payload = lengths
        total_frame_size = PREFIX_SIZE + total_payload
        if len(self._buffer) < total_frame_size:
            return None

        h_start = PREFIX_SIZE
        c_start = h_start + header_len
        s_start = c_start + cipher_len
        end = s_start + sig_len

        header_bytes = bytes(self._buffer[h_start:c_start])
        cipher_bytes = bytes(self._buffer[c_start:s_start])
        sig_bytes = bytes(self._buffer[s_start:end])

        del self._buffer[:total_frame_size]
        self._expected_lengths = None

        return _decode_payload(header_bytes, cipher_bytes, sig_bytes)

    def feed(self, chunk: bytes | bytearray | memoryview) -> list[SXTV2Frame]:
        """Append incoming stream bytes and decode all complete frames available."""
        if not chunk:
            return []
        self._buffer.extend(chunk)
        frames: list[SXTV2Frame] = []
        while True:
            frame = self.decode_one()
            if frame is None:
                break
            frames.append(frame)
        return frames


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly n bytes from a stream socket or raise ProtocolError on EOF."""
    if n == 0:
        return b""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ProtocolError(
                f"Truncated EOF on socket: expected {n} bytes, received {len(buf)} bytes."
            )
        buf.extend(chunk)
    return bytes(buf)


def read_frame_from_socket(
    sock: socket.socket,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
) -> SXTV2Frame:
    """Read and validate one SXTV2 frame directly from a socket without over-reading.

    Reads the 4-byte magic and remaining 12-byte prefix first so invalid magic or
    oversized headers fail immediately before allocating payload memory, and leaves
    any subsequent coalesced frame untouched in the kernel socket buffer.
    """
    if max_payload_bytes <= 0:
        raise ValueError("max_payload_bytes must be positive.")

    magic = _recv_exact(sock, len(MAGIC))
    if magic != MAGIC:
        raise ProtocolError(f"Invalid magic prefix: expected {MAGIC!r}, got {magic!r}.")

    rest_prefix = _recv_exact(sock, PREFIX_SIZE - len(MAGIC))
    header_len, cipher_len, sig_len = struct.unpack("!III", rest_prefix)

    total_payload = _validate_length_bounds(
        header_len, cipher_len, sig_len, max_payload_bytes
    )

    payload = _recv_exact(sock, total_payload)
    h_end = header_len
    c_end = h_end + cipher_len
    return _decode_payload(payload[:h_end], payload[h_end:c_end], payload[c_end:])


def measure_wire_overhead(
    raw_png_bytes: bytes,
    header_dict: Mapping[str, Any],
    gcm_tag_bytes: int = 16,
    ed25519_sig_bytes: int = 64,
) -> dict[str, Any]:
    """Compare exact byte size and % overhead across Raw PNG, legacy SXTV1, and binary SXTV2."""
    raw_len = len(raw_png_bytes)
    if raw_len <= 0:
        raise ValueError("raw_png_bytes must be non-empty.")

    # Simulated AES-256-GCM ciphertext preserves plaintext length + 16B tag
    cipher_bytes = raw_png_bytes + (b"\xaa" * gcm_tag_bytes)
    sig_bytes = b"\xbb" * ed25519_sig_bytes

    # Legacy SXTV1: UTF-8 JSON envelope with Base64-encoded ciphertext and signature
    sxtv1_obj = {
        "protocol": "SXTV1",
        "header": dict(header_dict),
        "ciphertext_b64": base64.b64encode(cipher_bytes).decode("ascii"),
        "signature_b64": base64.b64encode(sig_bytes).decode("ascii"),
    }
    sxtv1_wire = json.dumps(sxtv1_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")

    # Binary SXTV2: 16B binary prefix + compact JSON header + raw ciphertext + raw signature
    sxtv2_wire = pack_frame(header_dict, cipher_bytes, sig_bytes)

    sxtv1_len = len(sxtv1_wire)
    sxtv2_len = len(sxtv2_wire)

    v1_overhead_bytes = sxtv1_len - raw_len
    v2_overhead_bytes = sxtv2_len - raw_len

    return {
        "raw_png_bytes": raw_len,
        "sxtv1_bytes": sxtv1_len,
        "sxtv2_bytes": sxtv2_len,
        "sxtv1_overhead_bytes": v1_overhead_bytes,
        "sxtv1_overhead_pct": round((v1_overhead_bytes / raw_len) * 100.0, 4),
        "sxtv2_overhead_bytes": v2_overhead_bytes,
        "sxtv2_overhead_pct": round((v2_overhead_bytes / raw_len) * 100.0, 4),
        "bytes_saved_vs_v1": sxtv1_len - sxtv2_len,
        "reduction_vs_v1_pct": round(((sxtv1_len - sxtv2_len) / sxtv1_len) * 100.0, 4),
    }
