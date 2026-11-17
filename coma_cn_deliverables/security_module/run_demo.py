"""End-to-end demonstration and evaluation of the security layer.

usage:  python -m security_module.run_demo --images <folder or files> --out <folder>

For every input X-ray it builds one clean package and seven attacked variants,
pushes each through the SecurityGate, and records what the gate decided.
Outputs: security_results.csv, security_summary.json, audit_log.jsonl,
security_demo_figure.png, dip_inbox/, quarantine/.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from . import watermark
from .secure_channel import MAGIC, KeyRing, SecurityGate, protect, load_grayscale, _png_bytes
from .dip_handoff import ingest

EXPECTED = {
    "clean": "ACCEPTED",
    "ciphertext_bitflip": "REJECTED",
    "header_edit": "REJECTED",
    "ciphertext_edit_resigned": "REJECTED",
    "pixel_edit_insider": "REJECTED",
    "copy_move_insider": "REJECTED",
    "watermark_stripped_jpeg": "REJECTED",
    "unwatermarked_original": "REJECTED",
    "replay": "REJECTED",
    "unknown_sender": "REJECTED",
}


def _open(pkg: bytes) -> dict:
    return json.loads(pkg[len(MAGIC):])


def _close(body: dict) -> bytes:
    return MAGIC + json.dumps(body).encode()


def _reseal(body: dict, new_pixels: np.ndarray, keys: KeyRing, signer) -> bytes:
    """Insider who holds transport + signing keys (but NOT the watermark key)."""
    import os
    header = dict(body["header"])
    header["nonce"] = base64.b64encode(os.urandom(12)).decode()  # fresh nonce: not a replay
    header_bytes = json.dumps(header, sort_keys=True).encode()
    nonce = base64.b64decode(header["nonce"])
    ct = AESGCM(keys.transport_key).encrypt(nonce, _png_bytes(new_pixels), header_bytes)
    body = dict(body)
    body["header"] = header
    body["ciphertext"] = base64.b64encode(ct).decode()
    body["signature"] = base64.b64encode(signer.sign(header_bytes + ct)).decode()
    return _close(body)


def _decrypt(body: dict, keys: KeyRing) -> np.ndarray:
    header = body["header"]
    header_bytes = json.dumps(header, sort_keys=True).encode()
    png = AESGCM(keys.transport_key).decrypt(base64.b64decode(header["nonce"]),
                                             base64.b64decode(body["ciphertext"]), header_bytes)
    return np.asarray(Image.open(io.BytesIO(png)), dtype=np.uint8)


def attacks(clean: bytes, keys: KeyRing, src_path: Path) -> dict[str, bytes]:
    out = {"clean": clean}
    b = _open(clean)

    ct = bytearray(base64.b64decode(b["ciphertext"]))
    ct[len(ct) // 2] ^= 0x01
    v = dict(b); v["ciphertext"] = base64.b64encode(bytes(ct)).decode()
    out["ciphertext_bitflip"] = _close(v)

    v = json.loads(json.dumps(b)); v["header"]["source_name"] = "someone_else.jpeg"
    out["header_edit"] = _close(v)

    # signing key leaked, transport key not: flip ciphertext and re-sign
    v = dict(b); v["ciphertext"] = base64.b64encode(bytes(ct)).decode()
    hb = json.dumps(b["header"], sort_keys=True).encode()
    v["signature"] = base64.b64encode(keys.signing_key.sign(hb + bytes(ct))).decode()
    out["ciphertext_edit_resigned"] = _close(v)

    px = _decrypt(b, keys)
    h, w = px.shape

    # insider paints a fake opacity (64x64 patch brightened) and re-seals
    edited = px.copy()
    y0, x0 = h // 2, w // 3
    edited[y0:y0 + 64, x0:x0 + 64] = np.clip(edited[y0:y0 + 64, x0:x0 + 64].astype(int) + 40, 0, 255)
    out["pixel_edit_insider"] = _reseal(b, edited, keys, keys.signing_key)

    # copy-move: copy a region from the left lung onto the right
    cm = px.copy()
    cm[h // 3:h // 3 + 96, w // 2 + 40:w // 2 + 136] = cm[h // 3:h // 3 + 96, w // 5:w // 5 + 96]
    out["copy_move_insider"] = _reseal(b, cm, keys, keys.signing_key)

    # watermark destroyed by lossy re-encoding (JPEG q=95)
    buf = io.BytesIO(); Image.fromarray(px).save(buf, format="JPEG", quality=95)
    jp = np.asarray(Image.open(buf).convert("L"), dtype=np.uint8)
    out["watermark_stripped_jpeg"] = _reseal(b, jp, keys, keys.signing_key)

    # original image (never watermarked) substituted
    out["unwatermarked_original"] = _reseal(b, load_grayscale(src_path), keys, keys.signing_key)

    out["replay"] = clean

    v = json.loads(json.dumps(b)); v["header"]["sender_id"] = "unregistered-laptop"
    rogue = Ed25519PrivateKey.generate()
    hb2 = json.dumps(v["header"], sort_keys=True).encode()
    v["signature"] = base64.b64encode(rogue.sign(hb2 + base64.b64decode(v["ciphertext"]))).decode()
    out["unknown_sender"] = _close(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files: list[Path] = []
    for p in map(Path, args.images):
        files += sorted(x for x in p.rglob("*") if x.suffix.lower() in {".jpeg", ".jpg", ".png", ".dcm"}) if p.is_dir() else [p]

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    keys = KeyRing.generate()
    gate = SecurityGate(keys.transport_key, keys.watermark_key,
                        {"hospital-client-01": keys.verify_key},
                        out / "dip_inbox", out / "quarantine", out / "audit_log.jsonl")
    rows, fig_cases = [], {}

    for f in files:
        t0 = time.perf_counter()
        clean = protect(f, keys)
        t_protect = 1e3 * (time.perf_counter() - t0)
        body = _open(clean)
        orig = load_grayscale(f)
        raw_png = len(_png_bytes(orig))
        for name, pkg in attacks(clean, keys, f).items():
            t1 = time.perf_counter()
            res = gate.receive(pkg, f"{f.stem}__{name}")
            t_gate = 1e3 * (time.perf_counter() - t1)
            dip = ingest(Path(res["dip_ready_path"])) if res["status"] == "ACCEPTED" else None
            rows.append({
                "image": f.name, "scenario": name, "expected": EXPECTED[name],
                "decision": res["status"], "reason_code": res["reason_code"],
                "detail": res["detail"], "correct": res["status"] == EXPECTED[name],
                "tampered_blocks": res.get("tampered_blocks"), "total_blocks": res.get("total_blocks"),
                "gate_ms": round(t_gate, 1), "protect_ms": round(t_protect, 1) if name == "clean" else "",
                "psnr_watermark_db": round(body["_psnr_db"], 2) if name == "clean" else "",
                "package_bytes": len(pkg), "lossless_png_bytes": raw_png,
                "dip_quality_pass": dip["quality_pass"] if dip else "",
            })
            if f == files[0] and name in {"clean", "pixel_edit_insider", "copy_move_insider",
                                          "watermark_stripped_jpeg"}:
                fig_cases[name] = res

    with (out / "security_results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    clean_rows = [r for r in rows if r["scenario"] == "clean"]
    summary = {
        "images": len(files), "packages_tested": len(rows),
        "decisions_correct": sum(r["correct"] for r in rows),
        "clean_accepted": sum(r["decision"] == "ACCEPTED" for r in clean_rows),
        "attacks_rejected": sum(r["decision"] == "REJECTED" for r in rows if r["scenario"] != "clean"),
        "attacks_total": sum(r["scenario"] != "clean" for r in rows),
        "mean_psnr_db": float(np.mean([r["psnr_watermark_db"] for r in clean_rows])),
        "mean_protect_ms": float(np.mean([r["protect_ms"] for r in clean_rows])),
        "mean_gate_ms_clean": float(np.mean([r["gate_ms"] for r in clean_rows])),
        "mean_size_overhead_pct": float(np.mean(
            [100 * (r["package_bytes"] / r["lossless_png_bytes"] - 1) for r in clean_rows])),
        "reason_codes": {s: sorted({r["reason_code"] for r in rows if r["scenario"] == s})
                         for s in EXPECTED},
    }
    (out / "security_summary.json").write_text(json.dumps(summary, indent=2))

    # figure for the first image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f0 = files[0]
    orig = load_grayscale(f0)
    b0 = _open(protect(f0, keys))
    wm = _decrypt(b0, keys)
    fig, ax = plt.subplots(1, 5, figsize=(22, 5))
    ax[0].imshow(orig, cmap="gray"); ax[0].set_title("Original")
    ax[1].imshow(wm, cmap="gray"); ax[1].set_title(f"Watermarked (PSNR {watermark.psnr(orig, wm):.1f} dB)")
    ax[2].imshow((wm.astype(int) - orig.astype(int)), cmap="bwr", vmin=-1, vmax=1)
    ax[2].set_title("Difference (max ±1 grey level)")
    for k, (case, a) in enumerate([("pixel_edit_insider", ax[3]), ("copy_move_insider", ax[4])]):
        r = fig_cases[case]
        a.imshow(orig, cmap="gray")
        tm = np.array(r["tamper_map"]) if r.get("tamper_map") else None
        if tm is not None:
            up = np.kron(tm, np.ones((watermark.BLOCK, watermark.BLOCK)))
            a.imshow(np.ma.masked_where(up == 0, up), cmap="autumn", alpha=0.8,
                     extent=(0, up.shape[1], up.shape[0], 0))
        a.set_title(f"{case}\n{r['reason_code']}: {r['detail']}", fontsize=9)
    for a in ax: a.axis("off")
    plt.tight_layout(); plt.savefig(out / "security_demo_figure.png", dpi=110); plt.close()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
