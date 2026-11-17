"""DIP ingest for images released by the SecurityGate.

Runs the DIP module's first steps (metadata, quality checks, normalisation,
geometry) on files in the DIP inbox and returns arrays in the exact format
used by the project's U-Net stage (512x512 aspect-preserving letterbox,
TorchXRayVision scaling to [-1024, 1024]) and classifier stage (224x224).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

MIN_SIDE = 256          # reject thumbnails
MIN_DYNAMIC_RANGE = 40  # p99 - p1 in grey levels; catches blank / saturated images


def letterbox(img: Image.Image, size: int) -> tuple[Image.Image, tuple[int, int, int, int]]:
    w, h = img.size
    s = min(size / w, size / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    canvas = Image.new("L", (size, size), 0)
    x, y = (size - nw) // 2, (size - nh) // 2
    canvas.paste(img.resize((nw, nh), Image.Resampling.BILINEAR), (x, y))
    return canvas, (x, y, nw, nh)


def ingest(png_path: Path) -> dict:
    png_path = Path(png_path)
    meta = json.loads(png_path.with_suffix(".json").read_text())
    img = Image.open(png_path).convert("L")
    arr = np.asarray(img, dtype=np.uint8)
    p1, p99 = np.percentile(arr, [1, 99])
    checks = {
        "min_side_ok": min(arr.shape) >= MIN_SIDE,
        "dynamic_range_ok": (p99 - p1) >= MIN_DYNAMIC_RANGE,
        "not_constant": arr.std() > 1.0,
    }
    report = {"file": str(png_path), "image_id": meta["image_id"],
              "width": arr.shape[1], "height": arr.shape[0],
              "aspect_ratio": arr.shape[1] / arr.shape[0],
              "p1": float(p1), "p99": float(p99), **checks,
              "quality_pass": all(checks.values())}
    if report["quality_pass"]:
        seg_canvas, geom = letterbox(img, 512)
        seg_input = (2.0 * (np.asarray(seg_canvas, np.float32) / 255.0) - 1.0) * 1024.0
        report["unet_input_shape"] = list(seg_input.shape)
        report["letterbox_geometry_512"] = geom
        report["_unet_input"] = seg_input          # feed to the U-Net
    return report
