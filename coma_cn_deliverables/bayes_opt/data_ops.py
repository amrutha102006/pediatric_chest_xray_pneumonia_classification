"""Torch-free data and segmentation operations (cache, M0->mask refinement, geometry)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import csv
import re

import numpy as np
from PIL import Image
from scipy import ndimage

PORTABLE_MANIFEST = Path("experiments/baseline_2_unet/results/full_dataset/full_segmentation_manifest_PORTABLE.csv")
CACHE_SIZE = 512                      # long side of the cached working copy
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLASS_TO_IDX = {"NORMAL": 0, "PNEUMONIA": 1}

# Settings that reproduce the previously recorded experiments inside this pipeline.
BASELINE_PARAMS = {
    "B": dict(geometry="resize", lr=1e-4, weight_decay=1e-2, batch_size=16, label_smoothing=0.0,
              class_weight_power=1.0, rotation_deg=0.0, scale_min=1.0, intensity_jitter=0.0,
              dropout=0.0, freeze="none"),
    "C": dict(geometry="letterbox", lr=1e-4, weight_decay=1e-4, batch_size=8, label_smoothing=0.0,
              class_weight_power=1.0, rotation_deg=0.0, scale_min=1.0, intensity_jitter=0.0,
              dropout=0.0, freeze="none",
              # segmentation post-processing that reproduces M1
              min_component_frac=0.005, close_radius=0, convex_hull=False, dilate_px=0,
              outside_alpha=0.0, outside_fill="zero", hflip=False),
}
# AdamW default weight_decay is 0.01 -> Exp B used it implicitly; Exp C set 1e-4 explicitly.
BASELINE_PARAMS["B"]["hflip"] = True   # Exp B used RandomHorizontalFlip(0.5); Exp C used none


# --------------------------------------------------------------------- data
# The manifest is handled as a plain list of dicts (no pandas: some Windows
# environments have a broken pandas/numpy binary combination).
def load_manifest(root: Path) -> list[dict]:
    with open(Path(root) / PORTABLE_MANIFEST, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("status", "SUCCESS") == "SUCCESS"]
    for r in rows:
        r["label"] = CLASS_TO_IDX[r["class"].upper()]
        r["cache_key"] = f"{r['corrected_split']}__{r['class']}__{re.sub(r'[.][^.]+$', '', r['filename'])}"
    return rows


def select(rows: list[dict], split: str | None = None, exclude: str | None = None) -> list[dict]:
    return [r for r in rows if (split is None or r["corrected_split"] == split)
            and (exclude is None or r["corrected_split"] != exclude)]


def column(rows: list[dict], key: str) -> list:
    return [r[key] for r in rows]


def labels(rows: list[dict]) -> np.ndarray:
    return np.array([r["label"] for r in rows], dtype=np.int64)


def counts(rows: list[dict]) -> dict:
    out: dict = {}
    for r in rows:
        k = (r["corrected_split"], r["class"]); out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def write_csv(path: Path, rows: list[dict]) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    keys: list = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _cache_ok(path: Path) -> bool:
    try:
        with np.load(path) as z:
            return "img" in z.files and "left" in z.files
    except Exception:  # noqa: BLE001
        return False


def build_cache(root: Path, cache_dir: Path, rows: list[dict], log_every: int = 250) -> None:
    """Store each X-ray (long side 512, aspect preserved) with its raw M0 right/left masks.

    The cache keeps the original aspect ratio so that both 'resize' and
    'letterbox' geometry can be produced later, and keeps M0 (not M1) so the
    mask post-processing itself can be optimised.
    """
    root, cache_dir = Path(root), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, r in enumerate(rows):
        out = cache_dir / f"{r['cache_key']}.npz"
        if out.exists() and _cache_ok(out):
            continue
        img = Image.open(root / r["source_path"]).convert("L")
        w, h = img.size
        s = CACHE_SIZE / max(w, h)
        size = (max(1, round(w * s)), max(1, round(h * s)))
        im = np.asarray(img.resize(size, Image.Resampling.BILINEAR), np.uint8)
        rm = np.asarray(Image.open(root / r["M0_right_path"]).convert("L").resize(size, Image.Resampling.NEAREST)) > 0
        lm = np.asarray(Image.open(root / r["M0_left_path"]).convert("L").resize(size, Image.Resampling.NEAREST)) > 0
        tmp = out.with_name(out.stem + ".tmp.npz")          # atomic write: a killed run never
        np.savez_compressed(tmp, img=im, right=np.packbits(rm), left=np.packbits(lm),
                            shape=np.array(im.shape), orig=np.array([w, h]))
        os.replace(tmp, out)                                 # leaves a half-written cache file
        if (i + 1) % log_every == 0:
            print(f"cached {i+1}/{len(rows)}  ({time.time()-t0:.0f}s)", flush=True)


def load_cached(cache_dir: Path, key: str):
    z = np.load(cache_dir / f"{key}.npz")
    shp = tuple(z["shape"]); n = shp[0] * shp[1]
    right = np.unpackbits(z["right"])[:n].reshape(shp).astype(bool)
    left = np.unpackbits(z["left"])[:n].reshape(shp).astype(bool)
    return z["img"], right, left


# ------------------------------------------------------- segmentation tuning
def _disk(r: int) -> np.ndarray:
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def _convex_hull(mask: np.ndarray) -> np.ndarray:
    """Filled convex hull of a binary mask (scipy + PIL, no scikit-image needed)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return mask
    from scipy.spatial import ConvexHull, QhullError
    from PIL import ImageDraw
    pts = np.stack([xs, ys], 1)
    try:
        hull = pts[ConvexHull(pts).vertices]
    except QhullError:                                       # collinear pixels
        return mask
    canvas = Image.new("1", (mask.shape[1], mask.shape[0]), 0)  # IoU ~0.998 vs skimage.convex_hull_image
    ImageDraw.Draw(canvas).polygon([(float(x), float(y)) for x, y in hull], fill=1, outline=1)
    return np.asarray(canvas, dtype=bool) | mask


def refine_lung(mask: np.ndarray, p: dict) -> np.ndarray:
    """Post-process one lung. With BASELINE_PARAMS['C'] this equals the project's M1 rule."""
    m = ndimage.binary_fill_holes(mask)
    lab, n = ndimage.label(m)
    if n:
        sizes = np.bincount(lab.ravel())[1:]
        thr = max(16 * (CACHE_SIZE / 1500) ** 2, p["min_component_frac"] * sizes.max())
        m = np.isin(lab, np.where(sizes >= thr)[0] + 1)
    if p["close_radius"] > 0:
        m = _close(m, p["close_radius"])
        m = ndimage.binary_fill_holes(m)
    if p["convex_hull"]:
        m = _convex_hull(m)
    if p["dilate_px"] > 0:
        m = _dilate(m, p["dilate_px"])
    return m


# Disk-shaped dilation/closing via the Euclidean distance transform: identical to
# morphology with a disk of radius r, but O(N) instead of O(N * r^2).
def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    if not m.any():
        return m
    return ndimage.distance_transform_edt(~m) <= r


def _close(m: np.ndarray, r: int) -> np.ndarray:
    pad = r + 1
    mp = np.pad(m, pad)
    d = ndimage.distance_transform_edt(~mp) <= r if mp.any() else mp
    e = ndimage.distance_transform_edt(d) > r
    return e[pad:-pad, pad:-pad]


def lung_mask(right: np.ndarray, left: np.ndarray, p: dict) -> np.ndarray:
    return refine_lung(right, p) | refine_lung(left, p)


def apply_mask(img: np.ndarray, mask: np.ndarray, p: dict) -> np.ndarray:
    fill = 0.0 if p["outside_fill"] == "zero" else float(img[mask].mean()) if mask.any() else 0.0
    a = p["outside_alpha"]
    out = np.where(mask, img, a * img + (1 - a) * fill)
    return np.clip(out, 0, 255).astype(np.uint8)


# ------------------------------------------------- per-image pre-processing
def prep_one(key: str, cache_dir: str, exp: str, geometry: str, seg: dict | None) -> np.ndarray:
    """Cache -> (Exp C: refined lung mask applied) -> 224x224 uint8. Torch-free, so cheap in worker processes."""
    img, right, left = load_cached(Path(cache_dir), key)
    if exp == "C":
        img = apply_mask(img, lung_mask(right, left, seg), seg)
    return to_square(img, geometry)


# ---------------------------------------------------------------- geometry
def to_square(img: np.ndarray, geometry: str, size: int = 224) -> np.ndarray:
    pil = Image.fromarray(img)
    if geometry == "resize":
        return np.asarray(pil.resize((size, size), Image.Resampling.BILINEAR))
    w, h = pil.size
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    canvas = Image.new("L", (size, size), 0)
    canvas.paste(pil.resize((nw, nh), Image.Resampling.LANCZOS), ((size - nw) // 2, (size - nh) // 2))
    return np.asarray(canvas)


