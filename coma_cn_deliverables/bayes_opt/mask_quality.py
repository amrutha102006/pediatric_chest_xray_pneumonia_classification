"""Mask-quality descriptors that do NOT need ground-truth masks (numpy/scipy only).

The Kaggle pediatric dataset has no reference lung masks, so Dice / IoU cannot
be computed. These descriptors flag implausible masks for visual review; they
do not measure anatomical accuracy.

usage:
  python -m bayes_opt.mask_quality --root .. --params ..\\experiments\\bayes_opt\\fast\\experiment_C\\best_params.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from .data_ops import (BASELINE_PARAMS, _convex_hull, build_cache, load_cached, load_manifest, refine_lung,
                       write_csv)

FLAGS = {
    "empty": lambda d: d["coverage_pct"] == 0,
    "low_coverage(<25%)": lambda d: d["coverage_pct"] < 25,
    "high_coverage(>60%)": lambda d: d["coverage_pct"] > 60,
    "missing_lung": lambda d: min(d["right_pct"], d["left_pct"]) < 3,
    "lr_imbalance(ratio>2.5)": lambda d: d["lr_ratio"] > 2.5,
    "fragmented(>2 comps/lung)": lambda d: max(d["right_components"], d["left_components"]) > 2,
    "touches_border": lambda d: d["border_contact"],
}


def _solidity(m: np.ndarray) -> float:
    return 0.0 if m.sum() < 10 else float(m.sum() / max(_convex_hull(m).sum(), 1))


def describe(right: np.ndarray, left: np.ndarray) -> dict:
    comb = right | left
    rp, lp = 100 * right.mean(), 100 * left.mean()
    _, rc = ndimage.label(right); _, lc = ndimage.label(left)
    border = comb[0].any() or comb[-1].any() or comb[:, 0].any() or comb[:, -1].any()
    return {"coverage_pct": 100 * comb.mean(), "right_pct": rp, "left_pct": lp,
            "lr_ratio": max(rp, lp) / max(min(rp, lp), 1e-6),
            "right_components": rc, "left_components": lc,
            "solidity_right": _solidity(right), "solidity_left": _solidity(left),
            "border_contact": bool(border)}


def audit(rows: list[dict], cache: Path, versions: dict) -> list[dict]:
    """versions: name -> params (None = raw M0). Returns one record per image per version."""
    out = []
    for r in rows:
        _, rm, lm = load_cached(cache, r["cache_key"])
        for name, p in versions.items():
            R, L = (rm, lm) if p is None else (refine_lung(rm, p), refine_lung(lm, p))
            d = describe(R, L)
            d.update(filename=r["filename"], cls=r["class"], split=r["corrected_split"], version=name)
            for f, fn in FLAGS.items():
                d[f] = bool(fn(d))
            out.append(d)
    return out


def summarise(records: list[dict]) -> list[dict]:
    keys = sorted({(d["version"], d["cls"]) for d in records})
    summary = []
    for v, c in keys:
        g = [d for d in records if d["version"] == v and d["cls"] == c]
        s = {"version": v, "class": c, "n": len(g),
             "coverage_mean": round(float(np.mean([d["coverage_pct"] for d in g])), 3),
             "coverage_median": round(float(np.median([d["coverage_pct"] for d in g])), 3),
             "solidity_mean": round(float(np.mean([(d["solidity_right"] + d["solidity_left"]) / 2 for d in g])), 4),
             "comps_right_mean": round(float(np.mean([d["right_components"] for d in g])), 3),
             "comps_left_mean": round(float(np.mean([d["left_components"] for d in g])), 3)}
        for f in FLAGS:
            s[f + "_n"] = sum(d[f] for d in g)
        s["any_flag_n"] = sum(any(d[f] for f in FLAGS) for d in g)
        summary.append(s)
    return summary


def print_summary(summary: list[dict]) -> None:
    cols = [f"{s['version']}/{s['class']}" for s in summary]
    keys = [k for k in summary[0] if k not in ("version", "class")]
    w = max(len(k) for k in keys)
    print(" " * (w + 2) + "".join(f"{c:>20}" for c in cols))
    for k in keys:
        print(f"{k:<{w}}  " + "".join(f"{str(s[k]):>20}" for s in summary))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--params", default=None, help="best_params.json from the Exp C search")
    ap.add_argument("--cache", default="experiments/bayes_opt/cache512")
    ap.add_argument("--out", default="experiments/bayes_opt/mask_quality")
    ap.add_argument("--splits", default="train,val,test")
    a = ap.parse_args()
    root = Path(a.root).resolve(); out = root / a.out; out.mkdir(parents=True, exist_ok=True)
    splits = set(a.splits.split(","))
    rows = [r for r in load_manifest(root) if r["corrected_split"] in splits]
    build_cache(root, root / a.cache, rows)
    versions = {"M0": None, "M1": BASELINE_PARAMS["C"]}
    if a.params:
        versions["optimized"] = json.loads(Path(a.params).read_text())["params"]
    recs = audit(rows, root / a.cache, versions)
    write_csv(out / "mask_quality_per_image.csv", recs)
    s = summarise(recs); write_csv(out / "mask_quality_summary.csv", s)
    print_summary(s)


if __name__ == "__main__":
    main()
