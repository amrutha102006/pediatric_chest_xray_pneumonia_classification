"""Plots and segmentation outputs for the final runs (matplotlib + numpy only)."""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np

from .data_ops import BASELINE_PARAMS, apply_mask, load_cached, lung_mask, refine_lung, write_csv
from .metrics import metrics_at, pr_curve, roc_curve


def _plt():
    import matplotlib
    import matplotlib.pyplot as plt
    if "inline" not in matplotlib.get_backend().lower():
        matplotlib.use("Agg")
    return plt


def plots(out: Path, hist: list[dict], y, prob, thr_cal: float) -> None:
    plt = _plt(); out = Path(out)
    ep = [h["epoch"] for h in hist]
    fig = plt.figure(figsize=(6, 4))
    plt.plot(ep, [h["train_loss"] for h in hist], "o-", label="train")
    plt.plot(ep, [h["val_loss"] for h in hist], "o-", label="validation")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.title("Loss curves"); plt.tight_layout()
    plt.savefig(out / "loss_curves.png", dpi=120); plt.close(fig)

    fpr, tpr = roc_curve(y, prob); pr, rc = pr_curve(y, prob)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot(fpr, tpr); ax[0].plot([0, 1], [0, 1], "--", c="grey")
    ax[0].set(xlabel="1 - specificity", ylabel="sensitivity", title="ROC (test)")
    ax[1].step(rc, pr, where="post"); ax[1].set(xlabel="recall", ylabel="precision", title="Precision-recall (test)")
    plt.tight_layout(); plt.savefig(out / "roc_pr_curves.png", dpi=120); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    for a, t in zip(axs, [0.5, thr_cal]):
        m = metrics_at(y, prob, t); cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        a.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            a.text(j, i, str(v), ha="center", va="center", fontsize=14)
        a.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["NORMAL", "PNEUMONIA"], yticklabels=["NORMAL", "PNEUMONIA"],
              xlabel="predicted", ylabel="actual", title=f"threshold {t:.3f}")
    plt.tight_layout(); plt.savefig(out / "confusion_matrices.png", dpi=120); plt.close(fig)


def segmentation_outputs(cache: Path, rows: list[dict], p: dict, out: Path, n_show: int = 8) -> float:
    """Original, right, left, combined, overlay, M1 masked, optimised mask/overlay/masked + coverage CSV.

    Returns mean mask post-processing time per image (seconds, 512-px scale).
    """
    plt = _plt(); cache = Path(cache)
    seg_dir = Path(out) / "segmentation"; seg_dir.mkdir(parents=True, exist_ok=True)
    m1p = BASELINE_PARAMS["C"]
    cov, t_seg = [], []
    for r in rows:
        img, rm, lm = load_cached(cache, r["cache_key"])
        t0 = time.perf_counter(); opt = lung_mask(rm, lm, p); t_seg.append(time.perf_counter() - t0)
        m1 = lung_mask(rm, lm, m1p)
        cov.append({"filename": r["filename"], "class": r["class"], "split": r["corrected_split"],
                    "M1_coverage_pct": round(100 * m1.mean(), 4), "optimized_coverage_pct": round(100 * opt.mean(), 4),
                    "added_pct_of_image": round(100 * (opt & ~m1).mean(), 4),
                    "removed_pct_of_image": round(100 * (m1 & ~opt).mean(), 4), "empty_optimized": not opt.any()})
    write_csv(seg_dir / "mask_coverage_M1_vs_optimized.csv", cov)

    rng = random.Random(1); pick = []
    for c in ["NORMAL", "PNEUMONIA"]:
        pool = [r for r in rows if r["class"] == c]
        pick += rng.sample(pool, min(n_show // 2, len(pool)))
    cols = ["original", "right lung (M1)", "left lung (M1)", "combined M1", "M1 overlay", "M1 masked",
            "optimized mask", "optimized overlay", "optimized masked"]
    fig, ax = plt.subplots(len(pick), len(cols), figsize=(2.2 * len(cols), 2.4 * len(pick)))
    ax = np.atleast_2d(ax)
    for i, r in enumerate(pick):
        img, rm, lm = load_cached(cache, r["cache_key"])
        R, L = refine_lung(rm, m1p), refine_lung(lm, m1p); m1 = R | L; opt = lung_mask(rm, lm, p)
        panels = [img, R, L, m1, (img, m1), apply_mask(img, m1, m1p), opt, (img, opt), apply_mask(img, opt, p)]
        for j, pnl in enumerate(panels):
            a = ax[i, j]
            if isinstance(pnl, tuple):
                a.imshow(pnl[0], cmap="gray"); a.imshow(np.ma.masked_where(~pnl[1], pnl[1]), cmap="autumn", alpha=0.35)
            else:
                a.imshow(pnl, cmap="gray")
            a.axis("off")
            if i == 0:
                a.set_title(cols[j], fontsize=8)
        ax[i, 0].text(0, -10, f"{r['class']} {r['filename'][:22]}", fontsize=6)
    plt.tight_layout(); plt.savefig(seg_dir / "segmentation_panel.png", dpi=110); plt.close(fig)
    return float(np.mean(t_seg))
