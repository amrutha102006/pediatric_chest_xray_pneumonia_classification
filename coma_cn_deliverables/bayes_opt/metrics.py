"""Classification metrics in plain NumPy (no scikit-learn / pandas needed)."""

from __future__ import annotations

import math

import numpy as np


def roc_curve(y, score):
    """Returns fpr, tpr over distinct thresholds (same definition as scikit-learn)."""
    y = np.asarray(y, int); s = np.asarray(score, float)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    distinct = np.where(np.diff(s))[0]
    idx = np.r_[distinct, len(y) - 1]
    tps = np.cumsum(y)[idx]; fps = (idx + 1) - tps
    tps = np.r_[0, tps]; fps = np.r_[0, fps]
    P, N = max(tps[-1], 1), max(fps[-1], 1)
    return fps / N, tps / P


def roc_auc(y, score) -> float:
    y = np.asarray(y, int)
    if len(set(y.tolist())) < 2:
        return float("nan")
    fpr, tpr = roc_curve(y, score)
    return float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))


def pr_curve(y, score):
    """Returns precision, recall (step curve, scikit-learn convention)."""
    y = np.asarray(y, int); s = np.asarray(score, float)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    idx = np.r_[np.where(np.diff(s))[0], len(y) - 1]
    tps = np.cumsum(y)[idx]; fps = (idx + 1) - tps
    precision = tps / np.maximum(tps + fps, 1)
    recall = tps / max(tps[-1], 1)
    return np.r_[1.0, precision], np.r_[0.0, recall]


def average_precision(y, score) -> float:
    y = np.asarray(y, int)
    if y.sum() == 0:
        return float("nan")
    p, r = pr_curve(y, score)
    return float(np.sum(np.diff(r) * p[1:]))


def metrics_at(y, prob, thr: float = 0.5) -> dict:
    y = np.asarray(y, int); prob = np.asarray(prob, float); pred = (prob >= thr).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1); prec = tp / max(tp + fp, 1)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"threshold": float(thr), "accuracy": (tp + tn) / max(len(y), 1), "balanced_accuracy": (sens + spec) / 2,
            "precision": prec, "sensitivity": sens, "specificity": spec,
            "f1": 2 * prec * sens / max(prec + sens, 1e-12), "mcc": ((tp * tn) - (fp * fn)) / den if den else 0.0,
            "roc_auc": roc_auc(y, prob), "pr_auc": average_precision(y, prob),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def calibrate_threshold(y, prob, min_sensitivity: float = 0.99) -> float:
    """Validation-only threshold: maximise MCC subject to sensitivity >= min_sensitivity.

    Ties are broken towards 0.5 so the operating point does not drift for no gain.
    """
    best = (-2.0, 0.0, 0.5)
    for t in np.round(np.arange(0.05, 0.951, 0.005), 3):
        m = metrics_at(y, prob, t)
        if m["sensitivity"] < min_sensitivity:
            continue
        best = max(best, (round(m["mcc"], 6), -abs(t - 0.5), float(t)))
    return float(best[2])
