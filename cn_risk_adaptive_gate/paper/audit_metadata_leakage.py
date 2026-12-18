"""Audit whether raw image file properties [width, height, aspect_ratio, file_bytes]
predict pneumonia vs. normal labels across corrected_split_manifest.csv (Phase A.2),
and reconcile dataset accounting with dataset_audit_summary.csv (Phase A.3).
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def resolve_local_path(project_root: Path, raw_path: str) -> Path:
    p = raw_path.replace("\\", "/")
    for prefix in (
        "/content/drive/MyDrive/medical_xray_project/data/chest_xray/",
        "/content/drive/MyDrive/medical_xray_project/",
    ):
        if p.startswith(prefix):
            p = p[len(prefix) :]
    cand = project_root / "data" / "chest_xray" / p
    if cand.exists():
        return cand
    cand2 = project_root / p
    if cand2.exists():
        return cand2
    raise FileNotFoundError(f"Missing dataset image: {raw_path}")


def extract_features(project_root: Path, manifest_path: Path):
    splits = {"train": ([], []), "val": ([], []), "test": ([], [])}
    with open(manifest_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            sp = row["corrected_split"].strip()
            label = 1 if row["class"].strip().upper() == "PNEUMONIA" else 0
            local_p = resolve_local_path(project_root, row["path"])
            file_bytes = local_p.stat().st_size
            with Image.open(local_p) as im:
                w, h = im.size
            aspect = w / max(h, 1)
            splits[sp][0].append([float(w), float(h), float(aspect), float(file_bytes)])
            splits[sp][1].append(label)

    out = {}
    for sp, (feats, ys) in splits.items():
        out[sp] = (np.asarray(feats, dtype=np.float64), np.asarray(ys, dtype=np.int64))
    return out


def eval_clf(clf, X, y) -> dict:
    prob = clf.predict_proba(X)[:, 1]
    pred = clf.predict(X)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    return {
        "n": int(len(y)),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "sensitivity": round(tp / max(tp + fn, 1), 4),
        "specificity": round(tn / max(tn + fp, 1), 4),
        "roc_auc": round(float(roc_auc_score(y, prob)), 4),
    }


def main() -> None:
    paper_dir = Path(__file__).resolve().parent
    gate_root = paper_dir.parent
    project_root = gate_root.parent
    manifest_path = project_root / "colab_bundle" / "manifests" / "corrected_split_manifest.csv"

    # 1. Reconcile raw dataset folder counts (5,856 = 5,216 train + 16 val + 624 test)
    raw_dir = project_root / "data" / "chest_xray"
    raw_counts = {}
    for sp in ("train", "val", "test"):
        sp_dir = raw_dir / sp
        if sp_dir.exists():
            raw_counts[sp] = sum(1 for p in sp_dir.rglob("*") if p.is_file())
        else:
            raw_counts[sp] = None
    raw_total = sum(v for v in raw_counts.values() if isinstance(v, int))

    # 2. Extract pure metadata features [width, height, aspect_ratio, file_bytes]
    data = extract_features(project_root, manifest_path)
    X_tr, y_tr = data["train"]
    X_va, y_va = data["val"]
    X_te, y_te = data["test"]

    models = {
        "LogisticRegression_Balanced": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        ),
        "RandomForest_Balanced": RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1
        ),
    }

    report = {
        "features": ["width", "height", "aspect_ratio", "file_bytes"],
        "raw_disk_counts": {**raw_counts, "total": raw_total},
        "sanitized_counts": {sp: int(len(data[sp][1])) for sp in ("train", "val", "test")},
        "class_balance": {
            sp: {str(k): int(v) for k, v in sorted(Counter(data[sp][1].tolist()).items())}
            for sp in ("train", "val", "test")
        },
        "summary_stats": {
            sp: {
                "median_width": float(np.median(data[sp][0][:, 0])),
                "median_height": float(np.median(data[sp][0][:, 1])),
                "median_file_bytes": float(np.median(data[sp][0][:, 3])),
            }
            for sp in ("train", "val", "test")
        },
        "models": {},
    }

    for name, clf in models.items():
        clf.fit(X_tr, y_tr)
        res = {
            "train": eval_clf(clf, X_tr, y_tr),
            "val": eval_clf(clf, X_va, y_va),
            "test": eval_clf(clf, X_te, y_te),
        }
        if name == "RandomForest_Balanced":
            res["feature_importances"] = {
                feat: round(float(imp), 4)
                for feat, imp in zip(report["features"], clf.feature_importances_)
            }
        report["models"][name] = res

    out_path = paper_dir / "logs" / "metadata_leakage_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
