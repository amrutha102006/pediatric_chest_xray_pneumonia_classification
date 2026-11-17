"""Command-line final run: retrain frozen settings, calibrate on validation, test ONCE.

  python -m bayes_opt.final_eval --root .. --experiment C --params baseline --seeds 42 43 44
  python -m bayes_opt.final_eval --root .. --experiment C --params best     --seeds 42 43 44
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .data_ops import BASELINE_PARAMS, build_cache, load_manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--experiment", choices=["B", "C"], required=True)
    ap.add_argument("--params", default="best", help="'best', 'baseline' or a path to a json")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--min-sensitivity", type=float, default=0.99)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--cache", default="experiments/bayes_opt/cache512")
    ap.add_argument("--out", default="experiments/bayes_opt/fast")
    ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args()

    from .fast_gpu import final_run, master_table, print_table
    root = Path(a.root).resolve(); out = root / a.out
    if a.params == "baseline":
        p, tag = dict(BASELINE_PARAMS[a.experiment]), "baseline"
    else:
        src = out / f"experiment_{a.experiment}" / "best_params.json" if a.params == "best" else Path(a.params)
        p, tag = json.loads(src.read_text())["params"], "optimized"
    rows = load_manifest(root)
    build_cache(root, root / a.cache, rows)
    final_run(a.experiment, rows, root / a.cache, out, p, tag, tuple(a.seeds), a.epochs, a.min_sensitivity,
              a.workers, pretrained=not a.no_pretrained)
    print_table(master_table(out, out / "master_comparison_table.csv"))


if __name__ == "__main__":
    main()
