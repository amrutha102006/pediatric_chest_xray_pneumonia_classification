"""Command-line Bayesian search (same engine as the notebook).

  python -m bayes_opt.optimize --root .. --experiment B --trials 15 --epochs 5
  python -m bayes_opt.optimize --root .. --experiment C --trials 20 --epochs 5

Selection uses train + validation only; the test split is never loaded here.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .data_ops import build_cache, load_manifest, select


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="project root (folder containing data/ and experiments/)")
    ap.add_argument("--experiment", choices=["B", "C"], required=True)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--cache", default="experiments/bayes_opt/cache512")
    ap.add_argument("--out", default="experiments/bayes_opt/fast")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true", help="offline smoke test only")
    a = ap.parse_args()

    from .fast_gpu import run_search
    root = Path(a.root).resolve()
    rows = select(load_manifest(root), exclude="test")
    build_cache(root, root / a.cache, rows)
    _, best = run_search(a.experiment, rows, root / a.cache, root / a.out, a.trials, a.epochs, a.seed,
                         a.workers, pretrained=not a.no_pretrained)
    print("\nBEST:", json.dumps(best, indent=1))


if __name__ == "__main__":
    main()
