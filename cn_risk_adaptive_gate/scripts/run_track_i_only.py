"""Run ONLY Track I (Downstream DenseNet-121 AI Impact) using densenet121_Adaptive_M1_v2_run_data.pt."""

from __future__ import annotations

import sys
import time
from pathlib import Path

GATE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = GATE_ROOT.parent
SRC_DIR = GATE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_gate.benchmarks_3a import resolve_manifest_and_images, run_track_i  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    out_dir = GATE_ROOT / "results" / "step3a_security_watermark_ai"
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = resolve_manifest_and_images(PROJECT_ROOT)
    print(f"Running ONLY Track I on {len(splits['test'])} held-out test scans...", flush=True)
    df_i = run_track_i(PROJECT_ROOT, splits, out_dir)
    print(df_i.to_string(index=False), flush=True)
    print(f"\nCompleted Track I in {time.perf_counter() - t0:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
