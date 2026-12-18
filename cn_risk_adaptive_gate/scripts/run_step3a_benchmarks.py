"""Run all Step 3A Security, Watermark, and Downstream AI Benchmarks (Tracks A, B, C, D, H, I)."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

GATE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = GATE_ROOT.parent
SRC_DIR = GATE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_gate.benchmarks_3a import (  # noqa: E402
    resolve_manifest_and_images,
    run_track_a,
    run_track_b,
    run_track_c,
    run_track_d,
    run_track_h,
    run_track_i,
)


def main() -> None:
    t_start = time.perf_counter()
    out_dir = GATE_ROOT / "results" / "step3a_security_watermark_ai"
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80, flush=True)
    print("STEP 3A BENCHMARKS: SECURITY, WATERMARK & DOWNSTREAM AI (TRACKS A, B, C, D, H, I)", flush=True)
    print("=" * 80, flush=True)

    splits = resolve_manifest_and_images(PROJECT_ROOT)
    print(
        f"Manifest resolved (zero leakage): train={len(splits['train'])}, "
        f"val={len(splits['val'])}, test={len(splits['test'])}",
        flush=True,
    )

    print("\n[Track A] Dataset stats & multi-resolution latency...", flush=True)
    df_a = run_track_a(splits, out_dir)
    print(df_a.to_string(index=False), flush=True)

    print("\n[Track B] Attack & transform evaluation by category...", flush=True)
    df_b = run_track_b(splits, out_dir)
    print(df_b.to_string(index=False), flush=True)

    print("\n[Track C] Watermark block-size sweep (4x4, 8x8, 16x16, 32x32)...", flush=True)
    df_c = run_track_c(splits, out_dir)
    print(df_c.to_string(index=False), flush=True)

    print("\n[Track D] Validation tuning (val) & adaptive vs fixed test evaluation (test)...", flush=True)
    df_d_tune, df_d_test = run_track_d(splits, out_dir)
    print(df_d_test.to_string(index=False), flush=True)

    print("\n[Track H] Pixel-level tamper localization metrics (Small/Medium/Large)...", flush=True)
    df_h = run_track_h(splits, out_dir)
    print(df_h.to_string(index=False), flush=True)

    print("\n[Track I] Downstream DenseNet-121 AI impact on 624 test images...", flush=True)
    df_i = run_track_i(PROJECT_ROOT, splits, out_dir)
    print(df_i.to_string(index=False), flush=True)

    summary_meta = {
        "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "outputs": [
            "trackA_dataset_and_resolution_stats.csv",
            "trackB_attack_evaluation_by_category.csv",
            "trackC_watermark_block_size_sweep.csv",
            "trackD_validation_tuning_log.csv",
            "trackD_adaptive_vs_fixed_test_comparison.csv",
            "trackH_tamper_localization_metrics.csv",
            "trackI_downstream_ai_impact.csv",
        ],
    }
    (out_dir / "step3a_run_metadata.json").write_text(json.dumps(summary_meta, indent=2), encoding="utf-8")
    print(f"\nAll Step 3A benchmarks finished in {summary_meta['total_runtime_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
