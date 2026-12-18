"""Run all Step 3B Network Emulation, Protocol Overhead, Ablation & Concurrency Benchmarks (Tracks E, F, G, J)."""

from __future__ import annotations

import json
import os
import platform
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

GATE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = GATE_ROOT.parent
SRC_DIR = GATE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_gate.benchmarks_3a import resolve_manifest_and_images  # noqa: E402
from cn_gate.benchmarks_3b import run_track_e, run_track_f, run_track_g, run_track_j  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    out_dir = GATE_ROOT / "results" / "step3b_network_and_system"
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80, flush=True)
    print("STEP 3B BENCHMARKS: NETWORK, PROTOCOL, ABLATION & CONCURRENCY (TRACKS E, F, G, J)", flush=True)
    print("=" * 80, flush=True)

    splits = resolve_manifest_and_images(PROJECT_ROOT)
    print(f"Manifest resolved: test={len(splits['test'])} scans", flush=True)

    print("\n[Track E] Network Emulation Profiles (LAN, WAN, Constrained, Poor)...", flush=True)
    df_e = run_track_e(splits, out_dir)
    print(df_e.to_string(index=False), flush=True)

    print("\n[Track F] Protocol Overhead Comparison (Raw PNG, TLS 1.3, SXTV1, SXTV2)...", flush=True)
    df_f = run_track_f(splits, out_dir)
    print(df_f.to_string(index=False), flush=True)

    print("\n[Track G] Component Ablation Study (8 Configurations)...", flush=True)
    df_g = run_track_g(splits, out_dir)
    print(df_g.to_string(index=False), flush=True)

    print("\n[Track J] Concurrency & Scalability Stress Test (1, 5, 10, 25, 50 senders)...", flush=True)
    df_j = run_track_j(splits, out_dir)
    print(df_j.to_string(index=False), flush=True)

    # Identify saturation threshold (where p95 latency > 2x baseline or throughput peaks)
    peak_row = df_j.loc[df_j["throughput_scans_per_sec"].idxmax()]
    meta = {
        "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": sys.version.split()[0],
        "sqlite_version": sqlite3.sqlite_version,
        "cpu_logical_cores": os.cpu_count(),
        "peak_concurrency_throughput_senders": int(peak_row["concurrent_senders"]),
        "peak_throughput_scans_per_sec": float(peak_row["throughput_scans_per_sec"]),
        "outputs": [
            "trackE_network_emulation_profiles.csv",
            "trackF_protocol_overhead_comparison.csv",
            "trackG_component_ablation_study.csv",
            "trackJ_concurrency_scalability.csv",
        ],
    }
    (out_dir / "run_metadata_and_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nAll Step 3B benchmarks completed in {meta['total_runtime_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
