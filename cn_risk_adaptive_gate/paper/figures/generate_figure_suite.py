"""Generate Bishal.zip-style GNUplot (.dat + .plt) scripts and vector (.eps + .pdf) figures
directly from verified empirical CSVs in cn_risk_adaptive_gate/results/ and colab_bundle/results/.
"""

from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG_DIR = Path(__file__).resolve().parent
GATE_ROOT = FIG_DIR.parents[1]
REPO_ROOT = GATE_ROOT.parent

# IEEE two-column serif typography matching Bishal.zip Times-Roman styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.9,
    "grid.color": "#444444",
    "grid.linestyle": ":",
    "grid.linewidth": 0.7,
    "ps.fonttype": 42,
    "pdf.fonttype": 42,
})


def load_csv(rel_path: str) -> list[dict[str, str]]:
    p = REPO_ROOT / rel_path
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save_vec(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.eps", format="eps", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG_DIR / f"{stem}.pdf", format="pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: Unified CN-DIP-Optimization Architecture Vector Schematic
# ---------------------------------------------------------------------------
def build_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.55), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")

    boxes = [
        (1.5, 19, 17, 13, "#EBF3FA", "#1F4E79", "1. Acquisition Enclave\n& SXTV2 Framing\n• 8×8 LSB-HMAC\n• AES-GCM + Ed25519\n• !4sIII Binary Frame"),
        (22.5, 19, 18, 13, "#FCEEEB", "#9E2A2B", "2. Mandatory\nSecurityGate Core\n• Registry & NonceDB\n• 100% Grid Watermark\n• SHA-256 Pixel Digest"),
        (44.5, 19, 18, 13, "#FFF6E5", "#9A5B00", "3. Hybrid Risk Engine\n& 4-Tier Admission\n• R = 0.6 max + 0.4 Σw·r\n• Inbox / Forensics /\n  Review / Quarantine"),
        (66.5, 19, 16, 13, "#E9F7EF", "#145A32", "4. Adaptive-M1 v2\nDIP Conditioning\n• UNet P_R, P_L (512²)\n• EDT Rules A–E\n• Stage 3 Rollback"),
        (86.0, 19, 12.5, 13, "#F2EEF8", "#4A235A", "5. Calibrated\nBackbone\n• WCE Classifier\n• Sens_val >= 0.99\n• Clinical Triage"),
    ]

    for x, y, w, h, fc, ec, txt in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0",
                               facecolor=fc, edgecolor=ec, linewidth=1.2)
        ax.add_patch(patch)
        lines = txt.split("\n")
        ax.text(x + w / 2, y + h - 2.3, lines[0], ha="center", va="center",
                fontsize=7.3, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h - 4.0, lines[1], ha="center", va="center",
                fontsize=7.3, fontweight="bold", color=ec)
        ax.text(x + 0.8, y + h - 7.8, "\n".join(lines[2:]), ha="left", va="center",
                fontsize=6.2, color="#111111", linespacing=1.28)

    for (x1, x2) in [(18.9, 22.1), (40.9, 44.1), (62.9, 66.1), (82.9, 85.6)]:
        arr = FancyArrowPatch((x1, 25.5), (x2, 25.5), arrowstyle="-|>", mutation_scale=9,
                              linewidth=1.2, color="#222222")
        ax.add_patch(arr)

    # Secondary policy stores below Step 2 & Step 3
    doors = [
        (22.0, 2.5, 18.0, 9.5, "#FDEDEC", "#922B21", "quarantine/ (CRITICAL)\nGate fail or R >= 0.85\n(Blocks AI inference)"),
        (43.0, 2.5, 18.5, 9.5, "#FEF5E7", "#B9770E", "manual_review/ (HIGH)\n0.55 <= R < 0.85\n(Spatial map held)"),
        (64.5, 2.5, 19.0, 9.5, "#E8F8F5", "#117A65", "enhanced_forensics/ (MED)\n0.25 <= R < 0.55\nPromotesClean -> dip_inbox/"),
    ]
    for x, y, w, h, fc, ec, txt in doors:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8",
                               facecolor=fc, edgecolor=ec, linewidth=1.0, linestyle="--")
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.2, color="#111111", linespacing=1.25)

    # Arrows down to repositories
    ax.add_patch(FancyArrowPatch((31.5, 18.6), (31.0, 12.3), arrowstyle="-|>", mutation_scale=8, linewidth=1.0, color="#922B21", linestyle="--"))
    ax.text(31.8, 15.4, "Fail Any\nCheck", fontsize=5.8, color="#922B21", fontweight="bold")
    ax.add_patch(FancyArrowPatch((52.5, 18.6), (52.2, 12.3), arrowstyle="-|>", mutation_scale=8, linewidth=1.0, color="#B9770E", linestyle="--"))
    ax.add_patch(FancyArrowPatch((57.0, 18.6), (72.0, 12.3), arrowstyle="-|>", mutation_scale=8, linewidth=1.0, color="#117A65", linestyle="--"))
    ax.add_patch(FancyArrowPatch((62.8, 29.0), (66.1, 29.0), arrowstyle="-|>", mutation_scale=8, linewidth=1.0, color="#145A32"))
    ax.text(64.5, 33.2, "LOW (dip_inbox/)", ha="center", fontsize=5.8, color="#145A32", fontweight="bold")

    save_vec(fig, "fig1_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Wire Framing Overhead (Track F) & Resolution Latency (Track A)
# ---------------------------------------------------------------------------
def build_fig2() -> None:
    rf = load_csv("cn_risk_adaptive_gate/results/step3b_network_and_system/trackF_protocol_overhead_comparison.csv")
    ra = load_csv("cn_risk_adaptive_gate/results/step3a_security_watermark_ai/trackA_dataset_and_resolution_stats.csv")
    res_rows = [r for r in ra if r["section"] == "Resolution_Latency_Benchmark"]

    # Emit Bishal.zip-style .dat
    dat_lines = ["# Index 0: Protocol Overhead (%) & Serialize+TX Latency (ms) [Track F]"]
    lbl_map = {
        "1_Raw_PNG": "Raw-PNG",
        "2_PNG_over_TLS13": "TLS-1.3",
        "3_Legacy_SXTV1_Base64": "SXTV1",
        "4_Proposed_SXTV2_Binary": "SXTV2",
    }
    for r in rf:
        dat_lines.append(f"{lbl_map[r['protocol']]}\t{r['overhead_pct_vs_raw']}\t{r['mean_serialize_tx_ms']}\t{r['throughput_mb_per_sec']}")
    dat_lines.extend(["", "", "# Index 1: Multi-Resolution Gate Latency (ms) [Track A]"])
    for r in res_rows:
        dat_lines.append(f"{r['split_or_resolution']}\t{r['mean_gate_latency_ms']}\t{r['p95_gate_latency_ms']}")
    (FIG_DIR / "fig2_protocol_and_resolution.dat").write_text("\n".join(dat_lines) + "\n", encoding="utf-8")

    plt_script = """set terminal postscript eps enhanced color solid colortext font "Times-Roman, 18"
set output 'fig2_protocol_and_resolution.eps'
set multiplot layout 1,2 title ""

set style line 1 lt 1 lw 2 pt 7 linecolor rgb "red"
set style line 2 lt 2 lw 2 pt 5 linecolor rgb "blue"
set style line 3 lt 1 lw 2 pt 9 linecolor rgb "#006400"
set grid ytics lc rgb "black" lw 1.2 lt 0
set style data histograms
set style histogram clustered gap 1
set style fill pattern border

set title "(a) Wire Overhead & Serialize+TX Latency" font "Times-Roman, 18"
set xlabel "Wire Protocol Format" font "Times-Roman, 16"
set ylabel "Overhead vs. Watermarked PNG (%)" font "Times-Roman, 16"
set y2label "Mean Serialize+TX (ms)" font "Times-Roman, 16"
set ytics nomirror
set y2tics
set yrange [0:38]
set y2range [0:48]
set key out center top horiz font "Times-Roman, 14"
plot 'fig2_protocol_and_resolution.dat' index 0 using 2:xtic(1) title "Overhead (%)" fs pattern 4 ls 1, \\
     '' index 0 using 3 axis x1y2 title "Latency (ms)" fs pattern 2 ls 2

unset y2tics
unset y2label
set title "(b) Multi-Resolution Gate Processing Latency" font "Times-Roman, 18"
set xlabel "Radiograph Spatial Resolution" font "Times-Roman, 16"
set ylabel "Gate Processing Latency (ms)" font "Times-Roman, 16"
set yrange [0:2150]
set key out center top horiz font "Times-Roman, 14"
plot 'fig2_protocol_and_resolution.dat' index 1 using 2:xtic(1) title "Mean (ms)" fs pattern 9 ls 3, \\
     '' index 1 using 3 title "P95 (ms)" fs pattern 5 ls 1

unset multiplot
"""
    (FIG_DIR / "fig2_protocol_and_resolution.plt").write_text(plt_script, encoding="utf-8")

    # Vector Matplotlib render mirroring .dat/.plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75), dpi=300)
    names_f = [lbl_map[r["protocol"]] for r in rf]
    ov_f = [float(r["overhead_pct_vs_raw"]) for r in rf]
    tx_f = [float(r["mean_serialize_tx_ms"]) for r in rf]
    x = np.arange(len(names_f))
    w = 0.36
    b1 = ax1.bar(x - w / 2, ov_f, width=w, color="#B22222", edgecolor="#222222", hatch="///", label="Overhead (%)")
    ax1_r = ax1.twinx()
    b2 = ax1_r.bar(x + w / 2, tx_f, width=w, color="#1F4E79", edgecolor="#222222", hatch="\\\\\\", label="Serialize+TX (ms)")
    ax1.set_xticks(x); ax1.set_xticklabels(names_f, fontsize=8)
    ax1.set_ylabel("Overhead vs. WM-PNG (%)", fontsize=8.5)
    ax1_r.set_ylabel("Serialize+TX (ms)", fontsize=8.5)
    ax1.set_ylim(0, 39); ax1_r.set_ylim(0, 49)
    ax1.grid(axis="y", alpha=0.5)
    ax1.set_title("(a) Framing Overhead & TX Cost", fontsize=9, fontweight="bold", pad=18)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False, fontsize=7.2)

    names_a = [r["split_or_resolution"] for r in res_rows]
    m_a = [float(r["mean_gate_latency_ms"]) for r in res_rows]
    p95_a = [float(r["p95_gate_latency_ms"]) for r in res_rows]
    xa = np.arange(len(names_a))
    ax2.bar(xa - w / 2, m_a, width=w, color="#196F3D", edgecolor="#222222", label="Mean (ms)")
    ax2.bar(xa + w / 2, p95_a, width=w, color="#D35400", edgecolor="#222222", hatch="..", label="P95 (ms)")
    ax2.set_xticks(xa); ax2.set_xticklabels(names_a, fontsize=7.5, rotation=12)
    ax2.set_ylabel("Gate Processing Latency (ms)", fontsize=8.5)
    ax2.set_ylim(0, 2200)
    ax2.grid(axis="y", alpha=0.5)
    ax2.set_title("(b) Multi-Resolution Gate Latency", fontsize=9, fontweight="bold", pad=18)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False, fontsize=7.2)

    fig.tight_layout(w_pad=1.8)
    save_vec(fig, "fig2_protocol_and_resolution")


# ---------------------------------------------------------------------------
# Figure 3: Emulated Network Profiles (Track E) & Concurrency (Track J)
# ---------------------------------------------------------------------------
def build_fig3() -> None:
    re_rows = load_csv("cn_risk_adaptive_gate/results/step3b_network_and_system/trackE_network_emulation_profiles.csv")
    rj_rows = load_csv("cn_risk_adaptive_gate/results/step3b_network_and_system/trackJ_concurrency_scalability.csv")

    dat_lines = ["# Index 0: Emulated Network Profiles [Track E] (Profile, TX_ms, Gate_ms, E2E_mean, E2E_p95, Throughput)"]
    for r in re_rows:
        dat_lines.append(f"{r['profile']}\t{r['tx_mean_ms']}\t{r['gate_proc_mean_ms']}\t{r['e2e_mean_ms']}\t{r['e2e_p95_ms']}\t{r['throughput_scans_per_sec']}")
    dat_lines.extend(["", "", "# Index 1: Concurrency Scalability [Track J] (Senders, Throughput, E2E_mean, E2E_p95, PeakQueue)"])
    for r in rj_rows:
        dat_lines.append(f"{r['concurrent_senders']}\t{r['throughput_scans_per_sec']}\t{r['e2e_mean_ms']}\t{r['e2e_p95_ms']}\t{r['peak_queue_depth']}")
    (FIG_DIR / "fig3_network_and_concurrency.dat").write_text("\n".join(dat_lines) + "\n", encoding="utf-8")

    plt_script = """set terminal postscript eps enhanced color solid colortext font "Times-Roman, 18"
set output 'fig3_network_and_concurrency.eps'
set multiplot layout 1,2

set style line 1 lt 1 lw 2 pt 7 linecolor rgb "blue"
set style line 2 lt 2 lw 2 pt 5 linecolor rgb "red"
set style line 3 lt 3 lw 2 pt 9 linecolor rgb "#006400"
set grid xtics ytics lc rgb "black" lw 1.2 lt 0

set title "(a) Emulated Network QoS Breakdown" font "Times-Roman, 18"
set xlabel "Network Profile (LAN to Poor WAN)" font "Times-Roman, 16"
set ylabel "End-to-End Latency (ms)" font "Times-Roman, 16"
set style data histograms
set style histogram rowstacked
set style fill pattern border
set yrange [0:2450]
set key out center top horiz font "Times-Roman, 14"
plot 'fig3_network_and_concurrency.dat' index 0 using 3:xtic(1) title "Gate Proc (ms)" fs pattern 9 ls 3, \\
     '' index 0 using 2 title "Channel TX+RTT (ms)" fs pattern 4 ls 2

unset style histogram
set style data linespoints
set title "(b) Concurrent Sender Scalability (256x256)" font "Times-Roman, 18"
set xlabel "Concurrent Senders" font "Times-Roman, 16"
set ylabel "Throughput (scans/s)" font "Times-Roman, 16"
set y2label "Latency (ms)" font "Times-Roman, 16"
set y2tics
set ytics nomirror
set yrange [0:52]
set y2range [0:1500]
set key out center top horiz font "Times-Roman, 14"
plot 'fig3_network_and_concurrency.dat' index 1 using 1:2 with linespoints ls 3 title "Throughput", \\
     '' index 1 using 1:3 axis x1y2 with linespoints ls 1 title "Mean Lat", \\
     '' index 1 using 1:4 axis x1y2 with linespoints ls 2 title "P95 Lat"

unset multiplot
"""
    (FIG_DIR / "fig3_network_and_concurrency.plt").write_text(plt_script, encoding="utf-8")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75), dpi=300)
    profs = [r["profile"] for r in re_rows]
    tx_v = np.array([float(r["tx_mean_ms"]) for r in re_rows])
    gt_v = np.array([float(r["gate_proc_mean_ms"]) for r in re_rows])
    p95_e = np.array([float(r["e2e_p95_ms"]) for r in re_rows])
    xp = np.arange(len(profs))
    ax1.bar(xp, gt_v, width=0.45, color="#196F3D", edgecolor="#222222", label="Gate Proc (ms)")
    ax1.bar(xp, tx_v, width=0.45, bottom=gt_v, color="#B22222", edgecolor="#222222", hatch="///", label="Channel TX+RTT")
    ax1.plot(xp, p95_e, "ko--", linewidth=1.1, markersize=4, label="E2E P95")
    ax1.set_xticks(xp); ax1.set_xticklabels(profs, fontsize=8)
    ax1.set_ylabel("Latency (ms)", fontsize=8.5)
    ax1.set_ylim(0, 2550)
    ax1.grid(axis="y", alpha=0.5)
    ax1.set_title("(a) Emulated Network QoS Latency", fontsize=9, fontweight="bold", pad=18)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False, fontsize=6.7)

    senders = [int(r["concurrent_senders"]) for r in rj_rows]
    thr = [float(r["throughput_scans_per_sec"]) for r in rj_rows]
    em = [float(r["e2e_mean_ms"]) for r in rj_rows]
    ep95 = [float(r["e2e_p95_ms"]) for r in rj_rows]
    l1, = ax2.plot(senders, thr, color="#196F3D", marker="s", linewidth=1.6, markersize=4.5, label="Throughput (scans/s)")
    ax2_r = ax2.twinx()
    l2, = ax2_r.plot(senders, em, color="#1F4E79", marker="o", linewidth=1.4, linestyle="--", markersize=4.5, label="Mean Lat (ms)")
    l3, = ax2_r.plot(senders, ep95, color="#B22222", marker="^", linewidth=1.4, linestyle=":", markersize=4.5, label="P95 Lat (ms)")
    ax2.set_xlabel("Concurrent Senders", fontsize=8.5)
    ax2.set_ylabel("Throughput (scans/s)", fontsize=8.5)
    ax2_r.set_ylabel("Latency (ms)", fontsize=8.5)
    ax2.set_ylim(0, 52); ax2_r.set_ylim(0, 1500)
    ax2.grid(alpha=0.5)
    ax2.set_title("(b) Concurrency Scalability (1–50)", fontsize=9, fontweight="bold", pad=18)
    ax2.legend([l1, l2, l3], [l.get_label() for l in (l1, l2, l3)], loc="upper center",
               bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False, fontsize=6.5)

    fig.tight_layout(w_pad=1.8)
    save_vec(fig, "fig3_network_and_concurrency")


# ---------------------------------------------------------------------------
# Figure 4: Watermark Block Size (Track C) & Tamper Localization (Track H)
# ---------------------------------------------------------------------------
def build_fig4() -> None:
    rc = load_csv("cn_risk_adaptive_gate/results/step3a_security_watermark_ai/trackC_watermark_block_size_sweep.csv")
    rh = load_csv("cn_risk_adaptive_gate/results/step3a_security_watermark_ai/trackH_tamper_localization_metrics.csv")

    dat_lines = ["# Index 0: Block Size Sweep [Track C] (Block, Embed_ms, Verify_ms, IoU_16x16, PSNR)"]
    for r in rc:
        dat_lines.append(f"{r['block_size']}\t{r['embed_latency_ms']}\t{r['verify_latency_ms']}\t{r['localization_iou_16x16']}\t{r['mean_psnr_db']}")
    dat_lines.extend(["", "", "# Index 1: Unaligned Tamper Localization [Track H] (Patch, Mean_IoU, Mean_Dice, Precision, Boundary_Err)"])
    for r in rh:
        dat_lines.append(f"{r['patch_size']}\t{r['mean_iou']}\t{r['mean_dice']}\t{r['mean_precision']}\t{r['mean_boundary_error_px']}")
    (FIG_DIR / "fig4_watermark_and_localization.dat").write_text("\n".join(dat_lines) + "\n", encoding="utf-8")

    plt_script = """set terminal postscript eps enhanced color solid colortext font "Times-Roman, 18"
set output 'fig4_watermark_and_localization.eps'
set multiplot layout 1,2

set style line 1 lt 1 lw 2 pt 7 linecolor rgb "blue"
set style line 2 lt 2 lw 2 pt 5 linecolor rgb "red"
set style line 3 lt 1 lw 2 pt 9 linecolor rgb "#006400"
set grid xtics ytics lc rgb "black" lw 1.2 lt 0

set title "(a) Block-Size Speed vs. 16x16 IoU" font "Times-Roman, 18"
set xlabel "Watermark Block Grid" font "Times-Roman, 16"
set ylabel "Latency (ms)" font "Times-Roman, 16"
set y2label "16x16 Aligned IoU" font "Times-Roman, 16"
set y2tics
set ytics nomirror
set yrange [0:330]
set y2range [0:1.15]
set key out center top horiz font "Times-Roman, 14"
plot 'fig4_watermark_and_localization.dat' index 0 using 2:xtic(1) with linespoints ls 1 title "Embed (ms)", \\
     '' index 0 using 3 with linespoints ls 2 title "Verify (ms)", \\
     '' index 0 using 4 axis x1y2 with linespoints ls 3 title "16x16 IoU"

unset y2tics
unset y2label
set title "(b) Unaligned Tamper Localization" font "Times-Roman, 18"
set xlabel "Forged Patch Dimension (px)" font "Times-Roman, 16"
set ylabel "Spatial Localization Score" font "Times-Roman, 16"
set yrange [0.4:1.05]
set key out center top horiz font "Times-Roman, 14"
plot 'fig4_watermark_and_localization.dat' index 1 using 2:xtic(1) with linespoints ls 1 title "Mean IoU", \\
     '' index 1 using 3 with linespoints ls 3 title "Mean Dice"

unset multiplot
"""
    (FIG_DIR / "fig4_watermark_and_localization.plt").write_text(plt_script, encoding="utf-8")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), dpi=300)
    bs = [r["block_size"] for r in rc]
    emb = [float(r["embed_latency_ms"]) for r in rc]
    ver = [float(r["verify_latency_ms"]) for r in rc]
    iou_c = [float(r["localization_iou_16x16"]) for r in rc]
    xb = np.arange(len(bs))
    l1, = ax1.plot(xb, emb, color="#1F4E79", marker="o", linewidth=1.5, label="Embed (ms)")
    l2, = ax1.plot(xb, ver, color="#B22222", marker="s", linewidth=1.5, linestyle="--", label="Verify (ms)")
    ax1_r = ax1.twinx()
    l3, = ax1_r.plot(xb, iou_c, color="#196F3D", marker="^", linewidth=1.7, label="16×16 IoU")
    ax1.set_xticks(xb); ax1.set_xticklabels(bs, fontsize=8)
    ax1.set_ylabel("Latency (ms)", fontsize=8.5)
    ax1_r.set_ylabel("Aligned 16×16 IoU", fontsize=8.5)
    ax1.set_ylim(0, 340); ax1_r.set_ylim(0, 1.15)
    ax1.grid(alpha=0.5)
    ax1.set_title("(a) Block-Size Pareto Sweep", fontsize=9, fontweight="bold", pad=18)
    ax1.legend([l1, l2, l3], [l.get_label() for l in (l1, l2, l3)], loc="upper center",
               bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False, fontsize=6.8)

    ps = [r["patch_size"] for r in rh]
    iou_h = [float(r["mean_iou"]) for r in rh]
    dice_h = [float(r["mean_dice"]) for r in rh]
    xp = np.arange(len(ps))
    ax2.plot(xp, iou_h, color="#1F4E79", marker="o", linewidth=1.6, label="IoU / Precision")
    ax2.plot(xp, dice_h, color="#196F3D", marker="^", linewidth=1.6, linestyle="--", label="Dice / F1")
    ax2.set_xticks(xp); ax2.set_xticklabels(ps, fontsize=7.5, rotation=15)
    ax2.set_ylabel("Localization Score (Recall = 1.00)", fontsize=8.5)
    ax2.set_ylim(0.45, 1.04)
    ax2.grid(alpha=0.5)
    ax2.set_title("(b) Unaligned Multi-Scale Localization", fontsize=9, fontweight="bold", pad=18)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False, fontsize=7.2)

    fig.tight_layout(w_pad=1.8)
    save_vec(fig, "fig4_watermark_and_localization")


# ---------------------------------------------------------------------------
# Figure 5: Security Component Ablation (Track G) & Risk Fusion (Track D)
# ---------------------------------------------------------------------------
def build_fig5() -> None:
    rg = load_csv("cn_risk_adaptive_gate/results/step3b_network_and_system/trackG_component_ablation_study.csv")
    rd = load_csv("cn_risk_adaptive_gate/results/step3a_security_watermark_ai/trackD_adaptive_vs_fixed_test_comparison.csv")

    lbl_g = {
        "1_Full_Proposed_System": "Full",
        "2_Without_Ed25519_Signature": "-Ed25519",
        "3_Without_AES_GCM": "-AES-GCM",
        "4_Without_Replay_Store": "-NonceDB",
        "5_Without_Fragile_Watermark": "-Watermark",
        "6_Without_SHA256_Digest": "-SHA256",
        "7_Without_Risk_Engine": "-RiskEng",
        "8_Without_Adaptive_Policy": "-4Tier",
    }
    dat_lines = ["# Index 0: Component Ablation [Track G] (Config, AttackDet_pct, CtxEsc_pct, MeanLat_ms)"]
    for r in rg:
        dat_lines.append(f"{lbl_g[r['configuration']]}\t{r['attack_detection_rate_pct']}\t{r['context_escalation_pct']}\t{r['mean_gate_latency_ms']}")

    streams = ["C0_Benign_LAN", "C1_Benign_Degraded_WAN", "C2_Provisional_Drift", "C3_Suspicious_Burst", "A1_Tamper_Attack"]
    s_short = {"C0_Benign_LAN": "LAN", "C1_Benign_Degraded_WAN": "WAN-35ms", "C2_Provisional_Drift": "Prov+Drift", "C3_Suspicious_Burst": "Burst-Flood", "A1_Tamper_Attack": "Tamper"}
    by_ms = {(r["mode"], r["stream"]): float(r["mean_r_fused"]) for r in rd}
    dat_lines.extend(["", "", "# Index 1: Mean R_fused across 4 Fusion Modes [Track D] (Stream, baseline, additive, multiplicative, hybrid)"])
    for st in streams:
        dat_lines.append(
            f"{s_short[st]}\t{by_ms[('baseline', st)]}\t{by_ms[('additive', st)]}\t{by_ms[('multiplicative', st)]}\t{by_ms[('hybrid', st)]}"
        )
    (FIG_DIR / "fig5_ablation_and_risk.dat").write_text("\n".join(dat_lines) + "\n", encoding="utf-8")

    plt_script = """set terminal postscript eps enhanced color solid colortext font "Times-Roman, 18"
set output 'fig5_ablation_and_risk.eps'
set multiplot layout 1,2

set grid ytics lc rgb "black" lw 1.2 lt 0
set style data histograms
set style histogram clustered gap 1
set style fill pattern border

set title "(a) Gate Component Ablation" font "Times-Roman, 18"
set xlabel "Ablated Configuration" font "Times-Roman, 16"
set ylabel "Rate (%)" font "Times-Roman, 16"
set xtics rotate by -25
set yrange [0:115]
set key out center top horiz font "Times-Roman, 13"
plot 'fig5_ablation_and_risk.dat' index 0 using 2:xtic(1) title "Attack Det (%)" fs pattern 4 lc rgb "blue", \\
     '' index 0 using 3 title "Context Esc (%)" fs pattern 2 lc rgb "#D97724"

set title "(b) Fusion Mode Risk Separation" font "Times-Roman, 18"
set xlabel "Operational Stream (n=624 test)" font "Times-Roman, 16"
set ylabel "Mean Fused Risk Score R_fused" font "Times-Roman, 16"
set yrange [0:1.12]
plot 'fig5_ablation_and_risk.dat' index 1 using 2:xtic(1) title "Baseline" fs pattern 1 lc rgb "gray", \\
     '' index 1 using 3 title "Additive" fs pattern 2 lc rgb "blue", \\
     '' index 1 using 4 title "Multiplicative" fs pattern 4 lc rgb "red", \\
     '' index 1 using 5 title "Hybrid" fs pattern 9 lc rgb "#006400"

unset multiplot
"""
    (FIG_DIR / "fig5_ablation_and_risk.plt").write_text(plt_script, encoding="utf-8")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=300)
    xg = np.arange(len(rg))
    w = 0.36
    ax1.bar(xg - w / 2, [float(r["attack_detection_rate_pct"]) for r in rg], width=w, color="#1F4E79", edgecolor="#222222", label="Attack Det (%)")
    ax1.bar(xg + w / 2, [float(r["context_escalation_pct"]) for r in rg], width=w, color="#D97724", edgecolor="#222222", hatch="///", label="Context Esc (%)")
    ax1.set_xticks(xg); ax1.set_xticklabels([lbl_g[r["configuration"]] for r in rg], fontsize=6.8, rotation=28, ha="right")
    ax1.set_ylabel("Detection / Escalation (%)", fontsize=8.5)
    ax1.set_ylim(0, 115)
    ax1.grid(axis="y", alpha=0.5)
    ax1.set_title("(a) Security Component Ablation", fontsize=9, fontweight="bold", pad=18)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False, fontsize=7.0)

    xs = np.arange(len(streams))
    w4 = 0.19
    for idx_m, (m_name, col, ht) in enumerate([
        ("baseline", "#7F8C8D", ""),
        ("additive", "#1F4E79", "//"),
        ("multiplicative", "#B22222", "\\\\"),
        ("hybrid", "#196F3D", ""),
    ]):
        vals = [by_ms[(m_name, st)] for st in streams]
        ax2.bar(xs + (idx_m - 1.5) * w4, vals, width=w4, color=col, edgecolor="#222222", hatch=ht, label=m_name.capitalize())
    ax2.axhline(0.25, color="#117A65", linestyle=":", linewidth=0.9)
    ax2.axhline(0.55, color="#B9770E", linestyle="--", linewidth=0.9)
    ax2.axhline(0.85, color="#922B21", linestyle="-.", linewidth=0.9)
    ax2.set_xticks(xs); ax2.set_xticklabels([s_short[st] for st in streams], fontsize=7.2, rotation=16)
    ax2.set_ylabel(r"Mean Fused Risk ($R_{\mathrm{fused}}$)", fontsize=8.5)
    ax2.set_ylim(0, 1.12)
    ax2.grid(axis="y", alpha=0.5)
    ax2.set_title("(b) Two-Stage Risk Fusion Comparison", fontsize=9, fontweight="bold", pad=18)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4, frameon=False, fontsize=6.3, handletextpad=0.3, columnspacing=0.6)

    fig.tight_layout(w_pad=1.6)
    save_vec(fig, "fig5_ablation_and_risk")


# ---------------------------------------------------------------------------
# Figure 6: Controlled ResNet-50 DIP Ablation & Whiteout Fallback Policy
# ---------------------------------------------------------------------------
def build_fig6() -> None:
    re_abl = load_csv("colab_bundle/results/track1_track2_ablation/track2_e1_to_e6_ablation.csv")
    rfb = load_csv("colab_bundle/results/track1_track2_ablation/track2_fallback_comparison.csv")

    lbl_e = {
        "E1": "Raw-M0",
        "E2": "Fixed-M1",
        "E3": "Mrg-NoFB",
        "E4": "Mrg-FB0.25",
        "E5": "PL-FB0.25",
        "E6": "Adp-Gate",
        "E6_CONVEX": "ConvexHull",
    }
    dat_lines = ["# Index 0: Controlled ResNet-50 Morphological Ablation (Config, Test_MCC, Test_Spec, NORMAL2_FPR_pct)"]
    for r in re_abl:
        dat_lines.append(f"{lbl_e[r['Experiment']]}\t{r['MCC']}\t{r['Specificity']}\t{float(r['NORMAL2_FP_Rate'])*100.0:.2f}")
    dat_lines.extend(["", "", "# Index 1: Fallback Comparison on E6/E2 (Fallback, Test_MCC, Test_Sens, Test_Spec, NORMAL2_FPR_pct)"])
    for r in rfb:
        dat_lines.append(f"{r['Fallback_Mode']}\t{r['MCC']}\t{r['Sensitivity']}\t{r['Specificity']}\t{float(r['NORMAL2_FP_Rate'])*100.0:.2f}")
    (FIG_DIR / "fig6_dip_ablation_and_fallback.dat").write_text("\n".join(dat_lines) + "\n", encoding="utf-8")

    plt_script = """set terminal postscript eps enhanced color solid colortext font "Times-Roman, 18"
set output 'fig6_dip_ablation_and_fallback.eps'
set multiplot layout 1,2

set grid ytics lc rgb "black" lw 1.2 lt 0
set style data histograms
set style histogram clustered gap 1
set style fill pattern border

set title "(a) Morphological Conditioning Ablation" font "Times-Roman, 18"
set xlabel "DIP Pipeline Stage Configuration" font "Times-Roman, 16"
set ylabel "Score (MCC / Spec)" font "Times-Roman, 16"
set y2label "NORMAL2- FPR (%)" font "Times-Roman, 16"
set y2tics
set ytics nomirror
set yrange [0.50:1.00]
set y2range [0:58]
set xtics rotate by -22
set key out center top horiz font "Times-Roman, 13"
plot 'fig6_dip_ablation_and_fallback.dat' index 0 using 2:xtic(1) title "Test MCC" fs pattern 9 lc rgb "#006400", \\
     '' index 0 using 4 axis x1y2 title "NORMAL2- FPR (%)" fs pattern 4 lc rgb "red"

set title "(b) Whiteout Fallback Policy Trade-off" font "Times-Roman, 18"
set xlabel "Fallback Outside Attenuation" font "Times-Roman, 16"
set xtics rotate by 0
set key out center top horiz font "Times-Roman, 13"
plot 'fig6_dip_ablation_and_fallback.dat' index 1 using 2:xtic(1) title "Test MCC" fs pattern 9 lc rgb "blue", \\
     '' index 1 using 4 title "Specificity" fs pattern 2 lc rgb "#006400", \\
     '' index 1 using 5 axis x1y2 title "NORMAL2- FPR (%)" fs pattern 4 lc rgb "red"

unset multiplot
"""
    (FIG_DIR / "fig6_dip_ablation_and_fallback.plt").write_text(plt_script, encoding="utf-8")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), dpi=300)
    xe = np.arange(len(re_abl))
    w = 0.36
    b1 = ax1.bar(xe - w / 2, [float(r["MCC"]) for r in re_abl], width=w, color="#196F3D", edgecolor="#222222", label="Test MCC")
    ax1_r = ax1.twinx()
    b2 = ax1_r.bar(xe + w / 2, [float(r["NORMAL2_FP_Rate"]) * 100.0 for r in re_abl], width=w, color="#B22222", edgecolor="#222222", hatch="///", label="NORMAL2- FPR (%)")
    ax1.set_xticks(xe); ax1.set_xticklabels([lbl_e[r["Experiment"]] for r in re_abl], fontsize=7.0, rotation=24, ha="right")
    ax1.set_ylabel("Test MCC", fontsize=8.5)
    ax1_r.set_ylabel("NORMAL2- FPR (%)", fontsize=8.5)
    ax1.set_ylim(0.55, 0.95); ax1_r.set_ylim(0, 60)
    ax1.grid(axis="y", alpha=0.5)
    ax1.set_title("(a) ResNet-50 DIP Conditioning Ablation", fontsize=9, fontweight="bold", pad=18)
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False, fontsize=6.8)

    xf = np.arange(len(rfb))
    w3 = 0.25
    b_mcc = ax2.bar(xf - w3, [float(r["MCC"]) for r in rfb], width=w3, color="#1F4E79", edgecolor="#222222", label="Test MCC")
    b_spec = ax2.bar(xf, [float(r["Specificity"]) for r in rfb], width=w3, color="#196F3D", edgecolor="#222222", hatch="\\\\", label="Specificity")
    ax2_r = ax2.twinx()
    b_fpr = ax2_r.bar(xf + w3, [float(r["NORMAL2_FP_Rate"]) * 100.0 for r in rfb], width=w3, color="#B22222", edgecolor="#222222", hatch="///", label="NORMAL2- FPR")
    ax2.set_xticks(xf); ax2.set_xticklabels([r["Fallback_Mode"] for r in rfb], fontsize=8)
    ax2.set_ylabel("MCC / Specificity", fontsize=8.5)
    ax2_r.set_ylabel("NORMAL2- FPR (%)", fontsize=8.5)
    ax2.set_ylim(0.55, 0.95); ax2_r.set_ylim(0, 42)
    ax2.grid(axis="y", alpha=0.5)
    ax2.set_title("(b) Whiteout Fallback Policy Trade-off", fontsize=9, fontweight="bold", pad=18)
    h1, l1 = ax2.get_legend_handles_labels(); h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False, fontsize=6.4, columnspacing=0.6)

    fig.tight_layout(w_pad=1.6)
    save_vec(fig, "fig6_dip_ablation_and_fallback")


# ---------------------------------------------------------------------------
# Figure 7: Multi-Backbone Generalization & MGDA Alpha Trajectory
# ---------------------------------------------------------------------------
def build_fig7() -> None:
    rt3 = load_csv("colab_bundle/results/track3_multibackbone/track3_multibackbone_comparison.csv")
    rmg = load_csv("colab_bundle/results/track3_multibackbone/track3_normalized_mgda_final_comparison.csv")
    at1 = load_csv("results/track1_track2_ablation/track1_mgda_alpha_trajectory.csv")
    arn = load_csv("colab_bundle/results/track3_multibackbone/normalized_mgda_alpha/resnet50_alpha_trajectory.csv")
    adn = load_csv("colab_bundle/results/track3_multibackbone/normalized_mgda_alpha/densenet121_alpha_trajectory.csv")

    t3_map = {(r["Architecture"], r["Input_Representation"]): float(r["MCC"]) for r in rt3}
    mg_map = {r["Architecture"]: float(r["Test_MCC"]) for r in rmg}
    archs = [("ResNet-50", "resnet50", "ResNet50"), ("DenseNet-121", "densenet121", "DenseNet121"), ("EfficientNet-B0", "efficientnet_b0", "EfficientNet-B0")]

    dat_lines = ["# Index 0: Multi-Backbone Test MCC (Arch, Letterbox, Fixed_M1, Adaptive_M1_v2, EMA_MGDA)"]
    for lbl, k1, k2 in archs:
        dat_lines.append(f"{lbl}\t{t3_map[(k1,'Letterbox_Only')]:.4f}\t{t3_map[(k1,'Fixed_M1')]:.4f}\t{t3_map[(k1,'Adaptive_M1_v2')]:.4f}\t{mg_map[k2]:.4f}")

    dat_lines.extend(["", "", "# Index 1: MGDA WCE Weight Trajectory alpha_t (Epoch, T1_MGDA_Raw, EMA_MGDA_RN50, EMA_MGDA_DN121)"])
    for r1, r2, r3 in zip(at1, arn, adn):
        dat_lines.append(f"{r1['epoch']}\t{float(r1['alpha_mean']):.4f}\t{float(r2['Alpha_Mean']):.4f}\t{float(r3['Alpha_Mean']):.4f}")
    (FIG_DIR / "fig7_multibackbone_and_mgda.dat").write_text("\n".join(dat_lines) + "\n", encoding="utf-8")

    plt_script = """set terminal postscript eps enhanced color solid colortext font "Times-Roman, 18"
set output 'fig7_multibackbone_and_mgda.eps'
set multiplot layout 1,2

set grid xtics ytics lc rgb "black" lw 1.2 lt 0
set style data histograms
set style histogram clustered gap 1
set style fill pattern border

set title "(a) Multi-Backbone Test MCC & MGDA" font "Times-Roman, 18"
set xlabel "Backbone Architecture" font "Times-Roman, 16"
set ylabel "Held-Out Test MCC (n=624)" font "Times-Roman, 16"
set yrange [0.55:0.95]
set key out center top horiz font "Times-Roman, 13"
plot 'fig7_multibackbone_and_mgda.dat' index 0 using 2:xtic(1) title "Letterbox" fs pattern 1 lc rgb "gray", \\
     '' index 0 using 3 title "Fixed M1" fs pattern 2 lc rgb "blue", \\
     '' index 0 using 4 title "Adaptive-M1 v2" fs pattern 9 lc rgb "#006400", \\
     '' index 0 using 5 title "EMA-MGDA" fs pattern 4 lc rgb "red"

unset style histogram
set style data linespoints
set style line 1 lt 1 lw 2 pt 7 linecolor rgb "red"
set style line 2 lt 2 lw 2 pt 5 linecolor rgb "blue"
set style line 3 lt 1 lw 2 pt 9 linecolor rgb "#006400"
set title "(b) MGDA Weight Alpha Trajectory" font "Times-Roman, 18"
set xlabel "Training Epoch" font "Times-Roman, 16"
set ylabel "Mean WCE Gradient Weight" font "Times-Roman, 16"
set yrange [0:1.0]
plot 'fig7_multibackbone_and_mgda.dat' index 1 using 1:2 with linespoints ls 1 title "Raw MGDA", \\
     '' index 1 using 1:3 with linespoints ls 2 title "EMA ResNet50", \\
     '' index 1 using 1:4 with linespoints ls 3 title "EMA DenseNet121"

unset multiplot
"""
    (FIG_DIR / "fig7_multibackbone_and_mgda.plt").write_text(plt_script, encoding="utf-8")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75), dpi=300)
    xa = np.arange(len(archs))
    w4 = 0.19
    series = [
        ("Letterbox", [t3_map[(k1, "Letterbox_Only")] for _, k1, _ in archs], "#7F8C8D", ""),
        ("Fixed M1", [t3_map[(k1, "Fixed_M1")] for _, k1, _ in archs], "#1F4E79", "//"),
        ("Adaptive v2", [t3_map[(k1, "Adaptive_M1_v2")] for _, k1, _ in archs], "#196F3D", ""),
        ("EMA-MGDA", [mg_map[k2] for _, _, k2 in archs], "#B22222", "\\\\"),
    ]
    for i, (name, vals, col, ht) in enumerate(series):
        ax1.bar(xa + (i - 1.5) * w4, vals, width=w4, color=col, edgecolor="#222222", hatch=ht, label=name)
    ax1.set_xticks(xa); ax1.set_xticklabels([a[0] for a in archs], fontsize=7.8)
    ax1.set_ylabel("Held-Out Test MCC", fontsize=8.5)
    ax1.set_ylim(0.55, 0.94)
    ax1.grid(axis="y", alpha=0.5)
    ax1.set_title("(a) Multi-Backbone & MGDA Comparison", fontsize=9, fontweight="bold", pad=18)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4, frameon=False, fontsize=6.1, columnspacing=0.5, handletextpad=0.3)

    eps = [int(r["epoch"]) for r in at1]
    ax2.plot(eps, [float(r["alpha_mean"]) for r in at1], color="#B22222", marker="o", linewidth=1.6, label="Raw MGDA (RN50)")
    ax2.plot(eps, [float(r["Alpha_Mean"]) for r in arn], color="#1F4E79", marker="s", linewidth=1.5, linestyle="--", label="EMA MGDA (RN50)")
    ax2.plot(eps, [float(r["Alpha_Mean"]) for r in adn], color="#196F3D", marker="^", linewidth=1.5, linestyle="-.", label="EMA MGDA (DN121)")
    ax2.set_xlabel("Training Epoch", fontsize=8.5)
    ax2.set_ylabel(r"Mean WCE Weight ($\bar{\alpha}_t$)", fontsize=8.5)
    ax2.set_ylim(-0.02, 1.0)
    ax2.grid(alpha=0.5)
    ax2.set_title("(b) MGDA Objective Weight Trajectory", fontsize=9, fontweight="bold", pad=18)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False, fontsize=6.1, columnspacing=0.5, handletextpad=0.3)

    fig.tight_layout(w_pad=1.6)
    save_vec(fig, "fig7_multibackbone_and_mgda")


# ---------------------------------------------------------------------------
# Figure 8: End-to-End Downstream Clinical AI Impact (Track I)
# ---------------------------------------------------------------------------
def build_fig8() -> None:
    ri = load_csv("cn_risk_adaptive_gate/results/step3a_security_watermark_ai/trackI_downstream_ai_impact.csv")
    served = [r for r in ri if r["accuracy"]]
    lbl_s = {
        "1_Original_Clean": "Original-Clean",
        "2_Watermarked_Clean": "WM-Clean",
        "3_Unblocked_Tampered_48x48": "Unblocked-Tampered",
    }

    dat_lines = ["# Index 0: DenseNet-121 Downstream Impact [Track I] (Stream, Accuracy, Sensitivity, Specificity, MCC)"]
    for r in served:
        dat_lines.append(f"{lbl_s[r['stream']]}\t{r['accuracy']}\t{r['sensitivity']}\t{r['specificity']}\t{r['mcc']}")
    (FIG_DIR / "fig8_clinical_protection_impact.dat").write_text("\n".join(dat_lines) + "\n", encoding="utf-8")

    thr_val = float(ri[0]["threshold"]) if ri and ri[0].get("threshold") else 0.50
    plt_script = f"""set terminal postscript eps enhanced color solid colortext font "Times-Roman, 20"
set output 'fig8_clinical_protection_impact.eps'
set size 0.85,0.85
set grid ytics lc rgb "black" lw 1.2 lt 0
set style data histograms
set style histogram clustered gap 1
set style fill pattern border

set title "End-to-End DenseNet-121 Impact (624/624 Tampered Blocked by Gate)" font "Times-Roman, 18"
set xlabel "Input Evaluation Stream (n=624 Held-Out Scans)" font "Times-Roman, 16"
set ylabel "Diagnostic Score (theta* = {thr_val:.2f})" font "Times-Roman, 16"
set yrange [0.60:1.05]
set key out center top horiz font "Times-Roman, 14"
plot 'fig8_clinical_protection_impact.dat' index 0 using 2:xtic(1) title "Accuracy" fs pattern 1 lc rgb "blue", \\
     '' index 0 using 3 title "Sensitivity" fs pattern 9 lc rgb "#006400", \\
     '' index 0 using 4 title "Specificity" fs pattern 2 lc rgb "#7570B3", \\
     '' index 0 using 5 title "MCC" fs pattern 4 lc rgb "#D97724"
"""
    (FIG_DIR / "fig8_clinical_protection_impact.plt").write_text(plt_script, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(5.6, 2.55), dpi=300)
    xs = np.arange(len(served))
    w4 = 0.19
    cols = [("Accuracy", "accuracy", "#1F4E79", ""), ("Sensitivity", "sensitivity", "#196F3D", "\\\\"),
            ("Specificity", "specificity", "#6C3483", ".."), ("MCC", "mcc", "#D35400", "///")]
    for i, (name, key, col, ht) in enumerate(cols):
        ax.bar(xs + (i - 1.5) * w4, [float(r[key]) for r in served], width=w4, color=col, edgecolor="#222222", hatch=ht, label=name)
    ax.set_xticks(xs); ax.set_xticklabels(["1. Original Clean\n(0 Blocked)", "2. Watermarked Clean\n(0 Blocked, -0.0032 MCC)", "3. Unblocked Tampered\n(48×48 Bypassing Gate)"], fontsize=7.8)
    ax.set_ylabel("Diagnostic Score", fontsize=8.5)
    ax.set_ylim(0.60, 1.04)
    ax.grid(axis="y", alpha=0.5)
    ax.set_title("DenseNet-121 Impact (Stream 4: Gate Blocked 624/624 Tampered Scans)", fontsize=8.8, fontweight="bold", pad=18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4, frameon=False, fontsize=7.2)
    fig.tight_layout()
    save_vec(fig, "fig8_clinical_protection_impact")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    build_fig1_architecture()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
    build_fig7()
    build_fig8()

    sh = "#!/usr/bin/env bash\nset -e\nfor f in fig*.plt; do\n  gnuplot \"$f\"\n  eps=\"${f%.plt}.eps\"\n  epstopdf \"$eps\"\ndone\n"
    bat = "@echo off\nfor %%f in (fig*.plt) do (\n  gnuplot \"%%f\"\n  epstopdf \"%%~nf.eps\"\n)\n"
    (FIG_DIR / "build_all_figures.sh").write_text(sh, encoding="utf-8")
    (FIG_DIR / "build_all_figures.bat").write_text(bat, encoding="utf-8")
    print("Generated all 8 EPS/PDF figures and 7 GNUplot .dat/.plt suites cleanly.")


if __name__ == "__main__":
    main()
