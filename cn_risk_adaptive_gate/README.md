# End-to-End Integrity and Shortcut-Resilient Pediatric Chest Radiography

**Author:** Pentakota Charishma Amrutha Varshini (`CS24B1045`)  
**Affiliation:** Department of Computer Science and Engineering, Indian Institute of Information Technology (IIIT) Raichur, India  
**Contact:** `cs24b1045@iiitr.ac.in`

---

## Overview

This repository contains the complete implementation, verified benchmark logs, vector plotting suite, and IEEE conference manuscript for an integrated **Computer Networks (CN) – Digital Image Processing (DIP) – Optimization & Deep Learning** screening pipeline for pediatric chest radiography:

1. **Collage-Resistant Two-Stage Admission Protocol (`SXTV2` + `SecurityGate`):** Binary length-prefixed framing (`!4sIII`, `magic = b"SXT2"`) pairing `Ed25519` signatures, `AES-256-GCM` authenticated encryption, a persistent SQLite Write-Ahead Logging (`WAL`) anti-replay ledger (`±300 s` freshness), full-grid `8×8` `LSB-HMAC` fragile watermarking bound to canonical `image_id` against Holliman–Memon block-collage splicing, and a non-bypassable Hybrid Max-Mean Risk Engine routing validated traffic across four policy folders (`dip_inbox/`, `enhanced_forensics/`, `manual_review/`, `quarantine/`).
2. **Scale-Relative Parenchymal Conditioning (`Adaptive-M1 v2`):** Deterministic morphological refinement atop pretrained `CXAS` U-Net lung posteriors using six anatomical quality descriptors, scale-relative Exact Euclidean Distance Transform (`EDT`) repairs, a Stage 3 topological rollback gate, and low-confidence whiteout fallback routing ($\alpha_{\text{out}} = 0.25$).
3. **Optimization & Calibration Boundary Audit:** Evaluation of inverse-frequency Weighted Cross-Entropy (`WCE`), Focal Loss, Frank–Wolfe `MGDA` (raw and `EMA-MGDA`), 18-dimensional Optuna `TPE` hyperparameter search, and a pure file-property metadata leakage audit under a strict $\text{Sensitivity}_{\text{val}} \ge 0.99$ threshold calibration rule.

---

## Repository Structure

```text
cn_risk_adaptive_gate/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   └── cn_gate/
│       ├── __init__.py
│       ├── sxtv2_protocol.py          # Binary SXTV2 framing & StreamFrameDecoder
│       ├── nonce_store.py             # SQLite WAL replay ledger & device registry
│       ├── watermark_core.py          # 8x8 image_id-bound LSB-HMAC + Ed25519 + AES-GCM
│       ├── risk_engine.py             # Stage 1 context & Stage 2 Hybrid Max-Mean fusion
│       ├── admission_controller.py    # Mandatory SecurityGate & 4-tier routing
│       ├── attack_suite.py            # 24 attack/transform vectors (incl. collage_block_splice)
│       ├── benchmarks_3a.py           # Tracks A, B, C, D, H, I runners
│       └── benchmarks_3b.py           # Tracks E, F, G, J network/ablation/concurrency runners
├── scripts/
│   ├── run_step3a_benchmarks.py       # CLI entrypoint for Tracks A, B, C, D, H, I
│   ├── run_step3b_benchmarks.py       # CLI entrypoint for Tracks E, F, G, J
│   ├── run_track_i_only.py            # Inference-only Track I runner
│   └── dip_and_training/
│       ├── adaptive_m1_v2.py          # 5-stage scale-relative DIP pipeline
│       └── run_colab_track2_and_track3.py  # GPU ablation & multi-backbone training
├── tests/
│   ├── test_step1_protocol_and_store.py
│   └── test_step2_risk_and_admission.py
├── notebooks/
│   ├── 01_step1_protocol_and_replay_demo.ipynb
│   ├── 02_step2_two_stage_risk_demo.ipynb
│   ├── 03a_security_watermark_ai_benchmarks.ipynb
│   └── 03b_network_ablation_scalability_benchmarks.ipynb
├── results/
│   ├── step1_protocol_and_replay/
│   ├── step2_two_stage_risk/
│   ├── step3a_security_watermark_ai/
│   ├── step3b_network_and_system/
│   ├── track1_track2_ablation/        # Per-scan mask audit, fallback & E1–E6 CSVs
│   └── track3_multibackbone/          # Multi-backbone WCE & EMA-MGDA CSVs
├── paper/
│   ├── main.tex                       # 10-page IEEEtran conference manuscript
│   ├── references.bib                 # Verified BibTeX bibliography with DOIs
│   ├── supplementary.tex              # Extended attack & reproducibility appendix
│   ├── audit_metadata_leakage.py      # Non-pixel metadata leakage audit script
│   └── figures/
│       ├── generate_figure_suite.py   # Vector EPS/PDF & GNUplot generator
│       └── fig*.*                     # .dat, .plt, .eps, .pdf figures
├── docs/
└── presentation/
    └── Pneumonia_Screening_DIP_COMA_CN_Presentation.pptx
```

---

## Key Verified Results Summary

- **Sanitized Kermany Cohort:** `5,267` unique scans (`3,977` train / `666` validation / `624` held-out test) with zero candidate-group overlap across splits.
- **Binary Wire Framing (`SXTV2` vs. `SXTV1`):** `−24.996%` payload size reduction (`+0.1389%` framing overhead over watermarked PNG).
- **SecurityGate Detection (`512×512`, 26 configurations / 24 vectors):** `100.0%` attack detection (`0.0%` FAR, `0.0%` clean FRR), including `100.0%` detection of `image_id`-mismatched Holliman–Memon `collage_block_splice` in `85.78–87.53 ms` and cryptographic/replay early rejection in `1.64–3.65 ms`.
- **`Adaptive-M1 v2` Cohort Mask Audit (`N = 5,267`):** `67.76%` (`3,569`) preserved both lungs unmodified, `0.59%` (`31`) triggered Stage 3 topological rollback, and `0.32%` (`17`: `15` train, `1` val, `1` test) routed to Rule A whiteout fallback.
- **End-to-End `DenseNet-121` Downstream Impact (`FB_0.25` post-hoc, $\theta^* = 0.08$, FP32 Track I, `n = 624`):**

| Pipeline Evaluation Stream | Blocked | Accuracy | Sensitivity | Specificity | ROC-AUC | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_Original_Clean` | `0/624` | `0.8846` | `1.0000` | `0.6923` | `0.9816` | `0.7645` |
| `2_Watermarked_Clean` (`8×8`) | `0/624` | `0.8830` | `1.0000` | `0.6880` | `0.9813` | `0.7613` |
| `3_Unblocked_Tampered_48x48` | `0/624` | `0.8846` | `0.9974` | `0.6966` | `0.9802` | `0.7633` |
| **`4_Gate_Blocked_Tampered`** | **`624/624`** | *0 Served — Policy Enforcement Halt* | — | — | — | — |

- **Multi-Backbone WCE Test MCC (`seed = 42`, $\alpha_{\text{out}} = 0.25$):** `EfficientNet-B0` `0.8528` ($\theta^* = 0.50$), `ResNet-50` `0.8517` ($\theta^* = 0.50$), `DenseNet-121` `0.7645` ($\theta^* = 0.08$; ranked #1 on validation with `Val MCC = 0.9389`, `Val AUC = 0.9944`).
- **Metadata Leakage Audit (`[width, height, aspect_ratio, file_bytes]`):** `0.9945` validation balanced accuracy $\rightarrow$ `0.5556` held-out test balanced accuracy (`LogisticRegression`).

---

## Reproducibility Guide (Step-by-Step)

### Environment Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### A. Reproducing the CN / Security / Watermarking Pipeline

1. **Core CN Unit & Integration Suite (CPU-only, no external dataset or GPU required):**
   Runs all 18 automated tests covering `SXTV2` packing, byte-by-byte trickle partial reads, coalesced multi-frames, malformed header rejection, SQLite `WAL` replay persistence across simulated server restarts, Hybrid Max-Mean 4-tier routing, and Holliman–Memon collage splice rejection:
   ```bash
   python -m unittest discover -s tests -p "test_*.py" -v
   ```
2. **Syntax Verification Across All Modules:**
   ```bash
   python -m compileall -q src scripts tests paper/audit_metadata_leakage.py paper/figures/generate_figure_suite.py
   ```
3. **Regenerate All Paper Figures from Committed CSVs (CPU-only, no GPU or raw images required):**
   ```bash
   python paper/figures/generate_figure_suite.py
   ```
4. **Full Security, Network Emulation, Ablation & Concurrency Benchmarks (CPU-only; requires local Kermany test images resolved via `corrected_split_manifest.csv`):**
   ```bash
   python scripts/run_step3a_benchmarks.py
   python scripts/run_step3b_benchmarks.py
   ```

### B. Reproducing the DIP Mask Audit & Downstream Check

1. Place the Kermany pediatric chest X-ray dataset under `data/chest_xray/` (and precomputed `cache512/` `.npz` masks if running training/Track I).
2. Run the 5-stage morphological pipeline (`scripts/dip_and_training/adaptive_m1_v2.py`) or GPU training (`python scripts/dip_and_training/run_colab_track2_and_track3.py`).
3. Run inference-only Track I perturbation evaluation on the `DenseNet-121` (`FB_0.25`, $\theta^* = 0.08$) checkpoint:
   ```bash
   python scripts/run_track_i_only.py
   ```

### C. Compiling the Paper

Inside `paper/` (or by uploading `paper/main.tex`, `paper/references.bib`, and `paper/figures/` to Overleaf):

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

*(Note: `pdflatex` is not installed on the local Windows build host; export the compiled PDF from Overleaf as `paper/End_to_End_Integrity_and_Shortcut_Resilient_Pediatric_CXR.pdf`.)*

---

## Dataset, Weights & Security Notice

Raw radiograph images (`data/`, `*.png`, `*.jpg`, `*.dcm`), model checkpoints (`*.pt`, `*.pth`, `*.onnx`), SQLite runtime ledgers (`*.db*`), and cryptographic private keys (`*.pem`, `*.key`, `.env`) are **intentionally excluded** via `.gitignore` to comply with dataset licensing, HIPAA/privacy hygiene, and GitHub file-size limits.

---

## Planned Next Steps

1. **Multi-Seed Stability Evaluation:** Run training and calibration across seeds `42, 123, 456` to quantify confidence intervals on operating threshold $\theta^*$ and subgroup false-positive rates.
2. **External Pediatric Validation:** Evaluate generalization and shortcut resilience on an independent external cohort (`VinDr-PCXR` / `PediCXR`).
