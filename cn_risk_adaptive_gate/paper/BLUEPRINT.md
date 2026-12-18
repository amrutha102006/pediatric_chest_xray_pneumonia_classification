# Stage 2 Blueprint: IEEE Two-Column Conference Manuscript (`IEEEtran`, 8–10 Pages)

**Working Title:**  
*End-to-End Integrity and Shortcut-Resilient Pediatric Chest Radiography: Combining Binary Wire Framing, Two-Stage Risk-Adaptive Admission Control, Scale-Relative Lung Conditioning, and Empirical Loss Calibration*

**Target Document Class:** `\documentclass[conference]{IEEEtran}` (`8–10` pages)  
**Structural Benchmark:** Section hierarchy, formal algorithm/equation presentation, compact comparative survey tables, and inline multi-panel figure placement modeled structurally after Alam *et al.* (*IEEE IoT J.*, 2023), with zero content overlap.

---

## 1. Unified Reader-Facing Nomenclature Mapping

All internal engineering tags (`Track A–J`, `Track 1–3`, `E1–E6`, `C0–C3`, `S1–S5`, `Experiment B/C`) are eliminated from section headers, tables, and prose in favor of self-explanatory academic identifiers:

| Internal Tag | Reader-Facing Manuscript Label | Exact Scope & Definition |
| :--- | :--- | :--- |
| `Track 1` (`T1_WCE`, `T1_FOCAL`, `T1_MGDA`) | **Objective Function Comparison (Fixed-Mask)** | Controlled ResNet-50 (`bs=8`, 10 ep) comparing inverse-frequency WCE (`w0=1.8671`, `w1=0.6829`), Weighted Focal Loss (`gamma=2.0`), and unnormalized Frank–Wolfe MGDA. |
| `Track 2` (`E1..E6`, `E6_CONVEX`) | **Morphological Conditioning Ablation** | Controlled ResNet-50 (`bs=32`, 10 ep, `T1_WCE`) evaluating `Raw U-Net M0`, `Fixed M1`, `Merged No-FB`, `Merged + FB1.0`, `Per-Lung + FB1.0`, `Full Adaptive-M1 v2 (FB1.0)`, and `Global ConvexHull`. |
| `FB_0.0` / `FB_0.25` / `FB_1.0` | **Whiteout Fallback Policy** ($\alpha_{\text{out}} \in \{0.00, 0.25, 1.00\}$) | Outside-lung attenuation on the 17 flagged low-confidence radiographs: Hard Zero (`0.00`), Soft-Alpha (`0.25`), and Unmasked Fallback (`1.00`). Note: Executed `E4–E6` and Multi-Backbone runs trained under `FB_1.0`; `FB_0.25` was benchmarked standalone on `E6` (`0.8517` MCC) and applied at inference in end-to-end DenseNet-121 impact testing. |
| `Track 3` | **Multi-Backbone & EMA-MGDA Evaluation** | Cross-architecture benchmark (`ResNet-50`, `DenseNet-121`, `EfficientNet-B0`) across `Unmasked Letterbox`, `Fixed M1`, `Adaptive-M1 v2 (FB1.0)`, and `EMA-Normalized MGDA`. |
| `Exp B` / `Exp C` (`COMA`) | **Bayesian Hyperparameter & Morphology Search** | 18-D Optuna TPE + MedianPruner search (*Computational Optimization of Mathematical Algorithms*, `COMA`) on validation (`val_mcc + 0.01*val_auc`) exposed for domain-shift overfitting analysis. |
| `Step 1` / `Track F` | **Binary Protocol & Wire Framing Evaluation** | `SXTV2` (`!4sIII`, zero Base64) vs. `Raw PNG`, `PNG over TLS 1.3`, and legacy `SXTV1 (JSON+Base64)` plus TCP streaming and SQLite WAL replay persistence. |
| `Track A` / `Track E` / `Track J` | **System Latency, Channel QoS & Concurrency Scaling** | Multi-resolution gate latency (`256²`–`Native`), emulated network profiles (`LAN`, `WAN`, `Constrained`, `Poor`), and concurrent TCP senders (`1–50`). |
| `Track B` / `Track C` / `Track H` | **Adversarial Robustness & Sub-Block Localization** | 23 cryptographic/pixel/transform attack vectors (`n=40`), block-size sweep (`4×4`–`32×32`), and unaligned tamper localization (`16²`–`256²`). |
| `Step 2` / `Track D` (`C0–C3`, `A1`) | **Two-Stage Risk Fusion & 4-Tier Admission Control** | Calibration (`666` val) and policy separation (`624` test) across `Baseline`, `Additive`, `Multiplicative`, and `Hybrid Max-Mean` fusion over 5 traffic streams (`LAN`, `WAN 35ms`, `Provisional + Drift`, `Burst Flood`, `Pixel Tamper`). |
| `Track G` & `Track I` | **Component Ablation & End-to-End Clinical Protection** | 8-config single-component removal study & downstream DenseNet-121 impact (`Original Clean`, `Watermarked Clean`, `Unblocked Tampered 48²`, `Gate-Blocked Tampered`). |

---

## 2. Section-by-Section Manuscript Hierarchy (`main.tex`)

1. **Title & Abstract** (`~220 words`): Problem (transport/insider tampering + extrathoracic shortcut learning + calibration instability), integrated three-pillar solution (`SXTV2` + Hybrid Risk Gate + `Adaptive-M1 v2` + Empirical WCE Calibration), concise headline metrics (`-25.00%` wire overhead vs. `SXTV1`, `100%` detection on 23 attack/transform vectors at `0.0%` FAR, `0.0000` MCC loss on clean watermarked `DenseNet-121` at `0.8594` Test MCC, transparent negative results on `EfficientNet-B0`, `Optuna` overfitting, and `MGDA`).
2. **I. Introduction**
   - *A. Motivation & Coupled Clinical Failure Modes*
   - *B. Central Research Question* (exact unified CN–DIP–Opt question)
   - *C. Key Contributions* (4 numbered items balanced across CN, DIP, Optimization, Integration) & Paper Organization.
3. **II. Related Work & Threat Model**
   - *A. Comparative Literature Survey* (Medical image security/watermarking, lung-masked pneumonia classification & shortcut suppression, multi-objective/imbalanced medical optimization) + **`Table I`: Comparative Feature Matrix** (matching Dr. Mehbub's `Table I` style: binary check/cross across Framing Efficiency, Crash-Safe Replay, Sub-Block Tamper Map, Risk-Adaptive Routing, Whiteout DIP Recovery, Multi-Objective Audit).
   - *B. Adversary Classes, Trust Boundaries & Scope* (Passive/Active MitM, Replay across restarts, Rogue/Revoked Sender, Insider Pixel Tamper outside acquisition enclave; explicit disclaimer excluding prior-to-enclave gradient adversarial ML attacks).
4. **III. System Architecture & Methodology**
   - **`Fig. 1`: End-to-End CN–DIP–Optimization Architecture Diagram** (vector schematic inline immediately after architecture intro).
   - *A. Zero-Leakage Cohort Partition (`Table II`)* (`5,856 -> 5,267` unique scans across `3,977 / 666 / 624` disjoint `group_id` splits).
   - *B. `SXTV2` Binary Framing & SQLite WAL Persistence* (16-byte `!4sIII` header layout, `20 MiB` allocation guard, SQLite WAL `BEGIN IMMEDIATE` + `±300s` freshness + `300s` failure history).
   - *C. Non-Bypassable `SecurityGate` & Hybrid Max-Mean Risk Control* (**`Algorithm 1`**: Serial Prerequisite -> 5-Check Core -> Stage 2 Risk Fusion & 4-Tier Doors; Stage 1 RTT calibration eq.; Candidate Additive/Multiplicative/Hybrid eqs. with weights $(0.25,0.20,0.25,0.30)$ and thresholds $(0.25,0.55,0.85)$).
   - *D. `Adaptive-M1 v2` Scale-Relative Parenchymal Conditioning* (Explicit TorchXRayVision `UNet_ResNet50_default` attribution; all 6 mathematical descriptors; $r_d=6, r_c=3$; Rules A–E; Stage 3 verification with canonical per-lung check $\text{Cov}'_k \in [0.05, 0.50]$ from `adaptive_m1_v2.py` L285; `fast_convex_hull` `1.0000` IoU equivalence / `1.48x` benchmarked speedup; fallback $\alpha_{\text{out}}$ policy; **`Algorithm 2`**).
   - *E. Objective Functions, `COMA` Bayesian Search & Clinical Calibration* (`WCE` $w_0=1.8671, w_1=0.6829$, Focal $\gamma=2.0$, Frank–Wolfe MGDA $\alpha^*$ + EMA gradient normalization, 18-D Optuna TPE `COMA` search, validation-only $\theta^*$ with $\text{Sens}_{\text{val}}\ge 0.99$).
5. **IV. Experimental Setup & Performance Metrics** (`Table III` Testbed Specs + Metrics formulas + Explicit methodological notes: synthetic context streams in Risk Routing, `time.sleep` channel emulation, analytic TLS record wire byte estimate vs. live TLS latency, and separation of `ResNet-50` ablation from `DenseNet-121` headline evaluation).
6. **V. Experimental Results & Analysis** (All figures placed **inline** immediately after first mention):
   - *A. Wire Overhead, Multi-Resolution Cost & Network Scalability* -> **`Fig. 2`** (Wire Protocol + Resolution Latency), **`Fig. 3`** (Network Profiles + Concurrency 1–50).
   - *B. Cryptographic Defense, Watermark Granularity & Risk Separation* -> **`Table IV`** (23 Attack/Transform Categories), **`Fig. 4`** (Block-Size Sweep + Unaligned Localization `16²`–`256²`), **`Fig. 5`** (8-Config Component Ablation + 4-Mode Risk Separation), **`Table V`** (Full 4-Mode Routing Accuracy across `624` Test Scans).
   - *C. Morphological Conditioning, Whiteout Fallback & Shortcut Suppression* -> **`Table VI`** (Full-Cohort `5,267`-scan Rule & Rollback Audit), **`Table VII`** (Controlled ResNet-50 Ablation & Fallback Table), **`Fig. 6`** (Ablation MCC vs. `NORMAL2-` FPR + Fallback Trade-off).
   - *D. Multi-Backbone Generalization, Optimization Failures & Clinical AI Impact* -> **`Table VIII`** (`ResNet-50`, `DenseNet-121`, `EfficientNet-B0` across Unmasked/Fixed/Adaptive/EMA-MGDA), **`Fig. 7`** (Multi-Backbone MCC + MGDA $\alpha_t$ Collapse vs. EMA Normalization), **`Table IX`** (`COMA` Bayesian Overfitting Collapse vs. Baselines), **`Table X` & `Fig. 8`** (End-to-End `DenseNet-121` Clean vs. Watermarked vs. Unblocked Tampered vs. Gate-Blocked + honest `0.9849` vs. `0.9875` inference-alpha explanation).
7. **VI. Threats to Validity, Limitations & Future Work** (All 10 technical limitations audited in Stage 1).
8. **VII. Conclusion**
9. **References** (Verified IEEE citations only; `[VERIFY]` markers if any external reference DOI cannot be confirmed).

---

## 3. GNUplot Figure Suite Registry (`paper/figures/`)

All `.plt` scripts follow `Bishal.zip` conventions (`postscript eps enhanced color solid colortext`, `Times-Roman`, explicit line styles, blank-line-separated `index` `.dat` inputs, external top horizontal keys). Vector `.eps` and `.pdf` outputs are placed alongside `.plt` + `.dat` files:

- `fig1_architecture.eps` / `.pdf`: System architecture schematic (`SXTV2` $\to$ `SecurityGate` $\to$ `Risk Router` $\to$ `Adaptive-M1 v2` $\to$ `DenseNet-121`).
- `fig2_protocol_and_resolution.plt` + `.dat`: `(a)` Framing overhead & TX latency vs. TLS/`SXTV1`; `(b)` Mean vs. P95 gate latency across `256²`..`Native`.
- `fig3_network_and_concurrency.plt` + `.dat`: `(a)` Emulated `LAN`/`WAN`/`Constrained`/`Poor` breakdown (Gate vs. Channel TX); `(b)` Concurrency `1–50` senders Throughput & Mean/P95 Latency.
- `fig4_watermark_and_localization.plt` + `.dat`: `(a)` Block-size `4×4`–`32×32` Latency vs. `16×16` IoU; `(b)` Unaligned `16²`–`256²` IoU/Dice/Precision.
- `fig5_ablation_and_risk.plt` + `.dat`: `(a)` 8-Config Component Ablation Detection `%` & Latency; `(b)` 4-Mode Fused Risk Score across 5 operational streams.
- `fig6_dip_ablation_and_fallback.plt` + `.dat`: `(a)` Controlled ResNet-50 `E1–E6` + `E6_CONVEX` MCC vs. `NORMAL2-` FPR; `(b)` `FB_0.0/0.25/1.0` Fallback Trade-off.
- `fig7_multibackbone_and_mgda.plt` + `.dat`: `(a)` Multi-Backbone MCC (showing `DenseNet-121` gain, `EfficientNet-B0` drop, and `EMA-MGDA` shortfall); `(b)` MGDA $\alpha_t$ trajectory across epochs (`T1_MGDA` collapse vs. `EMA-Normalized MGDA`).
- `fig8_clinical_protection_impact.plt` + `.dat`: DenseNet-121 end-to-end diagnostic metrics across `Original Clean`, `Watermarked Clean`, and `Unblocked Tampered` (`624/624` quarantined).
