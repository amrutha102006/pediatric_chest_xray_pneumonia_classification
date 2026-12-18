# Self-Critical IEEE Reviewer & Quality Checklist (`REVIEWER_CHECKLIST.md`)

**Target Template:** `\documentclass[conference]{IEEEtran}` (`main.tex` + `supplementary.tex` + `references.bib`)  
**Audit Date:** 2026-12-15

---

## 1. Scientific Rigor & Pillar Balance
- [x] **Cohesive Central Research Question:** Security (provenance, replay, risk admission), DIP (`Adaptive-M1 v2`), and Optimization (`WCE`, `MGDA`, `COMA` BayesOpt, calibration) are unified cleanly around distributed pediatric triage reliability.
- [x] **Balanced Pillar Coverage:** CN (Sections III-B/C, IV, V-A/B), DIP (Sections III-D, V-C), and Optimization/DL (Sections III-E, V-D) each receive rigorous equations, algorithms, tables, and inline figures.
- [x] **Controlled Ablation vs. Multi-Backbone Separation:** ResNet-50 `bs=32` ablation (`Table VII`) is strictly separated from ResNet-50 `bs=8` loss sweeps (`Table VIII`) and DenseNet-121 `0.8594` headline metrics (`Table VIII` & `Table X`).
- [x] **Dataset & Leakage Hygiene:** Clearly states `5,856 -> 5,267` unique scans (`3,977 / 666 / 624`), `0/0/0` cross-split candidate group overlap, retained test-internal duplicates, and synthetic derived attack samples vs. independent scans.
- [x] **U-Net Attribution:** Explicitly attributes segmentation probability maps `(P_R, P_L)` to pretrained TorchXRayVision `UNet_ResNet50_default` (`Cohen et al., 2022`).
- [x] **Candid Negative Results:** Transparently reports `Raw MGDA` (`0.5617` MCC), `EMA-MGDA` shortfalls (`-0.09` to `-0.18` MCC vs. WCE), `COMA` Optuna overfitting (`0.9772 -> 0.5840` MCC), `EfficientNet-B0` regression (`0.8147 -> 0.7569`), and `Per-Lung No-Gate` threshold collapse (`0.6864` at $\theta^*=0.10$).

## 2. Nomenclature, Notation & Formatting
- [x] **Zero Internal Jargon in Headings/Body:** `Track A–J`, `Track 1–3`, `E1–E6`, `C0–C3`, `Experiment B/C` replaced with reader-facing labels (`Objective Function Comparison`, `Morphological Conditioning Ablation`, etc.).
- [x] **Consistent Mathematical Notation:** Symbols $(r_{\text{dev}}, r_{\text{net}}, r_{\text{ses}}, r_{\text{img}})$, $R_{\text{hybrid}}$, $(\tau_1,\tau_2,\tau_3)$, $(P_R, P_L)$, $(\text{Cov}_k, U_{\text{prob},k}, H_{\text{frac},k}, C_k, D_{\text{sol},k}, A_{\text{sym}})$, $r_d, r_c$, $\alpha_{\text{out}}$, $\alpha^*$, and $\theta^*$ are defined sequentially before use.
- [x] **Inline Extensionless Figures (`fig1`–`fig8`):** Every figure appears immediately after its first `\ref{fig:...}` citation using `\includegraphics{figures/fig*}` (compatible with both `pdflatex` `.pdf` and `latex`+`dvips` `.eps`).
- [x] **GNUplot Scripts & Data Files:** All 7 quantitative figures include runnable `Bishal.zip`-style `.dat` + `.plt` files alongside pre-rendered `.eps`/`.pdf` vector files.

## 3. Bibliography & Citation Verification
- [ ] **`% [VERIFY]` Tags in `references.bib` Before Camera-Ready Submission:** All core authors, titles, years, and verified proceedings/volumes/pages are populated cleanly; minor missing DOIs or ambiguous publisher paginations are explicitly flagged with `% [VERIFY]` in [references.bib](file:///d:/pneumonia_mega_project_HANDOVER/cn_risk_adaptive_gate/paper/references.bib) (`Cohen2022TorchXRayVision`, `Ronneberger2015UNet`, `He2016ResNet`, `Huang2017DenseNet`, `Tan2019EfficientNet`, `Lin2017FocalLoss`, `Selvaraju2017GradCAM`, `Desideri2012MGDA`, `Sener2018MGDA`, `Akiba2019Optuna`, `Zuiderveld1994CLAHE`, `Dworkin2007GCM`, `Bernstein2012Ed25519`, `DeGrave2021Shortcuts`, `Zech2018Generalization`, `Matthews1975MCC`). Verify these DOIs on IEEE Xplore / CrossRef before camera-ready upload.
- [ ] **Author Metadata Placeholders:** Replace `[Student Researcher]` / `[student.email@iiitr.ac.in]` in `main.tex` and `supplementary.tex` with finalized author names/emails and institutional grant footnotes (if any) prior to submission.
- [ ] **PDF Compilation Check on Target TeX Host (Overleaf / Linux TeX Live):** Run:
  ```bash
  cd cn_risk_adaptive_gate/paper
  pdflatex main.tex
  bibtex main
  pdflatex main.tex
  pdflatex main.tex
  ```
  and verify `main.pdf` page count lands cleanly within `8–10` pages with zero undefined references (`LaTeX Warning: Reference ... undefined`) and zero overfull `\hbox` overflows in two-column tables.
