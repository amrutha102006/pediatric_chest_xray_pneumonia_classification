# Contributing to the Pneumonia Screening System

This guide outlines our team collaboration standards, branch conventions, and quality gates for the three project teammates working across **Computer Networks (CN)**, **Digital Image Processing (DIP)**, and **Deep Learning / Optimization (DL/COMA)**.

---

## 1. Team Collaboration Model & Subject Ownership

To maintain clean module boundaries and avoid merge conflicts, each teammate has primary ownership of specific project domains:

| Domain | Primary Files & Directories | Core Responsibilities |
| :--- | :--- | :--- |
| **DIP & Preprocessing** | `src/dataset_letterbox.py`, `src/segmentation.py`, `src/unet.py` | Aspect ratio preservation, dynamic range checks, lung mask post-processing, intensity scaling. |
| **Deep Learning & Inference** | `notebooks/`, `src/evaluate.py`, `experiments/baseline_2_unet/` | ResNet50 training, threshold calibration, classification metrics, false-positive analysis. |
| **CN Security & Systems** | `coma_cn_deliverables/security_module/`, `demonstrate_cn_to_dip.py`, `theme_tokens.py`, `ui_components.py`, `interactive_gui_app.py` | Cryptography, watermarking, packet framing, anti-replay, security telemetry, clinical workstation UI. |

---

## 2. Git Branching Strategy

We follow a feature-branch workflow. **Direct pushes to `main` are restricted.**

```
main (Production-ready, tested milestone releases)
  │
  ├── feat/dip-enhanced-contrast       (DIP module improvements)
  ├── feat/cn-extended-invariants       (Additional network attack vectors)
  ├── feat/dl-resnet-calibration        (Model fine-tuning or evaluation metrics)
  └── fix/gui-scroll-scaling            (Bug fixes or UI refinements)
```

### Branch Naming Conventions
- `feat/dip-<description>` — Digital Image Processing or segmentation enhancements.
- `feat/cn-<description>` — Network security, protocols, or attack simulation features.
- `feat/dl-<description>` — Neural network architecture or classification code.
- `feat/gui-<description>` — Clinical workstation interface and visualization updates.
- `fix/<issue-description>` — Bug fixes addressing reproducible defects.
- `docs/<description>` — Documentation or report updates.

---

## 3. Pull Request (PR) Workflow

1. **Branch Off `main`:**
   ```bash
   git checkout main
   git pull origin main
   git checkout -b feat/your-feature-name
   ```
2. **Develop & Test Locally:**
   Ensure all automated verification checks pass:
   ```bash
   python demonstrate_cn_to_dip.py
   ```
3. **Commit with Semantic Messages:**
   - `feat: add adaptive histogram equalization in DIP ingest`
   - `fix: resolve race condition in security gate telemetry queue`
   - `docs: update setup instructions for Linux CUDA 12.1`
4. **Push Branch & Open a Pull Request:**
   ```bash
   git push origin feat/your-feature-name
   ```
5. **Peer Review:**
   - At least one teammate must review and approve the PR before merging into `main`.

---

## 4. Pre-Commit Checklist & Golden Rules

> [!CAUTION]
> **NEVER COMMIT MEDICAL DATASETS OR MODEL WEIGHTS**
> - Do NOT commit files from `data/` (`.jpeg`, `.png` chest X-rays).
> - Do NOT commit large PyTorch checkpoints (`*.pth`, `*.pt`, `*.ckpt` > 100 MB).
> - Verify `git status` before running `git add` to ensure no binary files or virtual environments are staged.

### Pre-Commit Checklist:
- [ ] No hardcoded personal or absolute machine paths (use `pathlib.Path` relative to repo root).
- [ ] No API keys, credentials, or private keys committed.
- [ ] No modifications to the standardized split manifests (`corrected_split_manifest.csv`).
- [ ] Code runs cleanly with `demonstrate_cn_to_dip.py` and `interactive_cli_app.py`.
- [ ] Any new Python dependencies are added to `requirements.txt`.

---

## 5. Conflict Avoidance on Shared Manifests

- Manifest files (`full_segmentation_manifest_PORTABLE.csv`, `corrected_split_manifest.csv`) are standardized research records.
- If you generate new experimental outputs, create a uniquely named run folder under `experiments/` rather than modifying existing baseline records.
