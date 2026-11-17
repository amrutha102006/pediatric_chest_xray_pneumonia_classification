# Pneumonia Screening System: Multimodal Clinical Research Workstation

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![GUI-CustomTkinter](https://img.shields.io/badge/GUI-CustomTkinter-2A7F7A.svg)](https://github.com/TomSchimansky/CustomTkinter)
[![Security-Ed25519+AES--GCM](https://img.shields.io/badge/Security-Ed25519%20%2B%20AES--256--GCM-1F4E79.svg)](https://cryptography.io/)

A multi-disciplinary clinical research platform integrating **Computer Networks (CN) Security**, **Digital Image Processing (DIP)**, **Deep Learning (U-Net & ResNet50)**, and **Multi-Objective Optimization (COMA)** for trustworthy pediatric pneumonia screening from chest radiographs.

---

## Architecture & Workflow Overview

The platform guarantees end-to-end security and diagnostic integrity across hospital acquisition, network transmission, preprocessing, and classification:

```
[ Hospital Acquisition Node ]
      │
      ├─> 1. Fragile LSB HMAC-SHA256 Watermark (8x8 block tamper localization)
      ├─> 2. SHA-256 Pixel Integrity Digest
      ├─> 3. AES-256-GCM Authenticated Encryption (Header bound as AAD)
      └─> 4. Ed25519 Asymmetric Digital Signature
      │
[ Network Transmission Layer (SXTV1 Frame) ]
      │
[ Receiver Security Gate (Strict Invariant Enforcement) ]
      │
      ├─ Invariant 1: Ed25519 Origin Authenticity ───────┐
      ├─ Invariant 2: AES-256-GCM Ciphertext Integrity   │ Fails any check?
      ├─ Invariant 3: Anti-Replay Nonce Cache            ├─────────────────> [ Quarantine Isolation ]
      ├─ Invariant 4: Fragile Watermark Verification     │                   (Blocks pipeline, prevents
      └─ Invariant 5: SHA-256 Digest Verification ───────┘                    poisoned inference)
      │
      ▼ (All Invariants Passed: ACCEPTED)
[ Verified DIP Ingest & Preprocessing ]
      │
      ├─ Dynamic range verification (p99 - p1 >= 30.0)
      ├─ Dimensions & aspect ratio validation
      └─ Letterbox 512x512 scaling with TorchXRayVision intensity calibration
      │
[ Deep Learning Diagnostic Core ]
      │
      ├─ U-Net Lung Segmentation (M1 Refined Component Analysis)
      ├─ Anatomical Masking (Extracts pure lung parenchyma, isolates rib/tissue artifacts)
      └─ ResNet50 Classifier Inference (Calibrated threshold = 0.50)
      │
[ Clinical Research Workstation Output ]
      │
      ├─ Diagnostic Prediction: NORMAL vs. PNEUMONIA (with Confidence Score)
      ├─ Tamper Localization Heatmap & Security Audit Telemetry
      └─ Multimodal Visualization: Original, Segmented Mask, and Lung Parenchyma
```

---

## Repository Structure

```
├── coma_cn_deliverables/               # Computer Networks Security & COMA optimization module
│   ├── security_module/                # Core cryptographic and watermarking logic
│   │   ├── watermark.py                # 8x8 block fragile LSB-HMAC watermarking & localization
│   │   ├── secure_channel.py           # Ed25519 signing, AES-256-GCM AEAD, anti-replay
│   │   ├── dip_handoff.py              # DIP security gate, invariant verifier, quarantine router
│   │   └── protocol.py                 # SXTV1 wire protocol, frame serialization
│   ├── bayes_opt/                      # Multi-objective Bayesian optimization components
│   └── results/                        # Security demo audit logs, metrics JSON/CSV, figures
├── src/                                # Core image processing and neural network modules
│   ├── dataset_letterbox.py            # Letterbox resizing & TorchXRayVision normalization
│   ├── unet.py                         # U-Net architecture for pulmonary field segmentation
│   ├── segmentation.py                 # Anatomical mask generation & connected component cleanup
│   └── evaluate.py                     # Evaluation utilities and confusion matrix routines
├── experiments/                        # Experiment configurations, manifests, and reports
│   ├── baseline_2_unet/                # U-Net segmentation baseline & M0/M1 manifests
│   │   ├── manifests/                  # Cohort definitions
│   │   └── results/full_dataset/       # full_segmentation_manifest_PORTABLE.csv (5,267 images)
│   └── pneumonia_corrected_grouped_baseline/ # Corrected split manifests & false positive reviews
├── notebooks/                          # Jupyter analysis and model training notebooks
│   └── corrected_dataset_resnet50.ipynb # ResNet50 classification notebook
├── theme_tokens.py                     # Clinical Research Workstation UI design system & tokens
├── ui_components.py                    # Accessible CustomTkinter components (cards, badges, steppers)
├── interactive_gui_app.py              # Modern Windows 11-era Clinical Desktop GUI application
├── interactive_cli_app.py              # Terminal interactive console for headless environments
├── demonstrate_cn_to_dip.py            # CLI verification script showing CN -> DIP continuation
├── LAUNCH_GUI_DEMO.bat                 # One-click launcher for the graphical workstation
├── LAUNCH_CLI_DEMO.bat                 # One-click launcher for the terminal console
├── run_continuation_demo.bat           # One-click launcher for the continuation verification
├── requirements.txt                    # Project Python dependencies
├── .env.example                        # Template for environment configuration
└── SETUP.md                            # Detailed installation and dataset preparation guide
```

---

## Quickstart

### 1. Prerequisites & Environment Setup
Clone the repository and install dependencies in a Python 3.10+ virtual environment:
```bash
git clone <repository-url>
cd pneumonia_mega_project_HANDOVER

# Create and activate virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

*(For PyTorch with CUDA acceleration, refer to [SETUP.md](SETUP.md).)*

### 2. Dataset & Model Checkpoints
- Medical datasets (`data/chest_xray/`) and large `.pth` model weights are excluded from Git to prevent repository bloat and comply with medical data privacy guidelines.
- Follow [SETUP.md](SETUP.md) for instructions on downloading the Kermany et al. chest X-ray cohort and placing `best_resnet50_M1.pth`.

### 3. Launching the Workstation
- **Graphical Clinical Workstation (Recommended):**
  - Double-click `LAUNCH_GUI_DEMO.bat` on Windows, or run:
    ```bash
    python interactive_gui_app.py
    ```
- **Interactive Command-Line Application:**
  - Double-click `LAUNCH_CLI_DEMO.bat`, or run:
    ```bash
    python interactive_cli_app.py
    ```
- **Automated Pipeline Continuation Verification:**
  - Double-click `run_continuation_demo.bat`, or run:
    ```bash
    python demonstrate_cn_to_dip.py
    ```

---

## Core Technologies & Security Invariants

| Layer | Technology | Security / Processing Objective |
| :--- | :--- | :--- |
| **Origin Authenticity** | **Ed25519 (RFC 8032)** | Public-key asymmetric signatures verify transmitting hospital identity. |
| **Confidentiality & AEAD** | **AES-256-GCM** | Authenticated symmetric encryption; binds packet metadata as Additional Authenticated Data (AAD). |
| **Freshness (Anti-Replay)**| **64-bit Nonce + Cache** | In-memory timestamped cache rejects replayed packets. |
| **Tamper Localization** | **Fragile LSB-HMAC** | 8x8 block-level watermarking localizes sub-regional pixel modifications (PSNR > 51 dB). |
| **Integrity Digest** | **SHA-256** | Strict cryptographically secure pixel-level verification. |
| **DIP Preprocessing** | **TorchXRayVision** | Dynamic range validation (p99 - p1 >= 30) & 512x512 letterbox aspect preservation. |
| **Pulmonary Segmentation** | **U-Net (M1 Refined)** | Two-component lung extraction filtering clavicle/cardiac boundaries. |
| **Classification Core** | **ResNet50 Classifier** | Deep residual feature extraction targeting bacterial vs. viral vs. normal patterns. |

---

## Collaboration & Team Workflow

- Teammates collaborating on this project should review [CONTRIBUTING.md](CONTRIBUTING.md) for branch naming conventions (`feat/dip-*`, `feat/cn-*`, `feat/coma-*`), pull request procedures, and code quality expectations.
- Never commit medical dataset images or `.pth` checkpoints directly to Git.

---

## License & Research Notice
This software is developed for academic research and clinical engineering evaluation. Not certified for standalone diagnostic use without clinical oversight.
