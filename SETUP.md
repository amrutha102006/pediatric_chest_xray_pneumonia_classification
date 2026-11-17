# Environment Setup and Installation Guide

This guide describes how to configure your environment, install dependencies, prepare the dataset, and place the trained model checkpoints for the **Pneumonia Screening System**.

---

## 1. System Requirements

- **Operating System:** Windows 10/11, Ubuntu 20.04/22.04 LTS, or macOS (12+)
- **Python Version:** Python 3.10, 3.11, or 3.12 (Python 3.14 is currently not recommended due to third-party C-extension constraints)
- **RAM:** Minimum 8 GB (16 GB recommended for full cohort inference)
- **GPU (Optional):** NVIDIA GPU with CUDA 11.8 or 12.1 for accelerated segmentation and inference. CPU fallback is fully supported.

---

## 2. Environment Creation & Installation

### Step A: Clone the Repository
```bash
git clone <repository-url>
cd pneumonia_mega_project_HANDOVER
```

### Step B: Create and Activate a Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### Step C: Install PyTorch
Choose the version corresponding to your hardware:

- **GPU (CUDA 12.1):**
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
  ```
- **GPU (CUDA 11.8):**
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
  ```
- **CPU Only:**
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  ```

### Step D: Install Project Dependencies
```bash
pip install -r requirements.txt
```

---

## 3. Dataset Acquisition & Placement

The project uses the widely cited pediatric chest radiograph dataset (Kermany et al., *Cell* 2018):
- **Source:** [Kaggle Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

### Expected Directory Layout
Download and extract the dataset so that images reside under `data/chest_xray/`:

```
pneumonia_mega_project_HANDOVER/
└── data/
    └── chest_xray/
        ├── test/
        │   ├── NORMAL/             # e.g., IM-0001-0001.jpeg, NORMAL2-IM-0337-0001.jpeg
        │   └── PNEUMONIA/          # e.g., person1_virus_6.jpeg, person3_bacteria_13.jpeg
        ├── train/
        │   ├── NORMAL/
        │   └── PNEUMONIA/
        └── val/
            ├── NORMAL/
            └── PNEUMONIA/
```

> **Note on Data Splits:** Do not re-split or shuffle the cohort. The project relies on the standardized split manifests defined in `experiments/pneumonia_corrected_grouped_baseline/manifests/` and `experiments/baseline_2_unet/results/full_dataset/full_segmentation_manifest_PORTABLE.csv`.

---

## 4. Model Checkpoint Placement

To run the deep learning classification stage (ResNet50), place the pre-trained weights in the following target directory:

```
experiments/baseline_2_unet/classifier/experiment_C_unet_M1/best_resnet50_M1.pth
```

- **File size:** ~269.5 MB
- If you were provided with an external link (Google Drive / Hugging Face / research team storage) for `best_resnet50_M1.pth`, place it in the path shown above.
- The system will detect and load this checkpoint automatically. If absent, the security gate and DIP preprocessing will still execute normally, while classification will report that the checkpoint is pending placement.

---

## 5. Verification & Testing

Verify that your installation and all three subsystems (CN security, DIP handoff, and DL classification) are functioning properly:

### 1. Run the Automated Continuation Verification
```bash
python demonstrate_cn_to_dip.py
```
*Expected output:* A complete multi-stage execution log showing:
- Fragile LSB watermarking embedding (PSNR > 51 dB)
- AES-256-GCM encryption & Ed25519 signing
- Receiver security gate verification (all 5 invariants passed)
- Verified DIP handoff & TorchXRayVision letterbox resizing
- ResNet50 model evaluation and prediction

### 2. Launch the Clinical Research Workstation GUI
```bash
# Windows launcher
LAUNCH_GUI_DEMO.bat
# Or via CLI
python interactive_gui_app.py
```

### 3. Launch the Terminal Interactive Console
```bash
# Windows launcher
LAUNCH_CLI_DEMO.bat
# Or via CLI
python interactive_cli_app.py
```

---

## 6. Troubleshooting

- **CustomTkinter DPI Scaling on Multi-Monitor Setups:**
  If the interface appears slightly scaled on high-DPI displays, CustomTkinter auto-detects scale. You can force scaling in code via `customtkinter.set_widget_scaling(1.0)`.
- **PyTorch `weights_only` Warning/Error on PyTorch 2.6+:**
  The project loader incorporates a fallback for older checkpoint formats (`weights_only=False`) when unpickling scalar numpy types.
- **Portability Across Operating Systems:**
  All file paths across `demonstrate_cn_to_dip.py`, `interactive_gui_app.py`, and `ui_components.py` use `pathlib.Path` and relative project root discovery, ensuring cross-platform compatibility on Windows, Linux, and macOS.
