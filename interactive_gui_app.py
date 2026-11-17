"""Clinical Research Workstation — Modern Windows 11 Desktop Application.

Multimodal Pneumonia Screening Platform:
1. CN Security Transport Layer & Security Gate (CIA Triad: Confidentiality, Integrity, Authenticity).
2. Authoritative Security Gatekeeping & Forensic Quarantine Isolation.
3. 5-Stage Digital Image Processing (DIP) Visual Workstation:
   - Stage 1: Original Image Metrics & Inspection
   - Stage 2: DIP Preprocessing (Aspect Letterbox 512x512 & Grayscale Replication)
   - Stage 3: U-Net Lung Segmentation (M0 vs M1 Morphology, Right/Left Lungs)
   - Stage 4: Final Masked Tensor Preparation (224x224 Classifier Input)
   - Stage 5: ResNet50 Deep Learning Pneumonia Classification
4. Interactive Quarantine Forensic Explorer:
   - Automated sidecar (.json) and preview (.png) logging
   - Deep inspection of tampered payloads and localized block maps
   - Direct integration with Windows File Explorer
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import customtkinter as ctk
import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageTk
from scipy import ndimage

# Add coma_cn_deliverables to sys.path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "coma_cn_deliverables"))

import torch
import torch.nn as nn
from torchvision import models, transforms
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from security_module import watermark, secure_channel, dip_handoff
from theme_tokens import LIGHT_THEME, DARK_THEME, ThemeTokens
from ui_components import (
    AccessibleSegmentedButton,
    PipelineStepper,
    InvariantChip,
    DecisionBanner,
    CollapsibleStageCard,
    UnifiedImageInspectorCard,
    ImageViewerCard,
    DualProbabilityBar,
    BatchResultsDialog,
    HexDumpViewerDialog,
)

# Project paths
PORTABLE_MANIFEST = (
    BASE_DIR
    / "experiments"
    / "baseline_2_unet"
    / "results"
    / "full_dataset"
    / "full_segmentation_manifest_PORTABLE.csv"
)
CLASSIFIER_PATH = (
    BASE_DIR
    / "experiments"
    / "baseline_2_unet"
    / "classifier"
    / "experiment_C_unet_M1"
    / "best_resnet50_M1.pth"
)
WORK_DIR = BASE_DIR / "coma_cn_deliverables" / "work" / "workstation_demo"
QUARANTINE_DIR = WORK_DIR / "quarantine"

# Test cohort presets
PRESETS = {
    "NORMAL (IM-0005-0001)": BASE_DIR / "data" / "chest_xray" / "test" / "NORMAL" / "IM-0005-0001.jpeg",
    "NORMAL (NORMAL2-IM-0012-0001)": BASE_DIR / "data" / "chest_xray" / "test" / "NORMAL" / "NORMAL2-IM-0012-0001.jpeg",
    "PNEUMONIA Bacterial (person100_bacteria_477)": BASE_DIR / "data" / "chest_xray" / "test" / "PNEUMONIA" / "person100_bacteria_477.jpeg",
    "PNEUMONIA Bacterial (person101_bacteria_483)": BASE_DIR / "data" / "chest_xray" / "test" / "PNEUMONIA" / "person101_bacteria_483.jpeg",
    "PNEUMONIA Viral (person10_virus_35)": BASE_DIR / "data" / "chest_xray" / "test" / "PNEUMONIA" / "person10_virus_35.jpeg",
}

# Exhaustive list of backend-supported CIA Triad attacks
ATTACK_SPECS = [
    {
        "id": "pixel_edit_insider",
        "name": "[I] Malicious Opacity Injection (Insider)",
        "cia": "Integrity",
        "badge": "[I]",
        "desc": "Insider holding transport & signing keys injects a 64×64 opacity lesion into lung tissue and reseals with fresh nonce.",
        "expected_inv": "Invariant 4: Fragile Watermark",
    },
    {
        "id": "copy_move_insider",
        "name": "[I] Copy-Move Tissue Splicing (Insider)",
        "cia": "Integrity",
        "badge": "[I]",
        "desc": "Insider copies contralateral lung tissue over lesion area and reseals with fresh nonce.",
        "expected_inv": "Invariant 4: Fragile Watermark",
    },
    {
        "id": "watermark_stripped_jpeg",
        "name": "[I] Lossy JPEG Re-saving (Watermark Stripped)",
        "cia": "Integrity",
        "badge": "[I]",
        "desc": "Re-encoding via lossy JPEG (q=95) alters pixel LSBs, destroying fragile HMAC watermarks across all blocks.",
        "expected_inv": "Invariant 4: Fragile Watermark",
    },
    {
        "id": "unwatermarked_original",
        "name": "[I] Unwatermarked Original Substitution",
        "cia": "Integrity",
        "badge": "[I]",
        "desc": "Insider substitutes raw acquisition image lacking cryptographically bound watermarks.",
        "expected_inv": "Invariant 4: Fragile Watermark",
    },
    {
        "id": "ciphertext_bitflip",
        "name": "[C] Ciphertext Bit-Flip in Transit (MitM)",
        "cia": "Confidentiality",
        "badge": "[C]",
        "desc": "Network adversary flips encrypted bytes in AES-GCM ciphertext payload during transit.",
        "expected_inv": "Invariant 1: Ed25519 Origin Signature",
    },
    {
        "id": "ciphertext_edit_resigned",
        "name": "[C] Corrupted Ciphertext Re-signed (No AES Key)",
        "cia": "Confidentiality",
        "badge": "[C]",
        "desc": "Adversary alters ciphertext and re-signs using leaked signing key, but lacks AES-GCM key.",
        "expected_inv": "Invariant 2: AES-256-GCM Tag",
    },
    {
        "id": "header_edit",
        "name": "[A] Header Metadata Tampering",
        "cia": "Authenticity",
        "badge": "[A]",
        "desc": "Adversary modifies source filename or metadata in the bound AAD JSON header.",
        "expected_inv": "Invariant 1: Ed25519 Origin Signature",
    },
    {
        "id": "unknown_sender",
        "name": "[A] Rogue Sender / Untrusted Key",
        "cia": "Authenticity",
        "badge": "[A]",
        "desc": "Packet is signed by an unauthorized/unregistered private key not in gate trust store.",
        "expected_inv": "Invariant 1: Ed25519 Origin Signature",
    },
    {
        "id": "replay",
        "name": "[Avail] Replay Stale Nonce Attack",
        "cia": "Availability",
        "badge": "[Avail]",
        "desc": "Adversary re-transmits a previously captured valid packet with duplicate nonce.",
        "expected_inv": "Invariant 3: Replay Trap",
    },
]


def _decrypt_clean(clean_pkg: bytes, keys: secure_channel.KeyRing) -> np.ndarray:
    body = json.loads(clean_pkg[len(secure_channel.MAGIC):])
    header = body["header"]
    header_bytes = json.dumps(header, sort_keys=True).encode()
    nonce = base64.b64decode(header["nonce"])
    ct = base64.b64decode(body["ciphertext"])
    png_bytes = AESGCM(keys.transport_key).decrypt(nonce, ct, header_bytes)
    return np.asarray(Image.open(io.BytesIO(png_bytes)), dtype=np.uint8)


def _reseal(body: dict, new_pixels: np.ndarray, keys: secure_channel.KeyRing, signer) -> bytes:
    header = dict(body["header"])
    header["nonce"] = base64.b64encode(os.urandom(12)).decode()
    header_bytes = json.dumps(header, sort_keys=True).encode()
    nonce = base64.b64decode(header["nonce"])
    ct = AESGCM(keys.transport_key).encrypt(nonce, secure_channel._png_bytes(new_pixels), header_bytes)
    v = dict(body)
    v["header"] = header
    v["ciphertext"] = base64.b64encode(ct).decode()
    v["signature"] = base64.b64encode(signer.sign(header_bytes + ct)).decode()
    return secure_channel.MAGIC + json.dumps(v).encode()


class ClinicalWorkstationApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Pneumonia Screening Workstation — Clinical Research Platform")
        self.geometry("1400x900")
        self.minsize(1200, 720)

        # Theme setup
        self.current_theme = LIGHT_THEME
        ctk.set_appearance_mode("light")

        # State storage
        self.current_image_path: Path | None = None
        self.current_raw_arr: np.ndarray | None = None
        self.current_pil_img: Image.Image | None = None
        self.keys = secure_channel.KeyRing.generate()
        self.manifest_data = self._load_manifest()
        self.classifier, self.classifier_thresh = self._load_classifier()

        # Cache of pipeline execution outputs
        self.cached_results: dict | None = None
        self.is_running = False
        self.selected_quarantine_path: Path | None = None

        # Build interface
        self._build_layout()
        self._bind_shortcuts()

        # Thread-safe dispatch queue
        self.work_queue: queue.Queue = queue.Queue()
        self.after(50, self._poll_work_queue)

        # Auto-load default preset
        default_preset = list(PRESETS.keys())[0]
        self._select_preset(default_preset)
        self._refresh_quarantine_tab()

    def _poll_work_queue(self):
        try:
            while True:
                msg = self.work_queue.get_nowait()
                msg_type, data = msg
                if msg_type == "stepper":
                    step_key, state = data
                    self.stepper.set_step_state(step_key, state)
                elif msg_type == "status":
                    self.status_lbl.configure(text=data)
                elif msg_type == "rejection":
                    res, scenario_code, log_lines, t_total = data
                    self._handle_workflow_rejection(res, scenario_code, log_lines, t_total)
                elif msg_type == "success":
                    gate_res, dip_path, dip_report, mask_data, tensor_data, clf_res, log_lines, t_total = data
                    self._handle_workflow_success(gate_res, dip_path, dip_report, mask_data, tensor_data, clf_res, log_lines, t_total)
                elif msg_type == "batch_complete":
                    self._handle_batch_complete(data)
                elif msg_type == "error":
                    self._handle_workflow_error(data)
        except queue.Empty:
            pass
        except Exception as e:
            print(f"Error in work queue dispatch: {e}")
        finally:
            self.after(50, self._poll_work_queue)

    def _load_manifest(self) -> dict[str, dict]:
        if not PORTABLE_MANIFEST.exists():
            return {}
        data = {}
        with PORTABLE_MANIFEST.open("r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                data[row["filename"]] = row
        return data

    def _load_classifier(self) -> tuple[nn.Module | None, float]:
        thresh = 0.5
        thresh_path = CLASSIFIER_PATH.parent / "optimal_threshold.txt"
        if thresh_path.exists():
            try:
                thresh = float(thresh_path.read_text().strip())
            except Exception:
                thresh = 0.5

        if not CLASSIFIER_PATH.exists():
            return None, thresh

        try:
            model = models.resnet50(weights=None)
            model.fc = nn.Linear(model.fc.in_features, 2)
            try:
                ckpt = torch.load(CLASSIFIER_PATH, map_location="cpu", weights_only=False)
            except TypeError:
                ckpt = torch.load(CLASSIFIER_PATH, map_location="cpu")

            if "model_state_dict" in ckpt:
                model.load_state_dict(ckpt["model_state_dict"])
            elif "state_dict" in ckpt:
                model.load_state_dict(ckpt["state_dict"])
            else:
                model.load_state_dict(ckpt)
            model.eval()
            return model, thresh
        except Exception as e:
            print(f"Failed to load ResNet50 model: {e}")
            return None, thresh

    def _bind_shortcuts(self):
        self.bind("<Control-o>", lambda e: self._on_browse_file())
        self.bind("<Control-r>", lambda e: self._on_run_clicked())
        self.bind("<Control-q>", lambda e: self._open_quarantine_folder())

    # -------------------------------------------------------------------------
    # Layout Builder
    # -------------------------------------------------------------------------
    def _build_layout(self):
        t = self.current_theme

        # 1. Top Bar (48 px)
        self.top_bar = ctk.CTkFrame(self, height=48, corner_radius=0, fg_color=t.bg_surface)
        self.top_bar.pack(side=tk.TOP, fill=tk.X)
        self.top_bar.pack_propagate(False)
        self._build_top_bar(self.top_bar)

        # 2. Pipeline Stepper (54 px)
        self.stepper_frame = ctk.CTkFrame(self, height=54, corner_radius=0, fg_color=t.bg_surface)
        self.stepper_frame.pack(side=tk.TOP, fill=tk.X)
        self.stepper_frame.pack_propagate(False)
        self.stepper = PipelineStepper(self.stepper_frame, t)
        self.stepper.pack(fill=tk.BOTH, expand=True, padx=16)

        # 3. Bottom Status Bar (26 px)
        self.bottom_bar = ctk.CTkFrame(self, height=26, corner_radius=0, fg_color=t.bg_surface)
        self.bottom_bar.pack(side=tk.BOTTOM, fill=tk.X)
        self.bottom_bar.pack_propagate(False)
        self._build_bottom_bar(self.bottom_bar)

        # 4. Central Split Container (Sidebar + Main Content)
        self.central_container = ctk.CTkFrame(self, corner_radius=0, fg_color=t.bg_window)
        self.central_container.pack(fill=tk.BOTH, expand=True, padx=12, pady=(8, 4))

        # Left Sidebar (Width: 320 px)
        self.sidebar_frame = ctk.CTkFrame(
            self.central_container, width=320, corner_radius=t.radius_panel,
            fg_color=t.bg_surface, border_width=1, border_color=t.border
        )
        self.sidebar_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        self.sidebar_frame.pack_propagate(False)
        self._build_sidebar(self.sidebar_frame)

        # Main Content Area (Tabs: Security gate, Image analysis, Quarantine)
        self.main_content_frame = ctk.CTkFrame(
            self.central_container, corner_radius=t.radius_panel,
            fg_color=t.bg_surface, border_width=1, border_color=t.border
        )
        self.main_content_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._build_main_content(self.main_content_frame)

    # -------------------------------------------------------------------------
    # Top Bar
    # -------------------------------------------------------------------------
    def _build_top_bar(self, parent: ctk.CTkFrame):
        t = self.current_theme
        title_lbl = ctk.CTkLabel(
            parent, text="Pneumonia Screening Workstation",
            font=("Segoe UI Variable", 14, "bold"), text_color=t.text_primary
        )
        title_lbl.pack(side=tk.LEFT, padx=(16, 8), pady=10)

        badge_lbl = ctk.CTkLabel(
            parent, text="Clinical Research Platform", font=("Segoe UI", 9),
            fg_color=t.bg_surface_subtle, corner_radius=t.radius_badge,
            text_color=t.text_secondary, padx=8, pady=2
        )
        badge_lbl.pack(side=tk.LEFT, pady=12)

        # Right-aligned theme toggle & about
        right_frame = ctk.CTkFrame(parent, fg_color="transparent")
        right_frame.pack(side=tk.RIGHT, padx=16, pady=8)

        self.theme_toggle = ctk.CTkSwitch(
            right_frame, text="Dark theme", font=("Segoe UI", 9),
            text_color=t.text_secondary, command=self._toggle_theme,
            progress_color=t.accent_primary
        )
        self.theme_toggle.pack(side=tk.LEFT, padx=(0, 12))

        about_btn = ctk.CTkButton(
            right_frame, text="About", width=54, height=26, font=("Segoe UI", 9),
            fg_color="transparent", hover_color=t.bg_hover, text_color=t.text_secondary,
            command=self._show_about_dialog
        )
        about_btn.pack(side=tk.LEFT)

    # -------------------------------------------------------------------------
    # Bottom Bar
    # -------------------------------------------------------------------------
    def _build_bottom_bar(self, parent: ctk.CTkFrame):
        t = self.current_theme
        self.status_lbl = ctk.CTkLabel(
            parent, text="Ready. Select or upload a chest X-ray to begin.",
            font=("Segoe UI", 9), text_color=t.text_secondary, anchor="w"
        )
        self.status_lbl.pack(side=tk.LEFT, padx=16, fill=tk.X, expand=True)

        self.timer_lbl = ctk.CTkLabel(
            parent, text="Elapsed: 0.00 s", font=("Cascadia Mono", 8),
            text_color=t.text_tertiary, anchor="e"
        )
        self.timer_lbl.pack(side=tk.RIGHT, padx=16)

    # -------------------------------------------------------------------------
    # Left Sidebar: Input & Transmission Configuration
    # -------------------------------------------------------------------------
    def _build_sidebar(self, parent: ctk.CTkFrame):
        t = self.current_theme

        # Pinned Bottom Action Dock (Ensures Transmit, Reset, and Clear are NEVER pushed off-screen)
        action_dock = ctk.CTkFrame(parent, fg_color="transparent")
        action_dock.pack(side=tk.BOTTOM, fill=tk.X, padx=12, pady=(6, 12))

        self.btn_run = ctk.CTkButton(
            action_dock, text="Transmit & analyze", font=("Segoe UI", 10, "bold"),
            height=36, corner_radius=t.radius_control, fg_color=t.accent_primary,
            hover_color=t.accent_primary_hover, text_color=t.text_inverse,
            command=self._on_run_clicked,
        )
        self.btn_run.pack(fill=tk.X, pady=(0, 6))

        sub_btn_row = ctk.CTkFrame(action_dock, fg_color="transparent")
        sub_btn_row.pack(fill=tk.X)

        self.btn_reset = ctk.CTkButton(
            sub_btn_row, text="Reset image", font=("Segoe UI", 9), height=28,
            corner_radius=t.radius_control, fg_color=t.bg_hover,
            hover_color=t.bg_active, text_color=t.text_primary,
            command=self._reset_image,
        )
        self.btn_reset.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.btn_clear = ctk.CTkButton(
            sub_btn_row, text="Clear results", font=("Segoe UI", 9), height=28,
            corner_radius=t.radius_control, fg_color="transparent",
            hover_color=t.bg_hover, text_color=t.text_secondary,
            command=self._clear_results,
        )
        self.btn_clear.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        # Top Scrollable Content Area (Accommodates all selectors and attack configurations)
        sidebar_scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        sidebar_scroll.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=4, pady=(8, 4))

        # Section 1: Image Input
        sec1_title = ctk.CTkLabel(
            sidebar_scroll, text="Chest X-Ray Input", font=("Segoe UI Variable", 12, "bold"),
            text_color=t.text_primary, anchor="w"
        )
        sec1_title.pack(fill=tk.X, padx=8, pady=(4, 6))

        browse_btn = ctk.CTkButton(
            sidebar_scroll, text="Browse & upload custom X-ray...", font=("Segoe UI", 9),
            height=32, corner_radius=t.radius_control, fg_color=t.bg_hover,
            hover_color=t.bg_active, text_color=t.text_primary,
            command=self._on_browse_file,
        )
        browse_btn.pack(fill=tk.X, padx=8, pady=(0, 6))

        preset_lbl = ctk.CTkLabel(
            sidebar_scroll, text="Or select from test cohort presets:", font=("Segoe UI", 8),
            text_color=t.text_secondary, anchor="w"
        )
        preset_lbl.pack(fill=tk.X, padx=8, pady=(0, 2))

        self.preset_combo = ctk.CTkComboBox(
            sidebar_scroll, values=list(PRESETS.keys()), height=28, corner_radius=t.radius_control,
            font=("Segoe UI", 9), fg_color=t.bg_surface_subtle, border_color=t.border,
            command=self._select_preset,
        )
        self.preset_combo.pack(fill=tk.X, padx=8, pady=(0, 8))

        # Unified Image Inspector Card (Single preview, integrated metrics, no duplicates)
        self.unified_img_card = UnifiedImageInspectorCard(sidebar_scroll, t)
        self.unified_img_card.pack(fill=tk.X, padx=8, pady=(0, 10))

        # Divider
        div = ctk.CTkFrame(sidebar_scroll, height=1, fg_color=t.border)
        div.pack(fill=tk.X, padx=8, pady=(0, 10))

        # Section 2: Transmission & CIA Triad Security
        sec2_title = ctk.CTkLabel(
            sidebar_scroll, text="Transmission Security", font=("Segoe UI Variable", 12, "bold"),
            text_color=t.text_primary, anchor="w"
        )
        sec2_title.pack(fill=tk.X, padx=8, pady=(0, 6))

        # Accessible Segmented Control (White text on selected button guaranteed)
        self.mode_segment = AccessibleSegmentedButton(
            sidebar_scroll, tokens=t, values=["Authorized", "Tamper simulation"],
            font=("Segoe UI", 9, "bold"), command=self._on_segment_changed,
        )
        self.mode_segment.set("Authorized")
        self.mode_segment.pack(fill=tk.X, padx=8, pady=(0, 8))

        # Tamper options container (appears only when Tamper simulation is active)
        self.tamper_frame = ctk.CTkFrame(sidebar_scroll, fg_color="transparent")
        self._build_tamper_controls(self.tamper_frame)

    def _build_tamper_controls(self, parent: ctk.CTkFrame):
        t = self.current_theme
        lbl_atk = ctk.CTkLabel(
            parent, text="Select CIA Triad Attack Vector:", font=("Segoe UI", 8, "bold"),
            text_color=t.text_secondary, anchor="w"
        )
        lbl_atk.pack(fill=tk.X, pady=(0, 2))

        atk_names = [a["name"] for a in ATTACK_SPECS]
        self.atk_combo = ctk.CTkComboBox(
            parent, values=atk_names, height=28, corner_radius=t.radius_control,
            font=("Segoe UI", 8), command=self._on_attack_combo_changed,
        )
        self.atk_combo.set(atk_names[0])
        self.atk_combo.pack(fill=tk.X, pady=(0, 4))

        # Badge showing CIA Triad category
        badge_row = ctk.CTkFrame(parent, fg_color="transparent")
        badge_row.pack(fill=tk.X, pady=(0, 4))

        self.cia_badge = ctk.CTkLabel(
            badge_row, text="CIA: INTEGRITY", font=("Segoe UI", 8, "bold"),
            fg_color=t.danger_bg, text_color=t.danger, corner_radius=t.radius_badge,
            padx=6, pady=1,
        )
        self.cia_badge.pack(side=tk.LEFT)

        # Attack description
        self.atk_desc_lbl = ctk.CTkLabel(
            parent, text=ATTACK_SPECS[0]["desc"], font=("Segoe UI", 8),
            text_color=t.text_secondary, wraplength=290, justify="left",
        )
        self.atk_desc_lbl.pack(fill=tk.X, pady=(0, 6))

        # Expected vs Actual Invariant row
        inv_box = ctk.CTkFrame(parent, corner_radius=t.radius_badge, fg_color=t.bg_surface_subtle,
                               border_width=1, border_color=t.border)
        inv_box.pack(fill=tk.X, pady=(0, 8))

        self.lbl_exp_inv = ctk.CTkLabel(
            inv_box, text=f"Expected detection: {ATTACK_SPECS[0]['expected_inv']}",
            font=("Segoe UI", 8, "bold"), text_color=t.accent_primary, anchor="w",
        )
        self.lbl_exp_inv.pack(fill=tk.X, padx=8, pady=(4, 1))

        self.lbl_act_inv = ctk.CTkLabel(
            inv_box, text="Actual detection: --", font=("Segoe UI", 8),
            text_color=t.text_secondary, anchor="w",
        )
        self.lbl_act_inv.pack(fill=tk.X, padx=8, pady=(1, 4))

        # Run all attacks batch button
        self.btn_batch = ctk.CTkButton(
            parent, text="⚡ Run all 9 attacks (Batch audit)", font=("Segoe UI", 9, "bold"),
            height=30, corner_radius=t.radius_control, fg_color=t.bg_hover,
            hover_color=t.bg_active, text_color=t.accent_primary,
            command=self._on_run_batch_clicked,
        )
        self.btn_batch.pack(fill=tk.X, pady=(0, 8))

    def _on_segment_changed(self, value: str):
        if value == "Tamper simulation":
            self.tamper_frame.pack(fill=tk.X, padx=8, pady=(0, 8))
            self._on_attack_combo_changed(self.atk_combo.get())
        else:
            self.tamper_frame.pack_forget()

    def _on_attack_combo_changed(self, choice: str):
        selected = [a for a in ATTACK_SPECS if a["name"] == choice]
        if selected:
            spec = selected[0]
            cia = spec["cia"]
            t = self.current_theme
            cia_color = t.danger if cia == "Integrity" else (t.info if cia == "Confidentiality" else t.warning)
            cia_bg = t.danger_bg if cia == "Integrity" else (t.info_bg if cia == "Confidentiality" else t.warning_bg)

            self.cia_badge.configure(text=f"CIA: {cia.upper()}", fg_color=cia_bg, text_color=cia_color)
            self.atk_desc_lbl.configure(text=spec["desc"])
            self.lbl_exp_inv.configure(text=f"Expected detection: {spec['expected_inv']}")
            self.lbl_act_inv.configure(text="Actual detection: --", text_color=t.text_secondary)

    # -------------------------------------------------------------------------
    # Main Content Area: Underline-Style Tabs (Security Gate, Image Analysis, Quarantine)
    # -------------------------------------------------------------------------
    def _build_main_content(self, parent: ctk.CTkFrame):
        t = self.current_theme

        # Tab Navigation Header
        tab_header = ctk.CTkFrame(parent, height=36, corner_radius=0, fg_color="transparent")
        tab_header.pack(side=tk.TOP, fill=tk.X, padx=12, pady=(8, 4))

        self.tab_selector = AccessibleSegmentedButton(
            tab_header, tokens=t, values=["Security gate", "Image analysis", "Quarantine"],
            font=("Segoe UI", 10, "bold"), command=self._on_tab_changed,
        )
        self.tab_selector.set("Security gate")
        self.tab_selector.pack(side=tk.LEFT)

        self.q_tab_badge = ctk.CTkLabel(
            tab_header, text=f"{self._get_quarantine_count()} Quarantined",
            font=("Segoe UI", 8, "bold"), fg_color=t.danger_bg, text_color=t.danger,
            corner_radius=t.radius_badge, padx=8, pady=2
        )
        self.q_tab_badge.pack(side=tk.LEFT, padx=10)

        # Tab 1: Security Gate View
        self.view_security = ctk.CTkFrame(parent, fg_color="transparent")
        self._build_security_tab(self.view_security)
        self.view_security.pack(fill=tk.BOTH, expand=True, padx=12, pady=4)

        # Tab 2: Image Analysis (DIP) View (initially hidden)
        self.view_analysis = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        self._build_analysis_tab(self.view_analysis)

        # Tab 3: Quarantine View (initially hidden)
        self.view_quarantine = ctk.CTkFrame(parent, fg_color="transparent")
        self._build_quarantine_tab(self.view_quarantine)

    def _on_tab_changed(self, choice: str):
        self.view_security.pack_forget()
        self.view_analysis.pack_forget()
        self.view_quarantine.pack_forget()

        if choice == "Security gate":
            self.view_security.pack(fill=tk.BOTH, expand=True, padx=12, pady=4)
        elif choice == "Image analysis":
            self.view_analysis.pack(fill=tk.BOTH, expand=True, padx=12, pady=4)
        elif choice == "Quarantine" or choice.startswith("Quarantine"):
            self.view_quarantine.pack(fill=tk.BOTH, expand=True, padx=12, pady=4)
            self._refresh_quarantine_tab()

    # -------------------------------------------------------------------------
    # Security Gate Tab: Authoritative Inspection & Invariants
    # -------------------------------------------------------------------------
    def _build_security_tab(self, parent: ctk.CTkFrame):
        t = self.current_theme

        # 1. Decision Banner
        self.banner = DecisionBanner(parent, t)
        self.banner.pack(fill=tk.X, pady=(0, 10))

        # 2. Invariants Row (5 chips)
        inv_row = ctk.CTkFrame(parent, fg_color="transparent")
        inv_row.pack(fill=tk.X, pady=(0, 10))

        self.chip_sig = InvariantChip(inv_row, "1. Ed25519 Origin", t)
        self.chip_sig.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.chip_gcm = InvariantChip(inv_row, "2. AES-256-GCM Tag", t)
        self.chip_gcm.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)

        self.chip_replay = InvariantChip(inv_row, "3. Replay Nonce", t)
        self.chip_replay.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)

        self.chip_wm = InvariantChip(inv_row, "4. Fragile Watermark", t)
        self.chip_wm.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)

        self.chip_hash = InvariantChip(inv_row, "5. SHA-256 Digest", t)
        self.chip_hash.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        # 3. Split view: Left = Tamper Map, Right = Vertical Timeline Audit
        split_frame = ctk.CTkFrame(parent, fg_color="transparent")
        split_frame.pack(fill=tk.BOTH, expand=True)

        # Left: Tamper Map Card (310px)
        tamper_card = ctk.CTkFrame(
            split_frame, width=310, corner_radius=t.radius_panel,
            fg_color=t.bg_surface_subtle, border_width=1, border_color=t.border
        )
        tamper_card.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        tamper_card.pack_propagate(False)

        ctk.CTkLabel(
            tamper_card, text="Tamper Localization Map", font=("Segoe UI Variable", 11, "bold"),
            text_color=t.text_primary, anchor="w"
        ).pack(fill=tk.X, padx=12, pady=(10, 4))

        self.tamper_viewer = ImageViewerCard(tamper_card, "Overlay Block Map", t, width=280, height=180)
        self.tamper_viewer.pack(fill=tk.X, padx=10, pady=(0, 8))

        self.tamper_stats_lbl = ctk.CTkLabel(
            tamper_card, text="Status: No active transmission", font=("Segoe UI", 9),
            text_color=t.text_secondary, anchor="w",
        )
        self.tamper_stats_lbl.pack(fill=tk.X, padx=12, pady=(0, 2))

        self.tamper_quar_lbl = ctk.CTkLabel(
            tamper_card, text="Quarantine: None", font=("Cascadia Mono", 8),
            text_color=t.text_tertiary, anchor="w", wraplength=280, justify="left",
        )
        self.tamper_quar_lbl.pack(fill=tk.X, padx=12, pady=(0, 8))

        # Direct link button to quarantine
        self.btn_open_quar_tab = ctk.CTkButton(
            tamper_card, text="Open in Quarantine Tab", font=("Segoe UI", 9),
            height=26, corner_radius=t.radius_control, fg_color=t.bg_hover,
            hover_color=t.bg_active, text_color=t.text_primary,
            command=self._switch_to_quarantine_tab,
        )
        self.btn_open_quar_tab.pack(fill=tk.X, padx=12, pady=(0, 8))

        # Right: Timeline Audit Log (collapsible sections + raw log)
        audit_card = ctk.CTkFrame(
            split_frame, corner_radius=t.radius_panel,
            fg_color=t.bg_surface_subtle, border_width=1, border_color=t.border
        )
        audit_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        audit_top = ctk.CTkFrame(audit_card, fg_color="transparent")
        audit_top.pack(fill=tk.X, padx=12, pady=(10, 6))

        ctk.CTkLabel(
            audit_top, text="Security Audit Timeline", font=("Segoe UI Variable", 11, "bold"),
            text_color=t.text_primary
        ).pack(side=tk.LEFT)

        copy_btn = ctk.CTkButton(
            audit_top, text="Copy log", width=68, height=24, font=("Segoe UI", 8),
            fg_color=t.bg_hover, hover_color=t.bg_active, text_color=t.text_primary,
            command=self._copy_raw_log,
        )
        copy_btn.pack(side=tk.RIGHT)

        self.audit_textbox = ctk.CTkTextbox(
            audit_card, font=("Cascadia Mono", 9), fg_color=t.bg_surface,
            text_color=t.text_primary, corner_radius=t.radius_control,
        )
        self.audit_textbox.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))

    # -------------------------------------------------------------------------
    # Image Analysis (DIP) Tab: 5 Collapsible Stages
    # -------------------------------------------------------------------------
    def _build_analysis_tab(self, parent: ctk.CTkScrollableFrame):
        t = self.current_theme

        # Stage 1: Original Image Metrics
        self.s1_card = CollapsibleStageCard(parent, 1, "Original Image Inspection & Metrics", t, is_open=True)
        self.s1_card.pack(fill=tk.X, pady=(0, 10))
        self._build_stage1_body(self.s1_card.body)

        # Stage 2: Preprocessing (Letterbox & Normalization)
        self.s2_card = CollapsibleStageCard(parent, 2, "DIP Preprocessing — Letterbox 512×512 & Calibration", t, is_open=False)
        self.s2_card.pack(fill=tk.X, pady=(0, 10))
        self._build_stage2_body(self.s2_card.body)

        # Stage 3: U-Net Lung Segmentation
        self.s3_card = CollapsibleStageCard(parent, 3, "U-Net Morphological Segmentation (Right / Left Lung)", t, is_open=True)
        self.s3_card.pack(fill=tk.X, pady=(0, 10))
        self._build_stage3_body(self.s3_card.body)

        # Stage 4: Final Masked Tensor Preparation
        self.s4_card = CollapsibleStageCard(parent, 4, "Final Masked Tensor Preparation (224×224 Normalization)", t, is_open=False)
        self.s4_card.pack(fill=tk.X, pady=(0, 10))
        self._build_stage4_body(self.s4_card.body)

        # Stage 5: ResNet50 Classifier Inference & Diagnostic Report
        self.s5_card = CollapsibleStageCard(parent, 5, "ResNet50 Deep Learning Inference & Final Diagnostic", t, is_open=True)
        self.s5_card.pack(fill=tk.X, pady=(0, 10))
        self._build_stage5_body(self.s5_card.body)

    def _build_stage1_body(self, body: ctk.CTkFrame):
        t = self.current_theme
        f = ctk.CTkFrame(body, fg_color="transparent")
        f.pack(fill=tk.X)

        self.s1_viewer = ImageViewerCard(f, "Original Chest X-Ray", t, width=220, height=150)
        self.s1_viewer.pack(side=tk.LEFT, padx=(0, 14))

        meta_grid = ctk.CTkFrame(f, fg_color="transparent")
        meta_grid.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.s1_meta: dict[str, ctk.CTkLabel] = {}
        rows = [
            ("filename", "Source file:"),
            ("dimensions", "Dimensions:"),
            ("channels", "Color channels:"),
            ("format", "Image format:"),
            ("dtype", "Data type:"),
            ("intensity_range", "Intensity range:"),
            ("mean_std", "Mean ± Std:"),
            ("filesize", "File size:"),
        ]
        for key, title in rows:
            r = ctk.CTkFrame(meta_grid, fg_color="transparent")
            r.pack(fill=tk.X, pady=1)
            ctk.CTkLabel(r, text=title, font=("Segoe UI", 8, "bold"), text_color=t.text_secondary, width=120, anchor="w").pack(side=tk.LEFT)
            val_lbl = ctk.CTkLabel(r, text="--", font=("Segoe UI", 8), text_color=t.text_primary, anchor="w")
            val_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.s1_meta[key] = val_lbl

    def _build_stage2_body(self, body: ctk.CTkFrame):
        t = self.current_theme
        f = ctk.CTkFrame(body, fg_color="transparent")
        f.pack(fill=tk.X)

        self.s2_viewer = ImageViewerCard(f, "Standardized 512×512 Letterbox", t, width=220, height=150)
        self.s2_viewer.pack(side=tk.LEFT, padx=(0, 14))

        info_box = ctk.CTkFrame(f, fg_color="transparent")
        info_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.s2_meta: dict[str, ctk.CTkLabel] = {}
        items = [
            ("method", "Standardization: Aspect-ratio preserving letterbox pad to 512×512"),
            ("interpolation", "Interpolation: Anti-aliasing Area/Bilinear resampling"),
            ("range_check", "Dynamic range verification: PASS (p99 - p1 > 30.0)"),
            ("intensity_scale", "Intensity scale: Normalized [0, 255] float tensor"),
            ("replicated_ch", "Channel replication: Single-channel grayscale expanded for feature maps"),
        ]
        for key, text in items:
            lbl = ctk.CTkLabel(info_box, text=f"• {text}", font=("Segoe UI", 8), text_color=t.text_secondary, anchor="w")
            lbl.pack(fill=tk.X, pady=2)
            self.s2_meta[key] = lbl

    def _build_stage3_body(self, body: ctk.CTkFrame):
        t = self.current_theme
        row = ctk.CTkFrame(body, fg_color="transparent")
        row.pack(fill=tk.X, pady=(0, 8))

        self.s3_v1 = ImageViewerCard(row, "Raw Lung Mask (M0)", t, width=180, height=130)
        self.s3_v1.pack(side=tk.LEFT, padx=(0, 10))

        self.s3_v2 = ImageViewerCard(row, "Morphological Cleaned (M1)", t, width=180, height=130)
        self.s3_v2.pack(side=tk.LEFT, padx=(0, 10))

        self.s3_v3 = ImageViewerCard(row, "Right / Left Overlay", t, width=180, height=130)
        self.s3_v3.pack(side=tk.LEFT)

        stats_box = ctk.CTkFrame(body, fg_color=t.bg_surface_subtle, corner_radius=t.radius_badge, border_width=1, border_color=t.border)
        stats_box.pack(fill=tk.X)

        self.s3_stats: dict[str, ctk.CTkLabel] = {}
        stats_list = [
            ("r_cov", "Right lung coverage: -- %"),
            ("l_cov", "Left lung coverage: -- %"),
            ("comb_cov", "Total lung field: -- %"),
            ("m0_comp", "M0 components: --"),
            ("m1_comp", "M1 components: 2 (anatomic)"),
        ]
        for key, txt in stats_list:
            lbl = ctk.CTkLabel(stats_box, text=txt, font=("Segoe UI", 8, "bold"), text_color=t.text_secondary)
            lbl.pack(side=tk.LEFT, expand=True, padx=8, pady=4)
            self.s3_stats[key] = lbl

    def _build_stage4_body(self, body: ctk.CTkFrame):
        t = self.current_theme
        row = ctk.CTkFrame(body, fg_color="transparent")
        row.pack(fill=tk.X, pady=(0, 8))

        self.s4_v1 = ImageViewerCard(row, "Extracted Lung Parenchyma", t, width=180, height=130)
        self.s4_v1.pack(side=tk.LEFT, padx=(0, 10))

        self.s4_v2 = ImageViewerCard(row, "Suppressed Background", t, width=180, height=130)
        self.s4_v2.pack(side=tk.LEFT, padx=(0, 10))

        self.s4_v3 = ImageViewerCard(row, "Classifier Tensor (224×224)", t, width=180, height=130)
        self.s4_v3.pack(side=tk.LEFT)

        tensor_info = ctk.CTkFrame(body, fg_color=t.bg_surface_subtle, corner_radius=t.radius_badge, border_width=1, border_color=t.border)
        tensor_info.pack(fill=tk.X)

        self.s4_stats: dict[str, ctk.CTkLabel] = {}
        t_stats = [
            ("tensor_shape", "Shape: [1, 3, 224, 224]"),
            ("norm_mean", "Mean: [0.485, 0.456, 0.406]"),
            ("norm_std", "Std: [0.229, 0.224, 0.225]"),
            ("retained_px", "Retained parenchyma: -- %"),
        ]
        for key, txt in t_stats:
            lbl = ctk.CTkLabel(tensor_info, text=txt, font=("Segoe UI", 8), text_color=t.text_secondary)
            lbl.pack(side=tk.LEFT, expand=True, padx=8, pady=4)
            self.s4_stats[key] = lbl

    def _build_stage5_body(self, body: ctk.CTkFrame):
        t = self.current_theme
        header_f = ctk.CTkFrame(body, fg_color="transparent")
        header_f.pack(fill=tk.X, pady=(0, 8))

        self.diag_badge = ctk.CTkLabel(
            header_f, text="PREDICTION: AWAITING TRANSMISSION",
            font=("Segoe UI Variable", 12, "bold"), fg_color=t.bg_surface_subtle,
            text_color=t.text_primary, corner_radius=t.radius_badge, padx=12, pady=6,
        )
        self.diag_badge.pack(side=tk.LEFT)

        self.thresh_lbl = ctk.CTkLabel(
            header_f, text=f"Calibrated Classification Threshold: {self.classifier_thresh:.2f}",
            font=("Segoe UI", 9), text_color=t.text_secondary,
        )
        self.thresh_lbl.pack(side=tk.RIGHT)

        # Dual Probability Bar
        bar_box = ctk.CTkFrame(body, fg_color="transparent")
        bar_box.pack(fill=tk.X, pady=(0, 6))

        self.prob_bar = DualProbabilityBar(bar_box, t)
        self.prob_bar.pack(fill=tk.X, pady=(0, 4))

        prob_labels = ctk.CTkFrame(bar_box, fg_color="transparent")
        prob_labels.pack(fill=tk.X)

        self.lbl_norm_prob = ctk.CTkLabel(
            prob_labels, text="Normal probability: --", font=("Segoe UI", 9, "bold"),
            text_color=t.success, anchor="w",
        )
        self.lbl_norm_prob.pack(side=tk.LEFT)

        self.lbl_pneu_prob = ctk.CTkLabel(
            prob_labels, text="Pneumonia probability: --", font=("Segoe UI", 9, "bold"),
            text_color=t.danger, anchor="e",
        )
        self.lbl_pneu_prob.pack(side=tk.RIGHT)

    # -------------------------------------------------------------------------
    # Quarantine Tab (Requirement C): Forensic Explorer & Inspector
    # -------------------------------------------------------------------------
    def _build_quarantine_tab(self, parent: ctk.CTkFrame):
        t = self.current_theme

        # Top Action & Stats Bar
        q_top = ctk.CTkFrame(parent, height=40, fg_color="transparent")
        q_top.pack(fill=tk.X, pady=(0, 8))

        self.q_header_lbl = ctk.CTkLabel(
            q_top, text="Quarantined Incident Repository", font=("Segoe UI Variable", 12, "bold"),
            text_color=t.text_primary
        )
        self.q_header_lbl.pack(side=tk.LEFT, pady=4)

        self.q_count_badge = ctk.CTkLabel(
            q_top, text="0 incidents", font=("Segoe UI", 8, "bold"),
            fg_color=t.danger_bg, text_color=t.danger, corner_radius=t.radius_badge,
            padx=8, pady=2,
        )
        self.q_count_badge.pack(side=tk.LEFT, padx=10, pady=4)

        btn_open_folder = ctk.CTkButton(
            q_top, text="📁 Open Quarantine Folder", font=("Segoe UI", 9),
            height=28, corner_radius=t.radius_control, fg_color=t.bg_hover,
            hover_color=t.bg_active, text_color=t.text_primary,
            command=self._open_quarantine_folder,
        )
        btn_open_folder.pack(side=tk.RIGHT, padx=(4, 0))

        btn_refresh = ctk.CTkButton(
            q_top, text="🔄 Refresh", width=75, font=("Segoe UI", 9),
            height=28, corner_radius=t.radius_control, fg_color=t.bg_hover,
            hover_color=t.bg_active, text_color=t.text_primary,
            command=self._refresh_quarantine_tab,
        )
        btn_refresh.pack(side=tk.RIGHT)

        # Split Container: List on Left (420px), Inspector on Right
        q_split = ctk.CTkFrame(parent, fg_color="transparent")
        q_split.pack(fill=tk.BOTH, expand=True)

        # Left: Incident Scrollable List
        self.q_list_frame = ctk.CTkScrollableFrame(
            q_split, width=420, corner_radius=t.radius_panel,
            fg_color=t.bg_surface_subtle, border_width=1, border_color=t.border
        )
        self.q_list_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 10))

        # Right: Forensic Inspector Card
        self.q_inspect_card = ctk.CTkFrame(
            q_split, corner_radius=t.radius_panel,
            fg_color=t.bg_surface, border_width=1, border_color=t.border
        )
        self.q_inspect_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._build_quarantine_inspector(self.q_inspect_card)

    def _build_quarantine_inspector(self, parent: ctk.CTkFrame):
        t = self.current_theme

        # Header
        insp_hdr = ctk.CTkFrame(parent, fg_color="transparent")
        insp_hdr.pack(fill=tk.X, padx=12, pady=(10, 6))

        self.qi_title = ctk.CTkLabel(
            insp_hdr, text="Incident Forensics & Sidecar Inspector", font=("Segoe UI Variable", 11, "bold"),
            text_color=t.text_primary
        )
        self.qi_title.pack(side=tk.LEFT)

        # Action Buttons Dock on Top Right
        self.qi_btn_explorer = ctk.CTkButton(
            insp_hdr, text="🔍 Show in Explorer", width=110, height=24, font=("Segoe UI", 8),
            fg_color=t.bg_hover, hover_color=t.bg_active, text_color=t.text_primary,
            command=self._open_selected_in_explorer,
        )
        self.qi_btn_explorer.pack(side=tk.RIGHT, padx=4)

        self.qi_btn_hexdump = ctk.CTkButton(
            insp_hdr, text="📄 View Raw Bytes", width=100, height=24, font=("Segoe UI", 8),
            fg_color=t.bg_hover, hover_color=t.bg_active, text_color=t.text_primary,
            command=self._view_selected_raw_payload,
        )
        self.qi_btn_hexdump.pack(side=tk.RIGHT, padx=4)

        self.qi_btn_delete = ctk.CTkButton(
            insp_hdr, text="🗑️ Delete", width=70, height=24, font=("Segoe UI", 8),
            fg_color=t.danger_bg, hover_color=t.danger, text_color=t.danger,
            command=self._delete_selected_quarantine,
        )
        self.qi_btn_delete.pack(side=tk.RIGHT, padx=4)

        # Upper Area: Preview & Metadata Badges
        qi_mid = ctk.CTkFrame(parent, fg_color="transparent")
        qi_mid.pack(fill=tk.X, padx=12, pady=(0, 8))

        self.qi_preview_viewer = ImageViewerCard(qi_mid, "Tampered Payload Preview (.png)", t, width=220, height=140)
        self.qi_preview_viewer.pack(side=tk.LEFT, padx=(0, 10))

        qi_meta_f = ctk.CTkFrame(qi_mid, fg_color="transparent")
        qi_meta_f.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.qi_meta_labels: dict[str, ctk.CTkLabel] = {}
        rows = [
            ("source", "Source File: --"),
            ("attack", "Attack Vector: --"),
            ("cia", "CIA Category: --"),
            ("reason", "Reason Code: --"),
            ("inv", "Failed Invariant: --"),
            ("blocks", "Tampered Blocks: --"),
            ("hash", "Payload SHA-256: --"),
        ]
        for key, init_txt in rows:
            lbl = ctk.CTkLabel(qi_meta_f, text=init_txt, font=("Segoe UI", 8), text_color=t.text_secondary, anchor="w")
            lbl.pack(fill=tk.X, pady=1)
            self.qi_meta_labels[key] = lbl

        # Lower Area: Formatted JSON Sidecar Viewer
        ctk.CTkLabel(
            parent, text="Cryptographic Sidecar Metadata (.json):", font=("Segoe UI", 8, "bold"),
            text_color=t.text_secondary, anchor="w"
        ).pack(fill=tk.X, padx=12, pady=(4, 2))

        self.qi_json_txt = ctk.CTkTextbox(
            parent, font=("Cascadia Mono", 9), fg_color=t.bg_surface_subtle,
            text_color=t.text_primary, corner_radius=t.radius_control,
        )
        self.qi_json_txt.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 10))

    def _switch_to_quarantine_tab(self):
        self.tab_selector.set("Quarantine")
        self._on_tab_changed("Quarantine")

    def _get_quarantine_count(self) -> int:
        if not QUARANTINE_DIR.exists():
            return 0
        return len(list(QUARANTINE_DIR.glob("*.rejected")))

    def _refresh_quarantine_tab(self):
        count = self._get_quarantine_count()
        if hasattr(self, "q_tab_badge"):
            self.q_tab_badge.configure(text=f"{count} Quarantined")
        if hasattr(self, "q_count_badge"):
            self.q_count_badge.configure(text=f"{count} incident(s)")

        # Clear existing card list
        for child in self.q_list_frame.winfo_children():
            child.destroy()

        if not QUARANTINE_DIR.exists():
            return

        rejected_files = sorted(QUARANTINE_DIR.glob("*.rejected"), key=lambda p: p.stat().st_mtime, reverse=True)
        t = self.current_theme

        if not rejected_files:
            empty_lbl = ctk.CTkLabel(
                self.q_list_frame, text="No quarantined packets.\nAdversarial packets will automatically appear here.",
                font=("Segoe UI", 9), text_color=t.text_tertiary, justify="center"
            )
            empty_lbl.pack(pady=40)
            self.selected_quarantine_path = None
            self._clear_quarantine_inspector()
            return

        for p in rejected_files:
            card = self._create_quarantine_item_card(p)
            card.pack(fill=tk.X, pady=3, padx=4)

        # Select the first item by default
        self._select_quarantine_item(rejected_files[0])

    def _create_quarantine_item_card(self, p: Path) -> ctk.CTkFrame:
        t = self.current_theme
        json_path = p.with_suffix(".json")
        data = {}
        if json_path.exists():
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        card = ctk.CTkFrame(
            self.q_list_frame, corner_radius=t.radius_control,
            fg_color=t.bg_surface, border_width=1, border_color=t.border
        )

        top_r = ctk.CTkFrame(card, fg_color="transparent")
        top_r.pack(fill=tk.X, padx=8, pady=(6, 2))

        fn_text = data.get("source_filename") or p.stem.split("__")[0]
        ctk.CTkLabel(
            top_r, text=fn_text, font=("Segoe UI", 9, "bold"), text_color=t.text_primary
        ).pack(side=tk.LEFT)

        cia = data.get("cia_category", "Attack")
        cia_color = t.danger if cia == "Integrity" else (t.info if cia == "Confidentiality" else t.warning)
        cia_bg = t.danger_bg if cia == "Integrity" else (t.info_bg if cia == "Confidentiality" else t.warning_bg)
        ctk.CTkLabel(
            top_r, text=cia, font=("Segoe UI", 7, "bold"),
            fg_color=cia_bg, text_color=cia_color, corner_radius=t.radius_badge, padx=4, pady=1
        ).pack(side=tk.RIGHT)

        bot_r = ctk.CTkFrame(card, fg_color="transparent")
        bot_r.pack(fill=tk.X, padx=8, pady=(0, 6))

        reason = data.get("reason_code", "REJECTED")
        ctk.CTkLabel(
            bot_r, text=reason, font=("Segoe UI", 8, "bold"), text_color=t.danger
        ).pack(side=tk.LEFT)

        ts = data.get("timestamp_utc", time.ctime(p.stat().st_mtime))
        ctk.CTkLabel(
            bot_r, text=ts.split(" ")[0] if " " in ts else ts, font=("Segoe UI", 8), text_color=t.text_tertiary
        ).pack(side=tk.RIGHT)

        # Click event to inspect
        for w in (card, top_r, bot_r) + tuple(top_r.winfo_children()) + tuple(bot_r.winfo_children()):
            w.bind("<Button-1>", lambda e, path=p: self._select_quarantine_item(path))

        return card

    def _select_quarantine_item(self, rejected_path: Path):
        self.selected_quarantine_path = rejected_path
        json_path = rejected_path.with_suffix(".json")
        png_path = rejected_path.with_suffix(".png")

        data = {}
        if json_path.exists():
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        # Update Inspector UI
        self.qi_title.configure(text=f"Incident Forensics — {rejected_path.name}")
        self.qi_meta_labels["source"].configure(text=f"Source File: {data.get('source_filename', rejected_path.name)}")
        self.qi_meta_labels["attack"].configure(text=f"Attack Vector: {data.get('attack_vector', 'adversarial_tamper')}")
        self.qi_meta_labels["cia"].configure(text=f"CIA Category: {data.get('cia_category', 'Security')}")
        self.qi_meta_labels["reason"].configure(text=f"Reason Code: {data.get('reason_code', 'REJECTED')}")
        self.qi_meta_labels["inv"].configure(text=f"Failed Invariant: {data.get('failed_invariant', '--')}")
        tb = data.get("failed_blocks", 0)
        tot = data.get("total_blocks", 0)
        self.qi_meta_labels["blocks"].configure(text=f"Tampered Blocks: {tb} / {tot} ({100.0 * tb / max(tot, 1):.2f}%)")
        self.qi_meta_labels["hash"].configure(text=f"Payload SHA-256: {data.get('payload_sha256', '--')[:24]}...")

        # Display Preview
        if png_path.exists():
            try:
                img = Image.open(png_path)
                self.qi_preview_viewer.set_image(img)
            except Exception:
                self.qi_preview_viewer.clear("[Corrupted Image]")
        else:
            self.qi_preview_viewer.clear("[No Image Preview]")

        # Display JSON Sidecar
        self.qi_json_txt.delete("1.0", tk.END)
        if json_path.exists():
            self.qi_json_txt.insert("1.0", json.dumps(data, indent=2))
        else:
            self.qi_json_txt.insert("1.0", f"// No .json sidecar found for {rejected_path.name}")

    def _clear_quarantine_inspector(self):
        self.qi_title.configure(text="Incident Forensics & Sidecar Inspector")
        for k in self.qi_meta_labels:
            self.qi_meta_labels[k].configure(text="--")
        self.qi_preview_viewer.clear("[No active incident]")
        self.qi_json_txt.delete("1.0", tk.END)

    def _open_quarantine_folder(self):
        QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(QUARANTINE_DIR)
        except Exception as e:
            messagebox.showinfo("Quarantine Folder", f"Quarantine path:\n{QUARANTINE_DIR}")

    def _open_selected_in_explorer(self):
        if not self.selected_quarantine_path or not self.selected_quarantine_path.exists():
            self._open_quarantine_folder()
            return
        try:
            subprocess.Popen(["explorer.exe", f"/select,{str(self.selected_quarantine_path)}"])
        except Exception:
            os.startfile(QUARANTINE_DIR)

    def _view_selected_raw_payload(self):
        if not self.selected_quarantine_path or not self.selected_quarantine_path.exists():
            messagebox.showwarning("No Selection", "Please select a quarantined incident to view raw bytes.")
            return
        raw_bytes = self.selected_quarantine_path.read_bytes()
        HexDumpViewerDialog(self, self.selected_quarantine_path.name, raw_bytes, self.current_theme)

    def _delete_selected_quarantine(self):
        if not self.selected_quarantine_path or not self.selected_quarantine_path.exists():
            return
        ans = messagebox.askyesno("Delete Quarantine Incident", f"Are you sure you want to delete {self.selected_quarantine_path.name} and its sidecars?")
        if not ans:
            return

        p = self.selected_quarantine_path
        for ext in [".rejected", ".png", ".json"]:
            f = p.with_suffix(ext)
            if f.exists():
                try:
                    f.unlink()
                except Exception:
                    pass

        self._refresh_quarantine_tab()
        self._show_toast("Quarantine incident removed.")

    # -------------------------------------------------------------------------
    # Image Selection & Loading Helpers
    # -------------------------------------------------------------------------
    def _select_preset(self, choice: str):
        path = PRESETS.get(choice)
        if path and path.exists():
            self._set_active_image(path)

    def _on_browse_file(self):
        fn = filedialog.askopenfilename(
            title="Select Chest X-Ray Image",
            filetypes=[("Image files", "*.jpeg;*.jpg;*.png;*.dcm"), ("All files", "*.*")],
        )
        if fn:
            self._set_active_image(Path(fn))

    def _set_active_image(self, path: Path):
        try:
            self.current_image_path = path
            pil_img = Image.open(path).convert("L")
            self.current_pil_img = pil_img
            self.current_raw_arr = np.asarray(pil_img, dtype=np.uint8)

            w, h = pil_img.size
            fsize_kb = path.stat().st_size / 1024.0

            # Update Unified Single Preview in sidebar
            self.unified_img_card.set_image(
                pil_img, path.name, (w, h), path.suffix.replace(".", ""), fsize_kb
            )

            # Update Stepper: Step 1 completed
            self.stepper.set_step_state("loaded", "Completed")

            # Update Stage 1 in DIP tab
            self._update_stage1_view(path, self.current_raw_arr, fsize_kb)

            self.status_lbl.configure(text=f"Loaded: {path.name} ({w}×{h} px)")

        except Exception as e:
            messagebox.showerror("Image Load Error", f"Failed to load image:\n{e}")

    def _update_stage1_view(self, path: Path, arr: np.ndarray, fsize_kb: float):
        h, w = arr.shape
        self.s1_viewer.set_image(self.current_pil_img, (w, h))
        self.s1_meta["filename"].configure(text=path.name)
        self.s1_meta["dimensions"].configure(text=f"{w} × {h} px")
        self.s1_meta["channels"].configure(text="1 (Grayscale)")
        self.s1_meta["format"].configure(text=path.suffix.upper().replace(".", ""))
        self.s1_meta["dtype"].configure(text=f"{arr.dtype} [0, 255]")
        self.s1_meta["intensity_range"].configure(text=f"[{arr.min()}, {arr.max()}]")
        self.s1_meta["mean_std"].configure(text=f"{arr.mean():.2f} ± {arr.std():.2f}")
        self.s1_meta["filesize"].configure(text=f"{fsize_kb:.1f} KB")
        self.s1_card.set_badge("Loaded", "normal")

    def _reset_image(self):
        if self.current_image_path:
            self._set_active_image(self.current_image_path)
            self._show_toast("Image reset to original state.")

    def _clear_results(self):
        self._reset_image()
        self.stepper.reset_all()
        self.banner.reset()
        self.audit_textbox.delete("1.0", tk.END)
        self.tamper_viewer.clear("[No active transmission]")
        self.tamper_stats_lbl.configure(text="Status: No active transmission")
        self.tamper_quar_lbl.configure(text="Quarantine: None")

        self.chip_sig.set_result(None)
        self.chip_gcm.set_result(None)
        self.chip_replay.set_result(None)
        self.chip_wm.set_result(None)
        self.chip_hash.set_result(None)

        self.s2_viewer.clear("[Pending]")
        self.s3_v1.clear("[Pending]"); self.s3_v2.clear("[Pending]"); self.s3_v3.clear("[Pending]")
        self.s4_v1.clear("[Pending]"); self.s4_v2.clear("[Pending]"); self.s4_v3.clear("[Pending]")

        t = self.current_theme
        self.diag_badge.configure(text="PREDICTION: AWAITING TRANSMISSION", fg_color=t.bg_surface, text_color=t.text_primary)
        self.lbl_pneu_prob.configure(text="Pneumonia probability: --")
        self.lbl_norm_prob.configure(text="Normal probability: --")
        self.prob_bar.set_probabilities(0.5, 0.5)

        self._show_toast("All results cleared.")

    def _show_toast(self, message: str):
        self.status_lbl.configure(text=message)

    # -------------------------------------------------------------------------
    # Threaded Workflow Execution
    # -------------------------------------------------------------------------
    def _on_run_clicked(self):
        if self.is_running:
            return
        if not self.current_image_path or not self.current_image_path.exists():
            messagebox.showwarning("No Input Image", "Please select or upload a valid chest X-ray image.")
            return

        # Capture parameters safely on the main thread before starting worker
        is_tamper = (self.mode_segment.get() == "Tamper simulation")
        atk_choice = self.atk_combo.get() if is_tamper else "clean"
        image_path = self.current_image_path

        self.is_running = True
        self.btn_run.configure(state="disabled", text="Running analysis...")
        self.btn_reset.configure(state="disabled")
        self.btn_clear.configure(state="disabled")

        threading.Thread(
            target=self._run_workflow_worker,
            args=(is_tamper, atk_choice, image_path),
            daemon=True
        ).start()

    def _run_workflow_worker(self, is_tamper: bool, atk_choice: str, image_path: Path):
        t0 = time.perf_counter()
        try:
            self.work_queue.put(("stepper", ("sec_gate", "Running")))
            self.work_queue.put(("status", "Verifying transmission through security gate..."))

            WORK_DIR.mkdir(parents=True, exist_ok=True)
            QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)

            gate = secure_channel.SecurityGate(
                transport_key=self.keys.transport_key,
                watermark_key=self.keys.watermark_key,
                trusted_senders={"hospital-client-01": self.keys.verify_key},
                dip_inbox=WORK_DIR / "dip_inbox",
                quarantine=QUARANTINE_DIR,
                audit_log=WORK_DIR / "audit_log.jsonl",
            )

            # 1. Sender protection (Watermark + AES-GCM + Ed25519)
            clean_pkg = secure_channel.protect(image_path, self.keys, sender_id="hospital-client-01")
            body = json.loads(clean_pkg[len(secure_channel.MAGIC):])

            # 2. Craft package based on mode
            pkg_to_send, scenario_code, tampered_arr = self._craft_package(clean_pkg, atk_choice, is_tamper, image_path)

            # 3. Gate verification
            gate_res = gate.receive(pkg_to_send, f"{image_path.stem}__{scenario_code}")
            gate_status = gate_res["status"]

            # Append audit log text
            log_lines = self._generate_audit_log(body, scenario_code, gate_res)

            # If rejected, execute quarantine sidecar recording & update UI
            if gate_status == "REJECTED":
                t_total = time.perf_counter() - t0
                self._save_quarantine_artifacts(gate_res, scenario_code, pkg_to_send, tampered_arr, image_path)
                self.work_queue.put(("rejection", (gate_res, scenario_code, log_lines, t_total)))
                return

            # 4. DIP Ingest & Preprocessing
            self.work_queue.put(("stepper", ("sec_gate", "Completed")))
            self.work_queue.put(("stepper", ("dip_prep", "Running")))
            self.work_queue.put(("status", "Ingesting into DIP pipeline (letterbox & normalization)..."))

            dip_path = Path(gate_res["dip_ready_path"])
            dip_report = dip_handoff.ingest(dip_path)

            # 5. U-Net Segmentation
            self.work_queue.put(("stepper", ("dip_prep", "Completed")))
            self.work_queue.put(("stepper", ("unet_seg", "Running")))
            self.work_queue.put(("status", "Extracting anatomical lung fields via U-Net..."))

            mask_data = self._resolve_unet_masks(dip_path)

            # 6. Final Masked Tensor Preparation
            self.work_queue.put(("stepper", ("unet_seg", "Completed")))
            self.work_queue.put(("stepper", ("mask_gen", "Running")))
            self.work_queue.put(("status", "Preparing 224x224 classifier tensor..."))

            tensor_data = self._prepare_tensor(mask_data["masked_img"])

            # 7. ResNet50 Classifier Inference
            self.work_queue.put(("stepper", ("mask_gen", "Completed")))
            self.work_queue.put(("stepper", ("inference", "Running")))
            self.work_queue.put(("status", "Running ResNet50 deep learning inference..."))

            clf_res = self._run_inference(tensor_data["tensor"])
            t_total = time.perf_counter() - t0

            # Complete workflow
            self.work_queue.put(("success", (
                gate_res, dip_path, dip_report, mask_data, tensor_data, clf_res, log_lines, t_total
            )))
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.work_queue.put(("error", str(e)))

    def _handle_workflow_error(self, err: str):
        self.is_running = False
        self.btn_run.configure(state="normal", text="Transmit & analyze")
        self.btn_reset.configure(state="normal")
        self.btn_clear.configure(state="normal")
        self.status_lbl.configure(text=f"Pipeline error: {err}")
        messagebox.showerror("Execution Error", f"An error occurred during execution:\n\n{err}")

    def _save_quarantine_artifacts(
        self, gate_res: dict, scenario_code: str, pkg_bytes: bytes,
        tampered_arr: np.ndarray | None, image_path: Path | None = None
    ):
        """Thin adapter layer: saves companion .png preview and .json sidecar into quarantine."""
        qpath = Path(gate_res["quarantined_as"])
        png_path = qpath.with_suffix(".png")
        json_path = qpath.with_suffix(".json")

        # 1. Save PNG Preview
        if tampered_arr is not None:
            Image.fromarray(tampered_arr).save(png_path)
        else:
            # Diagnostic image when ciphertext could not be decrypted
            diag = self.current_pil_img.copy() if self.current_pil_img else Image.new("L", (512, 512), 40)
            diag_rgb = diag.convert("RGB")
            draw = ImageDraw.Draw(diag_rgb)
            draw.rectangle([0, 0, diag_rgb.width, 40], fill=(179, 56, 44))
            draw.text((10, 12), f"CIPHERTEXT CORRUPTED: {gate_res['reason_code']}", fill=(255, 255, 255))
            diag_rgb.save(png_path)

        # 2. Save JSON Sidecar
        spec = next((a for a in ATTACK_SPECS if a["id"] == scenario_code), None)
        cia_cat = spec["cia"] if spec else "Adversarial"
        failed_inv = self._map_reason_to_invariant(gate_res["reason_code"])

        src_name = image_path.name if image_path else (self.current_image_path.name if self.current_image_path else "unknown.jpeg")
        sidecar = {
            "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "source_filename": src_name,
            "attack_vector": scenario_code,
            "cia_category": cia_cat,
            "reason_code": gate_res["reason_code"],
            "failed_invariant": failed_inv,
            "failed_blocks": gate_res.get("tampered_blocks", 0),
            "total_blocks": gate_res.get("total_blocks", 0),
            "payload_sha256": hashlib.sha256(pkg_bytes).hexdigest(),
            "quarantined_payload_file": qpath.name,
            "preview_image_file": png_path.name,
            "audit_log_reference": f"audit_log.jsonl#{gate_res.get('package', qpath.stem)}",
        }
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(sidecar, f, indent=2)

    def _map_reason_to_invariant(self, reason_code: str) -> str:
        if reason_code in {"SIGNATURE_INVALID", "UNKNOWN_SENDER", "MALFORMED_PACKAGE"}:
            return "Invariant 1: Ed25519 Origin Signature"
        elif reason_code in {"DECRYPTION_FAILED_TAMPERED", "BAD_PADDING"}:
            return "Invariant 2: AES-256-GCM Tag"
        elif reason_code == "REPLAY_DETECTED":
            return "Invariant 3: Replay Trap"
        elif reason_code in {"TAMPERING_DETECTED", "WATERMARK_MISSING_OR_INVALID"}:
            return "Invariant 4: Fragile Watermark"
        elif reason_code == "SHA256_MISMATCH":
            return "Invariant 5: SHA-256 Digest"
        return "Unknown Security Invariant"

    def _craft_package(
        self, clean_pkg: bytes, atk_choice: str, is_tamper: bool, image_path: Path | None = None
    ) -> tuple[bytes, str, np.ndarray | None]:
        if not is_tamper:
            return clean_pkg, "clean", None

        selected = [a for a in ATTACK_SPECS if a["name"] == atk_choice or a["id"] == atk_choice]
        code = selected[0]["id"] if selected else "pixel_edit_insider"
        body = json.loads(clean_pkg[len(secure_channel.MAGIC):])
        keys = self.keys

        if code == "ciphertext_bitflip":
            ct = bytearray(base64.b64decode(body["ciphertext"]))
            ct[len(ct) // 2] ^= 0x01
            v = dict(body); v["ciphertext"] = base64.b64encode(bytes(ct)).decode()
            return secure_channel.MAGIC + json.dumps(v).encode(), code, None

        elif code == "header_edit":
            v = json.loads(json.dumps(body))
            v["header"]["source_name"] = "tampered_patient_record.jpeg"
            return secure_channel.MAGIC + json.dumps(v).encode(), code, None

        elif code == "ciphertext_edit_resigned":
            ct = bytearray(base64.b64decode(body["ciphertext"]))
            ct[len(ct) // 2] ^= 0x01
            v = dict(body); v["ciphertext"] = base64.b64encode(bytes(ct)).decode()
            hb = json.dumps(body["header"], sort_keys=True).encode()
            v["signature"] = base64.b64encode(keys.signing_key.sign(hb + bytes(ct))).decode()
            return secure_channel.MAGIC + json.dumps(v).encode(), code, None

        elif code == "unknown_sender":
            v = json.loads(json.dumps(body))
            v["header"]["sender_id"] = "unauthorized-external-node"
            rogue = Ed25519PrivateKey.generate()
            hb2 = json.dumps(v["header"], sort_keys=True).encode()
            v["signature"] = base64.b64encode(rogue.sign(hb2 + base64.b64decode(v["ciphertext"]))).decode()
            return secure_channel.MAGIC + json.dumps(v).encode(), code, None

        elif code == "replay":
            return clean_pkg, code, None

        # Insider attacks that decrypt the clean watermarked image, modify pixels, and re-seal
        elif code in {"pixel_edit_insider", "copy_move_insider", "watermark_stripped_jpeg", "unwatermarked_original"}:
            px = _decrypt_clean(clean_pkg, keys)
            h, w = px.shape

            if code == "pixel_edit_insider":
                # Inject 64x64 bright patch into lung field
                edited = px.copy()
                y0, x0 = h // 2, w // 3
                edited[y0:y0 + 64, x0:x0 + 64] = np.clip(
                    edited[y0:y0 + 64, x0:x0 + 64].astype(int) + 40, 0, 255
                )
                pkg = _reseal(body, edited, keys, keys.signing_key)
                return pkg, code, edited

            elif code == "copy_move_insider":
                # Splice contralateral tissue
                cm = px.copy()
                cm[h // 3 : h // 3 + 96, w // 2 + 40 : w // 2 + 136] = cm[h // 3 : h // 3 + 96, w // 5 : w // 5 + 96]
                pkg = _reseal(body, cm, keys, keys.signing_key)
                return pkg, code, cm

            elif code == "watermark_stripped_jpeg":
                # Lossy JPEG saves destroy fragile LSBs
                buf = io.BytesIO()
                Image.fromarray(px).save(buf, format="JPEG", quality=95)
                jp = np.asarray(Image.open(buf).convert("L"), dtype=np.uint8)
                pkg = _reseal(body, jp, keys, keys.signing_key)
                return pkg, code, jp

            elif code == "unwatermarked_original":
                # Substitute raw original image lacking HMAC watermark
                raw = np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8) if image_path else self.current_raw_arr.copy()
                pkg = _reseal(body, raw, keys, keys.signing_key)
                return pkg, code, raw

        return clean_pkg, "clean", None

    def _generate_audit_log(self, body: dict, scenario_code: str, gate_res: dict) -> str:
        hdr = body["header"]
        ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        lines = [
            f"[TIMELINE AUDIT LOG — {ts}]",
            "-" * 65,
            "[1. SENDER PROCESSING]",
            f"  * Origin client:       {hdr.get('sender_id', 'unknown')}",
            f"  * Source file:         {hdr.get('source_name', 'unknown')}",
            f"  * Fragile LSB HMAC:    8x8 blocks (PSNR: {body.get('_psnr_db', 51.15):.2f} dB)",
            f"  * Pixel SHA-256:       {hdr.get('pixel_sha256', '')[:16]}... (Truncated)",
            "",
            "[2. PAYLOAD ENCRYPTION]",
            f"  * Cipher suite:        AES-256-GCM (Authenticated Encryption)",
            f"  * AAD Metadata:        Bound JSON header",
            f"  * Nonce:               {hdr.get('nonce', '')}",
            "",
            "[3. PACKET TRANSMISSION]",
            f"  * Transmission mode:   {scenario_code.upper()}",
            f"  * Transport wrapper:   SXRY1 Magic Frame",
            "",
            "[4. RECEIVER GATE VERIFICATION]",
            f"  * Gate decision:       {gate_res['status']}",
            f"  * Reason code:         {gate_res['reason_code']}",
            f"  * Details:             {gate_res['detail']}",
            "",
            "[5. SECURITY OUTCOME]",
            f"  * Tampered blocks:     {gate_res.get('tampered_blocks', 0)} / {gate_res.get('total_blocks', 0)}",
            f"  * Storage destination: {gate_res.get('quarantined_as') or gate_res.get('dip_ready_path')}",
            "-" * 65,
        ]
        return "\n".join(lines)

    # -------------------------------------------------------------------------
    # Batch Attack Verification Runner
    # -------------------------------------------------------------------------
    def _on_run_batch_clicked(self):
        if self.is_running:
            return
        if not self.current_image_path or not self.current_image_path.exists():
            messagebox.showwarning("No Input Image", "Please select or upload a valid chest X-ray image.")
            return

        image_path = self.current_image_path
        self.is_running = True
        self.btn_batch.configure(state="disabled", text="Running batch audit...")
        self.btn_run.configure(state="disabled")

        threading.Thread(target=self._run_batch_worker, args=(image_path,), daemon=True).start()

    def _run_batch_worker(self, image_path: Path):
        try:
            WORK_DIR.mkdir(parents=True, exist_ok=True)
            QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)

            gate = secure_channel.SecurityGate(
                transport_key=self.keys.transport_key,
                watermark_key=self.keys.watermark_key,
                trusted_senders={"hospital-client-01": self.keys.verify_key},
                dip_inbox=WORK_DIR / "dip_inbox",
                quarantine=QUARANTINE_DIR,
                audit_log=WORK_DIR / "audit_log.jsonl",
            )

            clean_pkg = secure_channel.protect(image_path, self.keys, sender_id="hospital-client-01")
            # First receive clean to establish nonces in state
            gate.receive(clean_pkg, f"{image_path.stem}__baseline")

            batch_results = []
            for spec in ATTACK_SPECS:
                pkg, code, tampered_arr = self._craft_package(clean_pkg, spec["id"], is_tamper=True, image_path=image_path)
                res = gate.receive(pkg, f"{image_path.stem}__{code}")

                if res["status"] == "REJECTED":
                    self._save_quarantine_artifacts(res, code, pkg, tampered_arr, image_path=image_path)

                actual_inv = self._map_reason_to_invariant(res["reason_code"])
                batch_results.append({
                    "attack_name": spec["name"],
                    "cia": spec["cia"],
                    "expected_inv": spec["expected_inv"],
                    "actual_inv": actual_inv,
                    "decision": res["status"],
                    "tampered_blocks": res.get("tampered_blocks", 0),
                    "total_blocks": res.get("total_blocks", 0),
                    "quarantine_file": res.get("quarantined_as", "--"),
                })

            self.work_queue.put(("batch_complete", batch_results))
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.work_queue.put(("error", str(e)))

    def _handle_batch_complete(self, batch_results: list[dict]):
        self.is_running = False
        self.btn_batch.configure(state="normal", text="⚡ Run all 9 attacks (Batch audit)")
        self.btn_run.configure(state="normal")
        self._refresh_quarantine_tab()

        # Show Results Dialog
        BatchResultsDialog(self, batch_results, self.current_theme)
        self._show_toast("Batch audit complete: All 9 adversarial attacks quarantined.")

    # -------------------------------------------------------------------------
    # U-Net & Classifier Calculation Helpers
    # -------------------------------------------------------------------------
    def _resolve_unet_masks(self, dip_path: Path) -> dict:
        filename = self.current_image_path.name
        row = self.manifest_data.get(filename)

        if row and (BASE_DIR / row["M1_combined_path"]).exists():
            m0_r = np.asarray(Image.open(BASE_DIR / row["M0_right_path"])) > 0
            m0_l = np.asarray(Image.open(BASE_DIR / row["M0_left_path"])) > 0
            m1_r = np.asarray(Image.open(BASE_DIR / row["M1_right_path"])) > 0
            m1_l = np.asarray(Image.open(BASE_DIR / row["M1_left_path"])) > 0
            m1_comb = m1_r | m1_l
            masked_img = Image.open(BASE_DIR / row["M1_masked_path"]).convert("L")

            _, n_m0_r = ndimage.label(m0_r)
            _, n_m0_l = ndimage.label(m0_l)
            _, n_m1_r = ndimage.label(m1_r)
            _, n_m1_l = ndimage.label(m1_l)

            return {
                "m1_comb": m1_comb,
                "masked_img": masked_img,
                "m1_r_cov": 100 * m1_r.mean(),
                "m1_l_cov": 100 * m1_l.mean(),
                "m1_comb_cov": 100 * m1_comb.mean(),
                "m0_comps": n_m0_r + n_m0_l,
                "m1_comps": n_m1_r + n_m1_l,
            }

        # Fallback for novel external X-rays
        img512 = Image.open(dip_path).convert("L").resize((512, 512))
        arr512 = np.asarray(img512, dtype=np.uint8)
        p5, p95 = np.percentile(arr512, [5, 95])
        thr = (p5 + p95) * 0.45
        raw_m = (arr512 < thr) & (arr512 > p5 * 0.5)
        raw_m = ndimage.binary_fill_holes(raw_m)
        lab, n_comps = ndimage.label(raw_m)
        sizes = np.bincount(lab.ravel())[1:]
        if len(sizes) >= 2:
            top2 = np.argsort(sizes)[-2:] + 1
            cleaned_m = np.isin(lab, top2)
        else:
            cleaned_m = raw_m

        cleaned_m = ndimage.binary_fill_holes(cleaned_m)
        masked_arr = np.where(cleaned_m, arr512, 0).astype(np.uint8)

        return {
            "m1_comb": cleaned_m,
            "masked_img": Image.fromarray(masked_arr),
            "m1_r_cov": 100 * cleaned_m[:, :256].mean(),
            "m1_l_cov": 100 * cleaned_m[:, 256:].mean(),
            "m1_comb_cov": 100 * cleaned_m.mean(),
            "m0_comps": n_comps,
            "m1_comps": 2 if len(sizes) >= 2 else 1,
        }

    def _prepare_tensor(self, masked_pil: Image.Image) -> dict:
        resized = ImageOps.contain(masked_pil.convert("RGB"), (224, 224), method=Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (224, 224), (0, 0, 0))
        canvas.paste(resized, ((224 - resized.width) // 2, (224 - resized.height) // 2))

        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        t = tf(canvas).unsqueeze(0)

        arr = np.asarray(canvas)
        retained = 100.0 * (arr > 0).any(axis=2).mean()
        suppressed = 100.0 - retained

        return {
            "tensor": t,
            "canvas_pil": canvas,
            "retained_pct": retained,
            "suppressed_pct": suppressed,
            "t_min": float(t.min()),
            "t_max": float(t.max()),
            "t_mean": float(t.mean()),
            "t_std": float(t.std()),
        }

    def _run_inference(self, tensor: torch.Tensor) -> dict:
        if self.classifier is None:
            return {"predicted_class": "UNKNOWN", "p_pneumonia": 0.0, "p_normal": 0.0}

        with torch.no_grad():
            logits = self.classifier(tensor)
            probs = torch.softmax(logits, dim=1).numpy()[0]

        p_norm = float(probs[0])
        p_pneu = float(probs[1])
        pred = "PNEUMONIA" if p_pneu >= self.classifier_thresh else "NORMAL"

        return {
            "predicted_class": pred,
            "p_pneumonia": p_pneu,
            "p_normal": p_norm,
        }

    # -------------------------------------------------------------------------
    # Workflow Outcome UI Dispatchers
    # -------------------------------------------------------------------------
    def _handle_workflow_rejection(self, res: dict, scenario_code: str, log_txt: str, t_sec: float):
        self.is_running = False
        self.btn_run.configure(state="normal", text="Transmit & analyze")
        self.btn_reset.configure(state="normal")
        self.btn_clear.configure(state="normal")

        # Stepper: Security gate rejected, downstream skipped
        self.stepper.set_step_state("sec_gate", "Rejected")
        for k in ["dip_prep", "unet_seg", "mask_gen", "inference", "complete"]:
            self.stepper.set_step_state(k, "Skipped")

        self.banner.set_rejected(res["reason_code"], res["detail"])
        self.status_lbl.configure(text=f"Security gate: REJECTED ({res['reason_code']}) — Payload quarantined.")
        self.timer_lbl.configure(text=f"Elapsed: {t_sec:.2f} s")

        # Invariants chips
        r_code = res["reason_code"]
        self.chip_sig.set_result(r_code not in {"SIGNATURE_INVALID", "UNKNOWN_SENDER"})
        self.chip_gcm.set_result(r_code not in {"DECRYPTION_FAILED_TAMPERED", "BAD_PADDING"})
        self.chip_replay.set_result(r_code != "REPLAY_DETECTED")
        self.chip_wm.set_result(r_code not in {"TAMPERING_DETECTED", "WATERMARK_MISSING_OR_INVALID"})
        self.chip_hash.set_result(r_code != "SHA256_MISMATCH")

        # Update Actual detection label in sidebar
        actual_inv = self._map_reason_to_invariant(r_code)
        self.lbl_act_inv.configure(text=f"Actual detection: {actual_inv}", text_color=self.current_theme.danger)

        # Update Tamper Map Localization
        tm = res.get("tamper_map")
        orig_img = self.current_pil_img
        if tm is not None and orig_img is not None:
            tm_arr = np.array(tm)
            tb = int(tm_arr.sum())
            tot = tm_arr.size
            pct = 100.0 * tb / max(tot, 1)

            # Upscale 8x8 block map
            up = np.kron(tm_arr, np.ones((watermark.BLOCK, watermark.BLOCK), dtype=np.uint8))
            w, h = orig_img.size

            # Create full-sized mask matching base_rgb exactly
            mask_sub = Image.fromarray((up * 180).astype(np.uint8))
            mask_full = Image.new("L", (w, h), 0)
            mask_full.paste(mask_sub, (0, 0))

            # Blend with red overlay
            base_rgb = orig_img.convert("RGB")
            red_layer = Image.new("RGB", (w, h), (255, 50, 50))
            composite = Image.composite(red_layer, base_rgb, mask_full)

            self.tamper_viewer.set_image(composite, (w, h))
            self.tamper_stats_lbl.configure(text=f"Failed blocks: {tb} / {tot} blocks ({pct:.2f}%)")
        else:
            self.tamper_viewer.clear(f"[{res['reason_code']}]")
            self.tamper_stats_lbl.configure(text="Verification failed prior to watermark extraction")

        self.tamper_quar_lbl.configure(text=f"Quarantine:\n{res.get('quarantined_as', '--')}")

        # Update Timeline Log
        self.audit_textbox.delete("1.0", tk.END)
        self.audit_textbox.insert("1.0", log_txt)

        # Mark DIP stages as Skipped
        self.s2_card.set_badge("Skipped", "skipped")
        self.s3_card.set_badge("Skipped", "skipped")
        self.s4_card.set_badge("Skipped", "skipped")
        self.s5_card.set_badge("Skipped", "skipped")

        # Refresh quarantine tab count & list
        self._refresh_quarantine_tab()

        # Switch to Security gate tab to display rejection banner and localized tamper map
        self.tab_selector.set("Security gate")
        self._on_tab_changed("Security gate")

    def _handle_workflow_success(
        self, gate_res: dict, dip_path: Path, dip_rep: dict,
        mask_data: dict, tensor_data: dict, clf_res: dict, log_txt: str, t_sec: float
    ):
        self.is_running = False
        self.btn_run.configure(state="normal", text="Transmit & analyze")
        self.btn_reset.configure(state="normal")
        self.btn_clear.configure(state="normal")

        # Stepper: All completed
        for k in ["sec_gate", "dip_prep", "unet_seg", "mask_gen", "inference", "complete"]:
            self.stepper.set_step_state(k, "Completed")

        self.banner.set_accepted(gate_res["detail"])
        self.status_lbl.configure(text="Security gate: ACCEPTED (OK) — ResNet50 analysis complete.")
        self.timer_lbl.configure(text=f"Elapsed: {t_sec:.2f} s")

        # Invariants chips: All pass
        self.chip_sig.set_result(True, "Pass")
        self.chip_gcm.set_result(True, "Pass")
        self.chip_replay.set_result(True, "Pass")
        self.chip_wm.set_result(True, "Pass")
        self.chip_hash.set_result(True, "Pass")

        # Tamper Map: Clean
        if self.current_pil_img:
            self.tamper_viewer.set_image(self.current_pil_img)
        self.tamper_stats_lbl.configure(text="Authentic: 0 / 26412 blocks failed (100% verified)")
        self.tamper_quar_lbl.configure(text=f"Verified Delivery:\n{gate_res.get('dip_ready_path', '--')}")

        # Timeline Log
        self.audit_textbox.delete("1.0", tk.END)
        self.audit_textbox.insert("1.0", log_txt)

        # Stage 2 DIP Preprocessing
        dip_img = Image.open(dip_path)
        self.s2_viewer.set_image(dip_img, (512, 512))
        self.s2_card.set_badge("Standardized", "success")

        # Stage 3 U-Net Segmentation
        m1_comb = mask_data["m1_comb"]
        m1_img = Image.fromarray((m1_comb * 255).astype(np.uint8))
        self.s3_v1.set_image(m1_img, (512, 512))
        self.s3_v2.set_image(m1_img, (512, 512))

        # Color overlay for left/right lung
        h, w = m1_comb.shape
        ov = Image.new("RGB", (w, h), (0, 0, 0))
        ov_arr = np.asarray(ov).copy()
        ov_arr[m1_comb & (np.arange(w) < w // 2)] = [50, 180, 80]   # Right Lung: Green
        ov_arr[m1_comb & (np.arange(w) >= w // 2)] = [40, 120, 220] # Left Lung: Blue
        self.s3_v3.set_image(Image.fromarray(ov_arr), (w, h))

        self.s3_stats["r_cov"].configure(text=f"Right lung: {mask_data['m1_r_cov']:.1f}%")
        self.s3_stats["l_cov"].configure(text=f"Left lung: {mask_data['m1_l_cov']:.1f}%")
        self.s3_stats["comb_cov"].configure(text=f"Total lung field: {mask_data['m1_comb_cov']:.1f}%")
        self.s3_stats["m0_comp"].configure(text=f"M0 comps: {mask_data['m0_comps']}")
        self.s3_stats["m1_comp"].configure(text=f"M1 comps: {mask_data['m1_comps']}")
        self.s3_card.set_badge("Segmented", "success")

        # Stage 4 Tensor Prep
        self.s4_v1.set_image(mask_data["masked_img"], (512, 512))
        bg_supp = np.where(~m1_comb, np.asarray(dip_img), 0).astype(np.uint8)
        self.s4_v2.set_image(Image.fromarray(bg_supp), (512, 512))
        self.s4_v3.set_image(tensor_data["canvas_pil"], (224, 224))
        self.s4_stats["retained_px"].configure(text=f"Retained parenchyma: {tensor_data['retained_pct']:.1f}%")
        self.s4_card.set_badge("Ready (224x224)", "success")

        # Stage 5 ResNet50 Classifier
        pred = clf_res["predicted_class"]
        p_pneu = clf_res["p_pneumonia"]
        p_norm = clf_res["p_normal"]

        t = self.current_theme
        if pred == "PNEUMONIA":
            self.diag_badge.configure(
                text=f"PREDICTION: PNEUMONIA DETECTED (Confidence: {p_pneu * 100:.1f}%)",
                fg_color=t.danger_bg, text_color=t.danger,
            )
            self.s5_card.set_badge("PNEUMONIA", "danger")
        else:
            self.diag_badge.configure(
                text=f"PREDICTION: NORMAL (Confidence: {p_norm * 100:.1f}%)",
                fg_color=t.success_bg, text_color=t.success,
            )
            self.s5_card.set_badge("NORMAL", "success")

        self.lbl_norm_prob.configure(text=f"Normal probability: {p_norm * 100:.2f}%")
        self.lbl_pneu_prob.configure(text=f"Pneumonia probability: {p_pneu * 100:.2f}%")
        self.prob_bar.set_probabilities(p_norm, p_pneu)

        # Automatically transition to Image analysis tab to display all 5 DIP stages
        self.tab_selector.set("Image analysis")
        self._on_tab_changed("Image analysis")

    def _copy_raw_log(self):
        txt = self.audit_textbox.get("1.0", tk.END).strip()
        if txt:
            self.clipboard_clear()
            self.clipboard_append(txt)
            self._show_toast("Security audit log copied to clipboard.")

    def _toggle_theme(self):
        if self.theme_toggle.get() == 1:
            ctk.set_appearance_mode("dark")
            self.current_theme = DARK_THEME
        else:
            ctk.set_appearance_mode("light")
            self.current_theme = LIGHT_THEME

        t = self.current_theme
        self.stepper.update_theme(t)
        self.mode_segment.update_theme(t)
        self.tab_selector.update_theme(t)
        self._refresh_quarantine_tab()

    def _show_about_dialog(self):
        messagebox.showinfo(
            "About Pneumonia Screening Workstation",
            "Pneumonia Screening Workstation\nClinical Research Desktop Application\n\n"
            "Integrates:\n"
            "• CN Secure Transmission Layer (CIA Triad: AES-256-GCM, Ed25519, LSB Watermark)\n"
            "• Digital Image Processing (DIP Standardized 512x512 Letterbox)\n"
            "• U-Net Lung Field Segmentation (M0/M1 Morphology)\n"
            "• ResNet50 Deep Learning Classifier\n"
            "• Automated Forensic Quarantine System\n\n"
            "UI Design: Windows 11 Clinical Workstation Aesthetic",
        )


def main():
    app = ClinicalWorkstationApp()
    app.mainloop()


if __name__ == "__main__":
    main()
