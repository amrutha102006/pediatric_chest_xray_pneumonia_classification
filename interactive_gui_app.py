"""Clinical Research Workstation v2 — CN Risk-Adaptive Gate + Adaptive-M1 v2 + EfficientNet-B0.

Projector-ready Windows 11 desktop workstation integrating:
1. Subject 1 (CN): SXTV2 Binary Framing (!4sIII), Ed25519 + AES-256-GCM, SQLite WAL NonceStore,
   100% 8x8 LSB-HMAC Fragile Watermark, and Two-Stage Hybrid Max-Mean Risk Engine routing into
   4 Admission Repositories (dip_inbox/, enhanced_forensics/, manual_review/, quarantine/).
2. Subject 2 (DIP): Adaptive-M1 v2 scale-relative EDT refinement + CLAHE/Unsharp visualization +
   U-Net Morphological Masks (M0, M1, Right/Left Lung Overlay).
3. Subject 3 (AI): EfficientNet-B0 (Adaptive-M1 v2, alpha_out=0.25, theta*=0.50; 0.8528 Test MCC) + MGDA comparison telemetry.
"""

from __future__ import annotations

import csv
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

BASE_DIR = Path(__file__).resolve().parent
CN_GATE_SRC = BASE_DIR / "cn_risk_adaptive_gate" / "src"
COLAB_DIR = BASE_DIR / "colab_bundle"
for _p in (str(CN_GATE_SRC), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cn_gate import (  # noqa: E402
    AdmissionController,
    NonceStore,
    StreamFrameDecoder,
    compute_pixel_sha256,
    embed_lsb_hmac_watermark,
    encode_png_bytes,
    measure_wire_overhead,
    pack_frame,
    pack_signed_encrypted_frame,
)
from cn_gate.attack_suite import (  # noqa: E402
    apply_pixel_patch,
    build_clean_wire,
    generate_track_b_attacks,
)
from cn_gate.watermark_core import verify_lsb_hmac_watermark  # noqa: E402
from adaptive_m1_v2 import apply_adaptive_mask, refine_adaptive_m1_v2  # noqa: E402
from data_ops import load_cached, to_square  # noqa: E402
from theme_tokens import DARK_THEME, LIGHT_THEME, ThemeTokens  # noqa: E402
from ui_components import (  # noqa: E402
    AccessibleSegmentedButton,
    BatchResultsDialog,
    CollapsibleStageCard,
    DecisionBanner,
    DualProbabilityBar,
    HexDumpViewerDialog,
    ImageViewerCard,
    InvariantChip,
    PipelineStepper,
    UnifiedImageInspectorCard,
    tier_colors,
)

MANIFEST_PATH = COLAB_DIR / "manifests" / "corrected_split_manifest.csv"
CACHE512_DIR = COLAB_DIR / "cache512"
EFFICIENTNET_CKPT_PATH = COLAB_DIR / "results" / "track3_multibackbone" / "efficientnet_b0_Adaptive_M1_v2_run_data.pt"
WORK_DIR = BASE_DIR / "coma_cn_deliverables" / "work" / "workstation_v2_gate"

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

SCENARIOS = [
    {
        "id": "clean_lan",
        "label": "1. Clean LAN Active (Trusted Scanner -> LOW)",
        "desc": "Enrolled ACTIVE scanner over 12 ms LAN. Passes all 5 mandatory checks (R_fused = 0.00) and routes to dip_inbox/.",
        "expected_tier": "LOW",
    },
    {
        "id": "benign_wan",
        "label": "2. Benign WAN 30ms (Remote Clinic -> LOW)",
        "desc": "Enrolled ACTIVE clinic over 30 ms WAN. Calibrated R_net = 0.00 avoids false escalation -> dip_inbox/.",
        "expected_tier": "LOW",
    },
    {
        "id": "provisional_drift",
        "label": "3. Provisional Device + Clock Drift (MEDIUM -> Enhanced Forensics)",
        "desc": "PROVISIONAL scanner with 90s clock skew. Audited in enhanced_forensics/ before promotion to dip_inbox/.",
        "expected_tier": "MEDIUM",
    },
    {
        "id": "high_burst",
        "label": "4. High Failure Burst / Flood (HIGH -> Manual Review)",
        "desc": "Prior quarantine bursts + 650 ms RTT + 100 req/min flood (R_fused = 0.82). Held in manual_review/; AI blocked.",
        "expected_tier": "HIGH",
    },
    {
        "id": "tamper_16x16",
        "label": "5. Tamper: Small 16x16 Local Patch (CRITICAL -> Quarantine)",
        "desc": "Micro-patch (16x16 px) injected via attack_suite & re-signed. Caught by 8x8 LSB-HMAC watermark -> quarantine/.",
        "expected_tier": "CRITICAL",
    },
    {
        "id": "tamper_48x48",
        "label": "6. Tamper: Medium 48x48 Local Patch (CRITICAL -> Quarantine)",
        "desc": "Localized 48x48 intensity patch inside lung tissue via attack_suite. Red 8x8 block overlay -> quarantine/.",
        "expected_tier": "CRITICAL",
    },
    {
        "id": "tamper_copy_move",
        "label": "7. Tamper: Copy-Move Forgery 48x48 (CRITICAL -> Quarantine)",
        "desc": "48x48 corner-to-lung copy-move clone forgery via attack_suite. Pinpointed on 8x8 HMAC grid -> quarantine/.",
        "expected_tier": "CRITICAL",
    },
    {
        "id": "tamper_multi_patch",
        "label": "8. Tamper: Multi-Patch Overlay (CRITICAL -> Quarantine)",
        "desc": "Three distributed multi-site patch overlays applied via attack_suite. Caught across 8x8 grid -> quarantine/.",
        "expected_tier": "CRITICAL",
    },
    {
        "id": "transform_jpeg_crop",
        "label": "9. Transform: JPEG QF=75 / 5% Crop (CRITICAL -> Quarantine)",
        "desc": "Lossy JPEG QF=75 + 5% crop/resize via attack_suite. Fragile LSB-HMAC breaks across grid -> quarantine/.",
        "expected_tier": "CRITICAL",
    },
    {
        "id": "replay_or_sig",
        "label": "10. Crypto/Protocol: Replay or Bad Ed25519 Sig (CRITICAL -> Quarantine)",
        "desc": "Forged/compromised Ed25519 signature via attack_suite (Check 1 failure) intercepted immediately -> quarantine/.",
        "expected_tier": "CRITICAL",
    },
]


def load_any_image_as_u8_gray(path: Path) -> tuple[np.ndarray, str]:
    """Robustly load PNG/JPG/BMP/TIFF/WEBP/16-bit grayscale/RGBA as 2D uint8 grayscale."""
    with Image.open(path) as pil_im:
        orig_mode = pil_im.mode
        if orig_mode in ("I", "I;16", "I;16B", "I;16L", "F"):
            arr = np.asarray(pil_im, dtype=np.float32)
            lo, hi = float(arr.min()), float(arr.max())
            if hi > lo:
                arr = (arr - lo) / (hi - lo) * 255.0
            else:
                arr = np.zeros_like(arr)
            return np.ascontiguousarray(arr.astype(np.uint8)), orig_mode
        gray = pil_im.convert("L")
        return np.ascontiguousarray(np.asarray(gray, dtype=np.uint8)), orig_mode


def letterbox_to_512(gray_u8: np.ndarray) -> np.ndarray:
    """Standardize arbitrary aspect ratio radiograph to 512x512 uint8 letterbox."""
    pil = Image.fromarray(gray_u8, mode="L")
    w, h = pil.size
    scale = 512.0 / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = Image.new("L", (512, 512), 0)
    canvas.paste(pil.resize((nw, nh), Image.Resampling.LANCZOS), ((512 - nw) // 2, (512 - nh) // 2))
    return np.ascontiguousarray(np.asarray(canvas, dtype=np.uint8))


def load_test_presets() -> dict[str, Path]:
    """Load clean NORMAL and PNEUMONIA test presets from corrected_split_manifest.csv."""
    presets: dict[str, Path] = {}
    if MANIFEST_PATH.exists():
        data_root = BASE_DIR / "data" / "chest_xray"
        normals, pneumonias = [], []
        with open(MANIFEST_PATH, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row.get("corrected_split", "").strip() != "test":
                    continue
                rel = row["path"].replace("\\", "/")
                for pfx in ("/content/drive/MyDrive/medical_xray_project/data/chest_xray/", "/content/drive/MyDrive/medical_xray_project/"):
                    if rel.startswith(pfx):
                        rel = rel[len(pfx):]
                img_p = data_root / rel
                if not img_p.exists():
                    img_p = BASE_DIR / rel
                if not img_p.exists():
                    continue
                if row["class"].upper() == "NORMAL" and len(normals) < 5:
                    normals.append((f"NORMAL — {row['filename']}", img_p))
                elif row["class"].upper() == "PNEUMONIA" and len(pneumonias) < 5:
                    pneumonias.append((f"PNEUMONIA — {row['filename']}", img_p))
                if len(normals) >= 5 and len(pneumonias) >= 5:
                    break
        for label, p in normals + pneumonias:
            presets[label] = p
    if not presets:
        fallback = BASE_DIR / "data" / "chest_xray" / "test" / "NORMAL" / "IM-0005-0001.jpeg"
        if fallback.exists():
            presets["NORMAL — IM-0005-0001.jpeg"] = fallback
    return presets


class WorkstationBackend:
    """Headless-testable backend coordinating CN Gate -> Adaptive-M1 v2 DIP -> EfficientNet-B0."""

    def __init__(self, runtime_dir: Path = WORK_DIR) -> None:
        self.runtime_dir = Path(runtime_dir)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.runtime_dir / "security_state.db"

        self.aes_key = os.urandom(32)
        self.wm_key = os.urandom(32)
        self.priv_key = Ed25519PrivateKey.generate()
        self.pub_key = self.priv_key.public_key()
        self.pub_hex = self.pub_key.public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
        self.rogue_priv = Ed25519PrivateKey.generate()

        self.model, self.threshold, self.val_mcc = self._load_efficientnet_model()

    def _load_efficientnet_model(self) -> tuple[nn.Module | None, float, float]:
        if not EFFICIENTNET_CKPT_PATH.exists():
            return None, 0.50, 0.0
        m = efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
        ckpt = torch.load(EFFICIENTNET_CKPT_PATH, map_location="cpu", weights_only=False)
        m.load_state_dict(ckpt["best_state"])
        m.eval()
        thr = float(ckpt.get("best_cal_theta", 0.50))
        val_mcc = float(ckpt.get("best_val_mcc", 0.9208))
        return m, thr, val_mcc

    def _letterbox_mask_512(self, mask: np.ndarray) -> np.ndarray:
        h, w = mask.shape
        if (h, w) == (512, 512):
            return mask
        s = 512.0 / max(h, w)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        pil = Image.fromarray((mask.astype(np.uint8) * 255), mode="L").resize((nw, nh), Image.Resampling.NEAREST)
        canvas = Image.new("L", (512, 512), 0)
        canvas.paste(pil, ((512 - nw) // 2, (512 - nh) // 2))
        return np.asarray(canvas, dtype=np.uint8) > 0

    def _segment_lungs(self, image_path: Path, std512: np.ndarray) -> dict:
        stem = re.sub(r"[.][^.]+$", "", image_path.name)
        for sp in ("test", "val", "train"):
            for cls_name in ("NORMAL", "PNEUMONIA"):
                key = f"{sp}__{cls_name}__{stem}"
                if (CACHE512_DIR / f"{key}.npz").exists():
                    img_c, rm, lm = load_cached(CACHE512_DIR, key)
                    res = refine_adaptive_m1_v2(rm, lm, mode="E6")
                    m0_native = rm | lm
                    m1_native = res["m_comb"]
                    rules = res.get("triggered_rules", [])
                    return {
                        "source": "Cached U-Net + Adaptive-M1 v2 (E6)",
                        "img_native": img_c,
                        "m1_native": m1_native,
                        "m0_comb": self._letterbox_mask_512(m0_native),
                        "m1_comb": self._letterbox_mask_512(m1_native),
                        "m_right": self._letterbox_mask_512(res["rm_out"]),
                        "m_left": self._letterbox_mask_512(res["lm_out"]),
                        "fallback_used": res["fallback_used"],
                        "rules_right": rules,
                        "rules_left": rules,
                    }

        # Fallback morphological lung delineation for arbitrary custom uploads
        p5, p95 = np.percentile(std512, [5, 95])
        thr = (p5 + p95) * 0.45
        m0 = (std512 < thr) & (std512 > max(5.0, p5 * 0.5))
        m0 = ndimage.binary_fill_holes(m0)
        lab, _ = ndimage.label(m0)
        sizes = np.bincount(lab.ravel())[1:]
        if len(sizes) >= 2:
            top2 = np.argsort(sizes)[-2:] + 1
            m1 = np.isin(lab, top2)
        else:
            m1 = m0
        m1 = ndimage.binary_fill_holes(m1)
        h, w = m1.shape
        xs = np.arange(w)
        return {
            "source": "Dynamic Morphological Fallback (Novel Upload)",
            "img_native": std512,
            "m1_native": m1,
            "m0_comb": m0,
            "m1_comb": m1,
            "m_right": m1 & (xs < w // 2),
            "m_left": m1 & (xs >= w // 2),
            "fallback_used": False,
            "rules_right": ["NovelUpload_MorphClean"],
            "rules_left": ["NovelUpload_MorphClean"],
        }

    def run_pipeline_sync(self, image_path: Path, scenario_id: str) -> dict:
        t0 = time.perf_counter()
        raw_u8, orig_mode = load_any_image_as_u8_gray(image_path)
        std512 = letterbox_to_512(raw_u8)
        nonce_hex = os.urandom(12).hex()
        scan_uid = f"ws_{nonce_hex}"
        img_wm = embed_lsb_hmac_watermark(std512, self.wm_key, block_size=8, image_id=scan_uid)
        now_ts = time.time()

        # Enroll scenario-appropriate sender state in persistent SQLite NonceStore
        with NonceStore(self.db_path) as store:
            ctrl = AdmissionController(
                store, self.runtime_dir, self.aes_key, self.wm_key,
                mode="hybrid", weights=(0.25, 0.20, 0.25, 0.30), thresholds=(0.25, 0.55, 0.85),
            )

            sender_id = f"scanner_{scenario_id}"
            rtt_obs = 12.0
            burst = 2.0
            pkt_ts = now_ts - 0.5
            img_for_wire = img_wm
            wire: bytes | None = None
            hdr: dict | None = None
            attack_meta = {"suite": "cn_gate.attack_suite", "attack_name": "none", "strength": "clean"}

            if scenario_id == "clean_lan":
                store.register_device(sender_id, self.pub_hex, status="ACTIVE", baseline_rtt_ms=10.0)
            elif scenario_id == "benign_wan":
                store.register_device(sender_id, self.pub_hex, status="ACTIVE", baseline_rtt_ms=10.0)
                rtt_obs = 30.0
            elif scenario_id == "provisional_drift":
                store.register_device(sender_id, self.pub_hex, status="PROVISIONAL", baseline_rtt_ms=12.0)
                pkt_ts = now_ts - 90.0
                rtt_obs = 15.0
            elif scenario_id == "high_burst":
                store.register_device(sender_id, self.pub_hex, status="PROVISIONAL", baseline_rtt_ms=10.0)
                for k in range(4):
                    store.record_event(sender_id, "QUARANTINE", risk_score=0.95, event_ts=now_ts - (k + 1) * 10.0)
                pkt_ts = now_ts - 150.0
                rtt_obs = 650.0
                burst = 100.0
            elif scenario_id in ("tamper_16x16", "tamper_48x48", "tamper_copy_move"):
                store.register_device(sender_id, self.pub_hex, status="ACTIVE", baseline_rtt_ms=10.0)
                suite = generate_track_b_attacks(
                    img_wm, img_wm, sender_id, nonce_hex, pkt_ts,
                    self.aes_key, self.priv_key, self.rogue_priv,
                    img_id=scan_uid,
                )
                target_map = {
                    "tamper_16x16": ("local_patch", "16x16"),
                    "tamper_48x48": ("local_patch", "48x48"),
                    "tamper_copy_move": ("copy_move", "48x48"),
                }
                t_name, t_str = target_map[scenario_id]
                atk = next(s for s in suite if s.attack_name == t_name and s.strength == t_str)
                wire = atk.wire_bytes
                img_for_wire = atk.tampered_image if atk.tampered_image is not None else img_wm
                attack_meta = {"suite": "cn_gate.attack_suite", "attack_name": atk.attack_name, "strength": atk.strength}
            elif scenario_id == "tamper_multi_patch":
                store.register_device(sender_id, self.pub_hex, status="ACTIVE", baseline_rtt_ms=10.0)
                rng = np.random.default_rng(77)
                multi_img, _ = apply_pixel_patch(img_wm, 48, delta=55, rng=None)
                multi_img, _ = apply_pixel_patch(multi_img, 24, delta=55, rng=rng)
                multi_img, _ = apply_pixel_patch(multi_img, 24, delta=55, rng=rng)
                img_for_wire = multi_img
                wire, hdr = build_clean_wire(img_for_wire, sender_id, nonce_hex, pkt_ts, self.aes_key, self.priv_key, image_id=scan_uid)
                attack_meta = {"suite": "cn_gate.attack_suite", "attack_name": "multi_patch_overlay", "strength": "48x48+2x24x24"}
            elif scenario_id == "transform_jpeg_crop":
                store.register_device(sender_id, self.pub_hex, status="ACTIVE", baseline_rtt_ms=10.0)
                suite = generate_track_b_attacks(
                    img_wm, img_wm, sender_id, nonce_hex, pkt_ts,
                    self.aes_key, self.priv_key, self.rogue_priv,
                    img_id=scan_uid,
                )
                crop_atk = next(s for s in suite if s.attack_name == "crop" and s.strength == "5pct")
                import io as _io
                jbuf = _io.BytesIO()
                cropped_u8 = crop_atk.tampered_image if crop_atk.tampered_image is not None else img_wm
                Image.fromarray(cropped_u8, mode="L").save(jbuf, format="JPEG", quality=75)
                jbuf.seek(0)
                img_for_wire = np.ascontiguousarray(np.asarray(Image.open(jbuf).convert("L"), dtype=np.uint8))
                wire, hdr = build_clean_wire(img_for_wire, sender_id, nonce_hex, pkt_ts, self.aes_key, self.priv_key, image_id=scan_uid)
                attack_meta = {"suite": "cn_gate.attack_suite", "attack_name": "crop_5pct+jpeg_QF75", "strength": "5pct+QF=75"}
            elif scenario_id == "replay_or_sig":
                store.register_device(sender_id, self.pub_hex, status="ACTIVE", baseline_rtt_ms=10.0)
                suite = generate_track_b_attacks(
                    img_wm, img_wm, sender_id, nonce_hex, pkt_ts,
                    self.aes_key, self.priv_key, self.rogue_priv,
                    img_id=scan_uid,
                )
                sig_atk = next(s for s in suite if s.attack_name == "compromised_signing_key")
                wire = sig_atk.wire_bytes
                attack_meta = {"suite": "cn_gate.attack_suite", "attack_name": sig_atk.attack_name, "strength": sig_atk.strength}

            if wire is None:
                wire, hdr = build_clean_wire(img_for_wire, sender_id, nonce_hex, pkt_ts, self.aes_key, self.priv_key, image_id=scan_uid)
            if hdr is None:
                hdr = StreamFrameDecoder().feed(wire)[0].header
            png_bytes = encode_png_bytes(img_for_wire)
            wire_stats = measure_wire_overhead(png_bytes, hdr)

            dec = ctrl.process_frame(wire, observed_rtt_ms=rtt_obs, burst_rate_per_min=burst, now_ts=now_ts)

        # Build tamper heatmap overlay on 512x512 image
        wm_ok, failed_ratio, bmask = verify_lsb_hmac_watermark(
            img_for_wire, self.wm_key, block_size=8, image_id=hdr.get("image_id") or scan_uid,
        )
        heatmap_rgb = Image.fromarray(img_for_wire, mode="L").convert("RGB")
        if dec.watermark_blocks_checked_pct > 0 and (not wm_ok) and bmask.any():
            up = np.kron(bmask.astype(np.uint8), np.ones((8, 8), dtype=np.uint8))[:512, :512]
            arr_rgb = np.asarray(heatmap_rgb).copy()
            red = np.array([239, 68, 68], dtype=np.float32)
            arr_rgb[up > 0] = np.clip(0.45 * arr_rgb[up > 0] + 0.55 * red, 0, 255).astype(np.uint8)
            heatmap_rgb = Image.fromarray(arr_rgb)

        # Save companion inspector JSON & overlay PNG alongside Gate artifact so Gate Repositories tab displays rich forensics
        dest_dir = self.runtime_dir / dec.destination_folder
        dest_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{sender_id}_{hdr['nonce_hex'][:16]}"
        recv_png = dest_dir / f"{stem}_received.png"
        ov_png = dest_dir / f"{stem}_tamper_overlay.png"
        Image.fromarray(img_for_wire, mode="L").save(recv_png)
        heatmap_rgb.save(ov_png)

        inspector_json = dest_dir / f"{stem}_inspector.json"
        insp_payload = {
            "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(now_ts)),
            "source_filename": image_path.name,
            "scenario_id": scenario_id,
            "attack_suite": attack_meta,
            "sender_id": sender_id,
            "nonce_hex": hdr["nonce_hex"],
            "security_gate_passed": dec.security_gate_passed,
            "failure_reason": dec.failure_reason,
            "tier": dec.tier,
            "destination_folder": dec.destination_folder,
            "audit_tag": dec.audit_tag,
            "stage1": dec.stage1.__dict__ if dec.stage1 else {},
            "stage2": dec.stage2.__dict__ if dec.stage2 else {},
            "wire_overhead": wire_stats,
            "watermark_blocks_checked_pct": dec.watermark_blocks_checked_pct,
            "failed_block_ratio": round(failed_ratio, 6),
            "received_image": recv_png.name,
            "tamper_overlay": ov_png.name,
        }
        inspector_json.write_text(json.dumps(insp_payload, indent=2), encoding="utf-8")

        if dec.tier == "MEDIUM":
            ef_dir = self.runtime_dir / "enhanced_forensics"
            ef_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img_for_wire, mode="L").save(ef_dir / f"{stem}_received.png")
            heatmap_rgb.save(ef_dir / f"{stem}_tamper_overlay.png")
            (ef_dir / f"{stem}_inspector.json").write_text(json.dumps(insp_payload, indent=2), encoding="utf-8")

        # Downstream DIP & AI (ONLY if admitted to dip_inbox)
        ai_allowed = dec.security_gate_passed and (dec.destination_folder == "dip_inbox")
        dip_data: dict = {"allowed": ai_allowed}

        if ai_allowed:
            # Stage 2: CLAHE + Unsharp Masking visualization
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(std512)
            blur = cv2.GaussianBlur(clahe, (0, 0), sigmaX=1.2)
            unsharp = cv2.addWeighted(clahe, 1.35, blur, -0.35, 0)
            dip_data["clahe_unsharp"] = unsharp

            # Stage 3: U-Net M0 + Adaptive-M1 v2 M1 masks
            seg = self._segment_lungs(image_path, std512)
            dip_data["seg"] = seg

            # Stage 4: Apply Adaptive-M1 v2 mask (FB_0.25) -> 224x224 DenseNet tensor
            masked_224 = apply_adaptive_mask(
                seg["img_native"], seg["m1_native"], is_unreliable=seg["fallback_used"],
                fallback_mode="FB_0.25", geometry="letterbox", target_size=224,
            )
            dip_data["masked_224"] = masked_224

            # Stage 5: EfficientNet-B0 (Adaptive-M1 v2, alpha_out=0.25, theta*=0.50) Inference
            if self.model is not None:
                t_in = torch.from_numpy(masked_224).unsqueeze(0).unsqueeze(0).float().div_(255.0).expand(-1, 3, -1, -1)
                t_norm = (t_in - IMAGENET_MEAN) / IMAGENET_STD
                with torch.no_grad():
                    probs = F.softmax(self.model(t_norm), dim=1).numpy()[0]
                p_norm, p_pneu = float(probs[0]), float(probs[1])
                pred_cls = "PNEUMONIA" if p_pneu >= self.threshold else "NORMAL"
            else:
                p_norm, p_pneu, pred_cls = 0.5, 0.5, "UNAVAILABLE"

            dip_data["inference"] = {
                "predicted_class": pred_cls,
                "p_normal": p_norm,
                "p_pneumonia": p_pneu,
                "threshold": self.threshold,
                "val_mcc": self.val_mcc,
                "outside_alpha": 0.25,
                "model_name": "EfficientNet-B0 (Adaptive-M1 v2, alpha_out=0.25, theta*=0.50)",
                "test_mcc_benchmark": 0.8528,
                "mgda_comparison_mcc": 0.6623,
            }

        elapsed_sec = time.perf_counter() - t0
        return {
            "raw_u8": raw_u8,
            "orig_mode": orig_mode,
            "std512": std512,
            "received_pil": Image.fromarray(img_for_wire, mode="L"),
            "heatmap_pil": heatmap_rgb,
            "decision": dec,
            "wire_stats": wire_stats,
            "inspector_payload": insp_payload,
            "dip_data": dip_data,
            "elapsed_sec": elapsed_sec,
            "repo_counts": self.get_repo_counts(),
        }

    def get_repo_counts(self) -> dict[str, int]:
        counts = {}
        for folder in ("dip_inbox", "enhanced_forensics", "manual_review", "quarantine"):
            d = self.runtime_dir / folder
            counts[folder] = len(list(d.glob("*_inspector.json"))) if d.exists() else 0
        return counts


class ClinicalWorkstationApp(ctk.CTk):
    """Projector-Ready Desktop Workstation GUI."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Pneumonia Screening Workstation — CN Gate + Adaptive-M1 v2 + EfficientNet-B0")
        self.geometry("1480x940")
        self.minsize(1280, 780)

        self.current_theme: ThemeTokens = LIGHT_THEME
        ctk.set_appearance_mode("light")

        self.backend = WorkstationBackend(WORK_DIR)
        self.presets = load_test_presets()
        self.current_image_path: Path | None = None
        self.current_raw_u8: np.ndarray | None = None
        self.current_orig_mode: str = "L"
        self.is_running = False
        self.active_repo_folder = "dip_inbox"
        self.selected_repo_json: Path | None = None

        self.work_queue: queue.Queue = queue.Queue()
        self._build_layout()
        self._bind_shortcuts()
        self.after(50, self._poll_queue)

        if self.presets:
            first_key = list(self.presets.keys())[0]
            self.preset_combo.set(first_key)
            self._select_preset(first_key)
        self._refresh_repo_view()

    def _bind_shortcuts(self):
        self.bind("<Control-o>", lambda e: self._on_browse_file())
        self.bind("<Control-r>", lambda e: self._on_run_clicked())

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.work_queue.get_nowait()
                if kind == "done":
                    self._render_pipeline_result(payload)
                elif kind == "batch_done":
                    self.is_running = False
                    self.btn_run.configure(state="normal", text="Transmit & Analyze (SXTV2)")
                    self.btn_batch.configure(state="normal", text="Run All 10 Scenarios (Audit)")
                    self._refresh_repo_view()
                    BatchResultsDialog(self, payload, self.current_theme)
                elif kind == "error":
                    self.is_running = False
                    self.btn_run.configure(state="normal", text="Transmit & Analyze (SXTV2)")
                    self.btn_batch.configure(state="normal", text="Run All 10 Scenarios (Audit)")
                    messagebox.showerror("Execution Error", str(payload))
        except queue.Empty:
            pass
        finally:
            self.after(50, self._poll_queue)

    # ------------------------------------------------------------------ Layout
    def _build_layout(self):
        t = self.current_theme

        # Top Bar (58 px)
        self.top_bar = ctk.CTkFrame(self, height=58, corner_radius=0, fg_color=t.bg_surface)
        self.top_bar.pack(side=tk.TOP, fill=tk.X)
        self.top_bar.pack_propagate(False)

        ctk.CTkLabel(
            self.top_bar, text="Pneumonia Screening Workstation",
            font=(t.font_family_main, 18, "bold"), text_color=t.text_primary
        ).pack(side=tk.LEFT, padx=(18, 10), pady=10)

        ctk.CTkLabel(
            self.top_bar, text="CN Risk-Adaptive Gate  •  Adaptive-M1 v2  •  EfficientNet-B0 (0.8528 MCC)",
            font=(t.font_family_main, 11, "bold"), fg_color=t.bg_surface_subtle,
            corner_radius=t.radius_badge, text_color=t.accent_primary, padx=12, pady=4
        ).pack(side=tk.LEFT, pady=12)

        right_top = ctk.CTkFrame(self.top_bar, fg_color="transparent")
        right_top.pack(side=tk.RIGHT, padx=18)

        self.theme_toggle = ctk.CTkSwitch(
            right_top, text="Dark Theme", font=(t.font_family_main, 11, "bold"),
            text_color=t.text_secondary, command=self._toggle_theme, progress_color=t.accent_primary
        )
        self.theme_toggle.pack(side=tk.LEFT, padx=(0, 14))

        ctk.CTkButton(
            right_top, text="About", width=70, height=30, font=(t.font_family_main, 11),
            fg_color=t.bg_hover, text_color=t.text_primary, command=self._show_about_dialog
        ).pack(side=tk.LEFT)

        # Horizontal Stepper (66 px)
        self.stepper_frame = ctk.CTkFrame(self, height=66, corner_radius=0, fg_color=t.bg_surface)
        self.stepper_frame.pack(side=tk.TOP, fill=tk.X)
        self.stepper_frame.pack_propagate(False)
        self.stepper = PipelineStepper(self.stepper_frame, t)
        self.stepper.pack(fill=tk.BOTH, expand=True, padx=16)

        # Bottom Status Bar (32 px)
        self.bottom_bar = ctk.CTkFrame(self, height=32, corner_radius=0, fg_color=t.bg_surface)
        self.bottom_bar.pack(side=tk.BOTTOM, fill=tk.X)
        self.bottom_bar.pack_propagate(False)
        self.status_lbl = ctk.CTkLabel(
            self.bottom_bar, text="Ready. Load any chest X-ray and select a CN context or attack scenario.",
            font=(t.font_family_main, 11), text_color=t.text_secondary, anchor="w"
        )
        self.status_lbl.pack(side=tk.LEFT, padx=16, fill=tk.X, expand=True)
        self.timer_lbl = ctk.CTkLabel(
            self.bottom_bar, text="Elapsed: 0.00 s", font=(t.font_family_mono, 11),
            text_color=t.text_tertiary, anchor="e"
        )
        self.timer_lbl.pack(side=tk.RIGHT, padx=16)

        # Central Split Area
        self.central = ctk.CTkFrame(self, corner_radius=0, fg_color=t.bg_window)
        self.central.pack(fill=tk.BOTH, expand=True, padx=14, pady=10)

        # Left Sidebar (400 px for 12pt simulator controls & zero clipping on 1366x768)
        self.sidebar = ctk.CTkFrame(self.central, width=400, corner_radius=t.radius_panel, fg_color=t.bg_surface, border_width=1, border_color=t.border)
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))
        self.sidebar.pack_propagate(False)
        self._build_sidebar(self.sidebar)

        # Right Workspace Tabs
        self.main_panel = ctk.CTkFrame(self.central, corner_radius=t.radius_panel, fg_color=t.bg_surface, border_width=1, border_color=t.border)
        self.main_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._build_main_panel(self.main_panel)

    def _build_sidebar(self, parent: ctk.CTkFrame):
        t = self.current_theme

        dock = ctk.CTkFrame(parent, fg_color="transparent")
        dock.pack(side=tk.BOTTOM, fill=tk.X, padx=12, pady=(6, 10))

        self.btn_run = ctk.CTkButton(
            dock, text="Transmit & Analyze (SXTV2)", font=(t.font_family_main, 13, "bold"),
            height=40, corner_radius=t.radius_control, fg_color=t.accent_primary,
            hover_color=t.accent_primary_hover, text_color="#FFFFFF", command=self._on_run_clicked,
        )
        self.btn_run.pack(fill=tk.X, pady=(0, 6))

        self.btn_batch = ctk.CTkButton(
            dock, text="Run All 10 Scenarios (Audit)", font=(t.font_family_main, 12, "bold"),
            height=34, corner_radius=t.radius_control, fg_color=t.bg_hover,
            hover_color=t.bg_active, text_color=t.accent_primary, command=self._on_run_batch_clicked,
        )
        self.btn_batch.pack(fill=tk.X, pady=(0, 6))

        ctk.CTkButton(
            dock, text="Clear Results", font=(t.font_family_main, 11), height=28,
            corner_radius=t.radius_control, fg_color="transparent", hover_color=t.bg_hover,
            text_color=t.text_secondary, border_width=1, border_color=t.border, command=self._clear_results,
        ).pack(fill=tk.X)

        # Explicit Canvas + vertical Scrollbar container above dock so controls stay visible & scrollable
        scroll_host = ctk.CTkFrame(parent, fg_color="transparent")
        scroll_host.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=6, pady=(6, 0))
        scroll_host.grid_rowconfigure(0, weight=1)
        scroll_host.grid_columnconfigure(0, weight=1)

        self.sidebar_canvas = tk.Canvas(scroll_host, bg=t.bg_surface, bd=0, highlightthickness=0)
        self.sidebar_canvas.grid(row=0, column=0, sticky="nsew")

        self.sidebar_scrollbar = ctk.CTkScrollbar(scroll_host, orientation="vertical", command=self.sidebar_canvas.yview)
        self.sidebar_scrollbar.grid(row=0, column=1, sticky="ns", padx=(2, 0))
        self.sidebar_canvas.configure(yscrollcommand=self.sidebar_scrollbar.set)

        self.sidebar_inner = ctk.CTkFrame(self.sidebar_canvas, fg_color="transparent")
        self._sidebar_win_id = self.sidebar_canvas.create_window((0, 0), window=self.sidebar_inner, anchor="nw")

        self.sidebar_inner.bind(
            "<Configure>",
            lambda _e: self.sidebar_canvas.configure(scrollregion=self.sidebar_canvas.bbox("all")),
        )
        self.sidebar_canvas.bind(
            "<Configure>",
            lambda e: self.sidebar_canvas.itemconfigure(self._sidebar_win_id, width=e.width),
        )
        self.sidebar_canvas.bind(
            "<Enter>",
            lambda _e: self.sidebar_canvas.bind_all(
                "<MouseWheel>",
                lambda ev: self.sidebar_canvas.yview_scroll(int(-1 * (ev.delta / 120)), "units"),
            ),
        )
        self.sidebar_canvas.bind("<Leave>", lambda _e: self.sidebar_canvas.unbind_all("<MouseWheel>"))

        scroll = self.sidebar_inner

        ctk.CTkLabel(scroll, text="Chest X-Ray Input", font=(t.font_family_main, 13, "bold"), text_color=t.text_primary, anchor="w").pack(fill=tk.X, padx=8, pady=(2, 4))

        ctk.CTkButton(
            scroll, text="Browse & upload custom X-ray...", font=(t.font_family_main, 12, "bold"),
            height=32, corner_radius=t.radius_control, fg_color=t.bg_hover,
            hover_color=t.bg_active, text_color=t.text_primary, command=self._on_browse_file,
        ).pack(fill=tk.X, padx=8, pady=(0, 6))

        ctk.CTkLabel(scroll, text="Test Cohort Presets (corrected_split_manifest):", font=(t.font_family_main, 11), text_color=t.text_secondary, anchor="w").pack(fill=tk.X, padx=8, pady=(0, 2))

        self.preset_combo = ctk.CTkComboBox(
            scroll, values=list(self.presets.keys()), height=30, corner_radius=t.radius_control,
            font=(t.font_family_main, 11), dropdown_font=(t.font_family_main, 11),
            fg_color=t.bg_surface_subtle, border_color=t.border, command=self._select_preset,
        )
        self.preset_combo.pack(fill=tk.X, padx=8, pady=(0, 6))

        self.unified_img_card = UnifiedImageInspectorCard(scroll, t, thumb_height=84)
        self.unified_img_card.pack(fill=tk.X, padx=8, pady=(0, 8))

        ctk.CTkFrame(scroll, height=1, fg_color=t.border).pack(fill=tk.X, padx=8, pady=(0, 6))

        ctk.CTkLabel(scroll, text="CN Context & Attack Simulator", font=(t.font_family_main, 13, "bold"), text_color=t.text_primary, anchor="w").pack(fill=tk.X, padx=8, pady=(0, 4))

        self.scenario_combo = ctk.CTkOptionMenu(
            scroll,
            values=[s["label"] for s in SCENARIOS],
            height=38,
            corner_radius=t.radius_control,
            font=(t.font_family_main, 12, "bold"),
            dropdown_font=(t.font_family_main, 12),
            fg_color=t.bg_surface_subtle,
            button_color=t.accent_primary,
            button_hover_color=t.accent_primary_hover,
            text_color=t.text_primary,
            anchor="w",
            dynamic_resizing=False,
            command=self._on_scenario_changed,
        )
        self.scenario_combo.set(SCENARIOS[0]["label"])
        self.scenario_combo.pack(fill=tk.X, padx=8, pady=(0, 6))

        self.scen_desc_card = ctk.CTkFrame(scroll, fg_color=t.bg_surface_subtle, corner_radius=t.radius_control, border_width=1, border_color=t.border)
        self.scen_desc_card.pack(fill=tk.X, padx=8, pady=(0, 6))
        self.scen_tier_lbl = ctk.CTkLabel(self.scen_desc_card, text="Expected Route: LOW → dip_inbox/", font=(t.font_family_main, 11, "bold"), text_color=t.success, anchor="w")
        self.scen_tier_lbl.pack(fill=tk.X, padx=10, pady=(6, 2))
        self.scen_desc_lbl = ctk.CTkLabel(self.scen_desc_card, text=SCENARIOS[0]["desc"], font=(t.font_family_main, 11), text_color=t.text_secondary, wraplength=340, justify="left", anchor="w")
        self.scen_desc_lbl.pack(fill=tk.X, padx=10, pady=(0, 8))

    def _build_main_panel(self, parent: ctk.CTkFrame):
        t = self.current_theme

        tab_hdr = ctk.CTkFrame(parent, height=48, fg_color="transparent")
        tab_hdr.pack(side=tk.TOP, fill=tk.X, padx=14, pady=(10, 6))

        self.tab_selector = AccessibleSegmentedButton(
            tab_hdr, tokens=t, values=["Security gate", "Image analysis", "Gate Repositories"],
            font=(t.font_family_main, 12, "bold"), height=36, command=self._on_tab_changed,
        )
        self.tab_selector.set("Security gate")
        self.tab_selector.pack(side=tk.LEFT)

        self.repo_summary_badge = ctk.CTkLabel(
            tab_hdr, text="Inbox: 0 | Forensics: 0 | Review: 0 | Quarantine: 0",
            font=(t.font_family_main, 11, "bold"), fg_color=t.bg_surface_subtle,
            text_color=t.text_secondary, corner_radius=t.radius_badge, padx=12, pady=6
        )
        self.repo_summary_badge.pack(side=tk.RIGHT)

        self.view_security = ctk.CTkFrame(parent, fg_color="transparent")
        self._build_security_tab(self.view_security)
        self.view_security.pack(fill=tk.BOTH, expand=True, padx=14, pady=6)

        self.view_analysis = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        self._build_analysis_tab(self.view_analysis)

        self.view_repos = ctk.CTkFrame(parent, fg_color="transparent")
        self._build_repos_tab(self.view_repos)

    def _build_security_tab(self, parent: ctk.CTkFrame):
        t = self.current_theme
        self.banner = DecisionBanner(parent, t)
        self.banner.pack(fill=tk.X, pady=(0, 12))

        inv_row = ctk.CTkFrame(parent, fg_color="transparent")
        inv_row.pack(fill=tk.X, pady=(0, 12))
        self.chip_sig = InvariantChip(inv_row, "1. Ed25519", t)
        self.chip_gcm = InvariantChip(inv_row, "2. AES-GCM", t)
        self.chip_replay = InvariantChip(inv_row, "3. Replay DB", t)
        self.chip_wm = InvariantChip(inv_row, "4. 8x8 Watermark", t)
        self.chip_hash = InvariantChip(inv_row, "5. SHA-256", t)
        for ch in (self.chip_sig, self.chip_gcm, self.chip_replay, self.chip_wm, self.chip_hash):
            ch.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=3)

        split = ctk.CTkFrame(parent, fg_color="transparent")
        split.pack(fill=tk.BOTH, expand=True)

        left_card = ctk.CTkFrame(split, width=360, corner_radius=t.radius_panel, fg_color=t.bg_surface_subtle, border_width=1, border_color=t.border)
        left_card.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))
        left_card.pack_propagate(False)

        ctk.CTkLabel(left_card, text="8×8 Block Tamper Localization", font=(t.font_family_main, 13, "bold"), text_color=t.text_primary, anchor="w").pack(fill=tk.X, padx=14, pady=(12, 6))
        self.tamper_viewer = ImageViewerCard(left_card, "Received / Tamper Heatmap", t, width=330, height=220)
        self.tamper_viewer.pack(fill=tk.X, padx=14, pady=(0, 10))
        self.tamper_stats_lbl = ctk.CTkLabel(left_card, text="Blocks verified: --", font=(t.font_family_main, 11, "bold"), text_color=t.text_secondary, anchor="w", wraplength=330)
        self.tamper_stats_lbl.pack(fill=tk.X, padx=14, pady=(0, 6))
        self.wire_lbl = ctk.CTkLabel(left_card, text="SXTV2 Wire: -- B (vs SXTV1: --)", font=(t.font_family_mono, 11), text_color=t.text_secondary, anchor="w", wraplength=330)
        self.wire_lbl.pack(fill=tk.X, padx=14, pady=(0, 10))

        right_card = ctk.CTkFrame(split, corner_radius=t.radius_panel, fg_color=t.bg_surface_subtle, border_width=1, border_color=t.border)
        right_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ctk.CTkLabel(right_card, text="Two-Stage Risk Breakdown & Audit Timeline", font=(t.font_family_main, 13, "bold"), text_color=t.text_primary, anchor="w").pack(fill=tk.X, padx=14, pady=(12, 6))

        # 6-metric Risk Strip
        self.risk_strip = ctk.CTkFrame(right_card, fg_color=t.bg_surface, corner_radius=t.radius_control, border_width=1, border_color=t.border)
        self.risk_strip.pack(fill=tk.X, padx=14, pady=(0, 10))
        self.risk_kv: dict[str, ctk.CTkLabel] = {}
        for rk in ("r_dev", "r_net", "r_ses", "r_img", "r_ctx", "r_fused"):
            box = ctk.CTkFrame(self.risk_strip, fg_color="transparent")
            box.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6, pady=8)
            ctk.CTkLabel(box, text=rk, font=(t.font_family_mono, 11, "bold"), text_color=t.text_tertiary).pack()
            lbl = ctk.CTkLabel(box, text="0.00", font=(t.font_family_mono, 12, "bold"), text_color=t.text_primary)
            lbl.pack()
            self.risk_kv[rk] = lbl

        self.audit_textbox = ctk.CTkTextbox(right_card, font=(t.font_family_mono, 11), fg_color=t.bg_surface, text_color=t.text_primary, corner_radius=t.radius_control)
        self.audit_textbox.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 14))

    def _build_analysis_tab(self, parent: ctk.CTkScrollableFrame):
        t = self.current_theme

        self.blocked_banner = ctk.CTkFrame(parent, corner_radius=t.radius_panel, fg_color=t.danger_bg, border_width=1, border_color=t.danger)
        self.blocked_banner_lbl = ctk.CTkLabel(
            self.blocked_banner,
            text="HELD AT GATE — Downstream AI Inference Blocked (Routed to manual_review/ or quarantine/)",
            font=(t.font_family_main, 13, "bold"), text_color=t.danger
        )
        self.blocked_banner_lbl.pack(padx=16, pady=12)

        self.s1_card = CollapsibleStageCard(parent, 1, "Original Image Inspection & Metrics", t, is_open=True)
        self.s1_card.pack(fill=tk.X, pady=(0, 12))
        s1_row = ctk.CTkFrame(self.s1_card.body, fg_color="transparent")
        s1_row.pack(fill=tk.X)
        self.s1_viewer = ImageViewerCard(s1_row, "Original Chest X-Ray", t, width=230, height=165)
        self.s1_viewer.pack(side=tk.LEFT, padx=(0, 16))
        s1_grid = ctk.CTkFrame(s1_row, fg_color="transparent")
        s1_grid.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.s1_meta: dict[str, ctk.CTkLabel] = {}
        for key, label in [("file", "Source File:"), ("dims", "Native Dimensions:"), ("mode", "Decoded Mode:"), ("range", "Intensity Range:"), ("stats", "Mean ± Std:"), ("size", "File Size:")]:
            r = ctk.CTkFrame(s1_grid, fg_color="transparent")
            r.pack(fill=tk.X, pady=3)
            ctk.CTkLabel(r, text=label, font=(t.font_family_main, 11, "bold"), text_color=t.text_secondary, width=160, anchor="w").pack(side=tk.LEFT)
            v = ctk.CTkLabel(r, text="--", font=(t.font_family_main, 11), text_color=t.text_primary, anchor="w")
            v.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.s1_meta[key] = v

        self.s2_card = CollapsibleStageCard(parent, 2, "DIP Preprocessing (Adaptive-M1 v2 CLAHE + Unsharp Masking)", t, is_open=True)
        self.s2_card.pack(fill=tk.X, pady=(0, 12))
        s2_row = ctk.CTkFrame(self.s2_card.body, fg_color="transparent")
        s2_row.pack(fill=tk.X)
        self.s2_v1 = ImageViewerCard(s2_row, "Standardized 512×512 Letterbox", t, width=230, height=165)
        self.s2_v1.pack(side=tk.LEFT, padx=(0, 12))
        self.s2_v2 = ImageViewerCard(s2_row, "CLAHE + Unsharp Enhanced", t, width=230, height=165)
        self.s2_v2.pack(side=tk.LEFT, padx=(0, 12))
        self.s2_info = ctk.CTkLabel(s2_row, text="• Aspect-preserving letterbox to 512×512\n• Contrast-Limited Adaptive Histogram Equalization (clip=2.0, 8×8)\n• Unsharp sharpening (sigma=1.2, alpha=1.35)", font=(t.font_family_main, 11), text_color=t.text_secondary, justify="left", anchor="w")
        self.s2_info.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10)

        self.s3_card = CollapsibleStageCard(parent, 3, "U-Net & Morphological Segmentation (M0, M1 & L/R Overlay)", t, is_open=True)
        self.s3_card.pack(fill=tk.X, pady=(0, 12))
        s3_row = ctk.CTkFrame(self.s3_card.body, fg_color="transparent")
        s3_row.pack(fill=tk.X, pady=(0, 10))
        self.s3_v1 = ImageViewerCard(s3_row, "Raw Lung Mask (M0)", t, width=215, height=160)
        self.s3_v1.pack(side=tk.LEFT, padx=(0, 10))
        self.s3_v2 = ImageViewerCard(s3_row, "Morphological Cleaned (M1)", t, width=215, height=160)
        self.s3_v2.pack(side=tk.LEFT, padx=(0, 10))
        self.s3_v3 = ImageViewerCard(s3_row, "Right (Green) / Left (Blue)", t, width=215, height=160)
        self.s3_v3.pack(side=tk.LEFT, padx=(0, 10))
        self.s3_v4 = ImageViewerCard(s3_row, "EfficientNet-B0 Input (224×224)", t, width=215, height=160)
        self.s3_v4.pack(side=tk.LEFT)
        self.s3_summary = ctk.CTkLabel(self.s3_card.body, text="Mask Source: -- | Rules: --", font=(t.font_family_main, 11, "bold"), text_color=t.text_secondary, anchor="w")
        self.s3_summary.pack(fill=tk.X)

        self.s4_card = CollapsibleStageCard(parent, 4, "EfficientNet-B0 (Adaptive-M1 v2, alpha_out=0.25, theta*=0.50) — 0.8528 MCC", t, is_open=True)
        self.s4_card.pack(fill=tk.X, pady=(0, 12))
        s4_hdr = ctk.CTkFrame(self.s4_card.body, fg_color="transparent")
        s4_hdr.pack(fill=tk.X, pady=(0, 10))
        self.diag_badge = ctk.CTkLabel(s4_hdr, text="PREDICTION: AWAITING TRANSMISSION", font=(t.font_family_main, 14, "bold"), fg_color=t.bg_surface_subtle, text_color=t.text_primary, corner_radius=t.radius_badge, padx=14, pady=8)
        self.diag_badge.pack(side=tk.LEFT)
        self.mgda_lbl = ctk.CTkLabel(s4_hdr, text="Threshold: 0.50 | alpha_out: 0.25 | Test MCC: 0.8528 (vs MGDA: 0.6623)", font=(t.font_family_main, 11, "bold"), text_color=t.text_secondary)
        self.mgda_lbl.pack(side=tk.RIGHT)

        self.prob_bar = DualProbabilityBar(self.s4_card.body, t)
        self.prob_bar.pack(fill=tk.X, pady=(0, 6))
        prow = ctk.CTkFrame(self.s4_card.body, fg_color="transparent")
        prow.pack(fill=tk.X)
        self.lbl_norm_prob = ctk.CTkLabel(prow, text="NORMAL: --", font=(t.font_family_main, 12, "bold"), text_color=t.success)
        self.lbl_norm_prob.pack(side=tk.LEFT)
        self.lbl_pneu_prob = ctk.CTkLabel(prow, text="PNEUMONIA: --", font=(t.font_family_main, 12, "bold"), text_color=t.danger)
        self.lbl_pneu_prob.pack(side=tk.RIGHT)

    def _build_repos_tab(self, parent: ctk.CTkFrame):
        t = self.current_theme

        top_bar = ctk.CTkFrame(parent, fg_color="transparent")
        top_bar.pack(fill=tk.X, pady=(0, 10))

        self.repo_pills_frame = ctk.CTkFrame(top_bar, fg_color="transparent")
        self.repo_pills_frame.pack(side=tk.LEFT)

        self.repo_buttons: dict[str, ctk.CTkButton] = {}
        for folder, title in [
            ("dip_inbox", "dip_inbox/ (LOW & Promoted)"),
            ("enhanced_forensics", "enhanced_forensics/ (MEDIUM)"),
            ("manual_review", "manual_review/ (HIGH)"),
            ("quarantine", "quarantine/ (CRITICAL)"),
        ]:
            btn = ctk.CTkButton(
                self.repo_pills_frame, text=f"{title}: 0", font=(t.font_family_main, 11, "bold"),
                height=34, corner_radius=t.radius_badge, fg_color=t.bg_surface_subtle,
                text_color=t.text_primary, hover_color=t.bg_hover,
                command=lambda f=folder: self._switch_repo_folder(f),
            )
            btn.pack(side=tk.LEFT, padx=(0, 6))
            self.repo_buttons[folder] = btn

        ctk.CTkButton(
            top_bar, text="Open Folder", font=(t.font_family_main, 11, "bold"), height=34,
            fg_color=t.bg_hover, text_color=t.text_primary, command=self._open_active_repo_folder,
        ).pack(side=tk.RIGHT, padx=(6, 0))

        ctk.CTkButton(
            top_bar, text="Refresh", font=(t.font_family_main, 11), height=34, width=85,
            fg_color=t.bg_hover, text_color=t.text_primary, command=self._refresh_repo_view,
        ).pack(side=tk.RIGHT)

        split = ctk.CTkFrame(parent, fg_color="transparent")
        split.pack(fill=tk.BOTH, expand=True)

        self.repo_list_frame = ctk.CTkScrollableFrame(split, width=340, corner_radius=t.radius_panel, fg_color=t.bg_surface_subtle, border_width=1, border_color=t.border)
        self.repo_list_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))

        insp = ctk.CTkFrame(split, corner_radius=t.radius_panel, fg_color=t.bg_surface_subtle, border_width=1, border_color=t.border)
        insp.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        insp_top = ctk.CTkFrame(insp, fg_color="transparent")
        insp_top.pack(fill=tk.X, padx=14, pady=(12, 8))
        self.ri_title = ctk.CTkLabel(insp_top, text="Forensic & Telemetry Inspector", font=(t.font_family_main, 13, "bold"), text_color=t.text_primary)
        self.ri_title.pack(side=tk.LEFT)

        ctk.CTkButton(insp_top, text="View Raw Bytes", font=(t.font_family_main, 11), height=30, fg_color=t.bg_hover, text_color=t.text_primary, command=self._view_repo_raw_bytes).pack(side=tk.RIGHT)

        # Side-by-side Received Image vs 8x8 Tamper Heatmap Overlay
        img_row = ctk.CTkFrame(insp, fg_color="transparent")
        img_row.pack(fill=tk.X, padx=14, pady=(0, 8))
        self.ri_recv = ImageViewerCard(img_row, "Received Image", t, width=230, height=160)
        self.ri_recv.pack(side=tk.LEFT, padx=(0, 12))
        self.ri_overlay = ImageViewerCard(img_row, "8×8 Block Tamper Overlay", t, width=230, height=160)
        self.ri_overlay.pack(side=tk.LEFT, padx=(0, 12))

        # Two-Stage Risk Breakdown Table beside images
        self.ri_risk_lbl = ctk.CTkLabel(img_row, text="Select an entry to inspect Two-Stage Risk & SXTV2 metrics.", font=(t.font_family_mono, 11), text_color=t.text_secondary, justify="left", anchor="nw")
        self.ri_risk_lbl.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.ri_json_txt = ctk.CTkTextbox(insp, font=(t.font_family_mono, 11), fg_color=t.bg_surface, text_color=t.text_primary, corner_radius=t.radius_control)
        self.ri_json_txt.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 14))

    # ------------------------------------------------------------------ Actions
    def _select_preset(self, label: str):
        p = self.presets.get(label)
        if p and p.exists():
            self._load_input_image(p)

    def _on_browse_file(self):
        fn = filedialog.askopenfilename(
            title="Select Any Chest X-Ray Image",
            filetypes=[("All Supported Images", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff;*.webp"), ("All Files", "*.*")],
        )
        if fn:
            self._load_input_image(Path(fn))

    def _load_input_image(self, path: Path):
        try:
            arr, orig_mode = load_any_image_as_u8_gray(path)
            self.current_image_path = path
            self.current_raw_u8 = arr
            self.current_orig_mode = orig_mode
            h, w = arr.shape
            fsize_kb = path.stat().st_size / 1024.0
            pil_img = Image.fromarray(arr, mode="L")
            self.unified_img_card.set_image(pil_img, path.name, (w, h), path.suffix.replace(".", "") or orig_mode, fsize_kb)
            self.stepper.set_step_state("loaded", "Completed")

            self.s1_viewer.set_image(pil_img, (w, h))
            self.s1_meta["file"].configure(text=path.name)
            self.s1_meta["dims"].configure(text=f"{w} × {h} px")
            self.s1_meta["mode"].configure(text=f"{orig_mode} → uint8 grayscale")
            self.s1_meta["range"].configure(text=f"[{int(arr.min())}, {int(arr.max())}]")
            self.s1_meta["stats"].configure(text=f"{arr.mean():.2f} ± {arr.std():.2f}")
            self.s1_meta["size"].configure(text=f"{fsize_kb:.1f} KB")
            self.status_lbl.configure(text=f"Loaded: {path.name} ({w}×{h} px, {fsize_kb:.1f} KB)")
        except Exception as exc:
            messagebox.showerror("Image Load Error", str(exc))

    def _on_scenario_changed(self, label: str):
        t = self.current_theme
        sc = next((s for s in SCENARIOS if s["label"] == label), SCENARIOS[0])
        fg, _ = tier_colors(sc["expected_tier"], t)
        folder_map = {"LOW": "dip_inbox/", "MEDIUM": "enhanced_forensics/ → dip_inbox/", "HIGH": "manual_review/", "CRITICAL": "quarantine/"}
        self.scen_tier_lbl.configure(text=f"Expected Route: {sc['expected_tier']} → {folder_map[sc['expected_tier']]}", text_color=fg)
        self.scen_desc_lbl.configure(text=sc["desc"])

    def _on_tab_changed(self, tab_name: str):
        self.view_security.pack_forget()
        self.view_analysis.pack_forget()
        self.view_repos.pack_forget()
        if tab_name == "Security gate":
            self.view_security.pack(fill=tk.BOTH, expand=True, padx=14, pady=6)
        elif tab_name == "Image analysis":
            self.view_analysis.pack(fill=tk.BOTH, expand=True, padx=14, pady=6)
        else:
            self.view_repos.pack(fill=tk.BOTH, expand=True, padx=14, pady=6)
            self._refresh_repo_view()

    def _on_run_clicked(self):
        if self.is_running or not self.current_image_path:
            return
        sc = next((s for s in SCENARIOS if s["label"] == self.scenario_combo.get()), SCENARIOS[0])
        self.is_running = True
        self.btn_run.configure(state="disabled", text="Running Pipeline…")
        self.btn_batch.configure(state="disabled")
        self.stepper.set_step_state("crypto_gate", "Running")
        self.status_lbl.configure(text=f"Executing {sc['label']} via SXTV2 & Two-Stage Gate…")
        threading.Thread(target=lambda: self._worker_run(self.current_image_path, sc["id"]), daemon=True).start()

    def _worker_run(self, path: Path, scenario_id: str):
        try:
            res = self.backend.run_pipeline_sync(path, scenario_id)
            self.work_queue.put(("done", res))
        except Exception as exc:
            self.work_queue.put(("error", str(exc)))

    def _on_run_batch_clicked(self):
        if self.is_running or not self.current_image_path:
            return
        self.is_running = True
        self.btn_run.configure(state="disabled")
        self.btn_batch.configure(state="disabled", text="Auditing 10 Scenarios…")
        threading.Thread(target=self._worker_batch, args=(self.current_image_path,), daemon=True).start()

    def _worker_batch(self, path: Path):
        try:
            rows = []
            for sc in SCENARIOS:
                res = self.backend.run_pipeline_sync(path, sc["id"])
                dec = res["decision"]
                rows.append({
                    "scenario": sc["label"],
                    "gate_passed": dec.security_gate_passed,
                    "tier": dec.tier,
                    "folder": f"{dec.destination_folder}/",
                    "r_fused": dec.stage2.r_fused if dec.stage2 else 1.0,
                    "failed_pct": dec.failed_block_ratio * 100.0,
                })
            self.work_queue.put(("batch_done", rows))
        except Exception as exc:
            self.work_queue.put(("error", str(exc)))

    def _render_pipeline_result(self, res: dict):
        self.is_running = False
        self.btn_run.configure(state="normal", text="Transmit & Analyze (SXTV2)")
        self.btn_batch.configure(state="normal", text="Run All 10 Scenarios (Audit)")

        dec = res["decision"]
        ws = res["wire_stats"]
        insp = res["inspector_payload"]
        t = self.current_theme

        # Update top stepper
        self.stepper.set_step_state("loaded", "Completed")
        if dec.security_gate_passed:
            self.stepper.set_step_state("crypto_gate", "Completed")
            if dec.destination_folder == "dip_inbox":
                self.stepper.set_step_state("risk_routing", "Completed")
                for k in ("dip_prep", "unet_seg", "inference", "complete"):
                    self.stepper.set_step_state(k, "Completed")
            else:
                self.stepper.set_step_state("risk_routing", "Held")
                for k in ("dip_prep", "unet_seg", "inference", "complete"):
                    self.stepper.set_step_state(k, "Skipped")
        else:
            self.stepper.set_step_state("crypto_gate", "Rejected")
            for k in ("risk_routing", "dip_prep", "unet_seg", "inference", "complete"):
                self.stepper.set_step_state(k, "Blocked")

        # Decision Banner
        headline = f"Gate Decision: {dec.tier} ({dec.audit_tag})"
        detail = dec.failure_reason or f"All 5 cryptographic invariants verified. Routed to {dec.destination_folder}/."
        self.banner.set_decision(dec.tier, headline, detail, dec.destination_folder)

        # Invariant Chips (sequential short-circuit reflective of SecurityGate)
        r_str = (dec.failure_reason or "").lower()
        sig_ok = "signature" not in r_str and "sender" not in r_str and "ed25519" not in r_str
        gcm_ok = ("tag mismatch" not in r_str and "decrypt" not in r_str) if sig_ok else None
        replay_ok = ("replay" not in r_str and "skew" not in r_str and "fresh" not in r_str) if gcm_ok else None
        wm_ok = ("watermark" not in r_str) if replay_ok else None
        hash_ok = ("sha-256" not in r_str) if wm_ok else None
        self.chip_sig.set_result(sig_ok)
        self.chip_gcm.set_result(gcm_ok)
        self.chip_replay.set_result(replay_ok)
        self.chip_wm.set_result(wm_ok)
        self.chip_hash.set_result(hash_ok)

        # Tamper Heatmap & Wire stats
        self.tamper_viewer.set_image(res["heatmap_pil"], (512, 512))
        self.tamper_stats_lbl.configure(
            text=f"Watermark checked: {dec.watermark_blocks_checked_pct:.0f}% | Failed blocks: {dec.failed_block_ratio * 100:.2f}%"
        )
        self.wire_lbl.configure(
            text=f"SXTV2: {ws['sxtv2_bytes']:,} B (+{ws['sxtv2_overhead_pct']:.2f}%) | Saved {ws['bytes_saved_vs_v1']:,} B ({ws['reduction_vs_v1_pct']:.1f}%) vs SXTV1"
        )

        # Risk Strip & Audit Timeline
        s1 = insp["stage1"]
        s2 = insp["stage2"]
        self.risk_kv["r_dev"].configure(text=f"{s1.get('r_dev', 0.0):.2f}")
        self.risk_kv["r_net"].configure(text=f"{s1.get('r_net', 0.0):.2f}")
        self.risk_kv["r_ses"].configure(text=f"{s1.get('r_ses', 0.0):.2f}")
        self.risk_kv["r_img"].configure(text=f"{s2.get('r_img', 1.0 if not dec.security_gate_passed else 0.0):.2f}")
        self.risk_kv["r_ctx"].configure(text=f"{s1.get('r_ctx', 0.0):.2f}")
        self.risk_kv["r_fused"].configure(text=f"{s2.get('r_fused', 1.0 if not dec.security_gate_passed else 0.0):.2f}")

        self.audit_textbox.delete("1.0", tk.END)
        self.audit_textbox.insert("1.0", json.dumps(insp, indent=2))

        # Image Analysis Tab
        dip = res["dip_data"]
        if dip["allowed"]:
            self.blocked_banner.pack_forget()
            self.s2_v1.set_image(Image.fromarray(res["std512"], mode="L"), (512, 512))
            self.s2_v2.set_image(Image.fromarray(dip["clahe_unsharp"], mode="L"), (512, 512))
            self.s2_card.set_badge("Adaptive-M1 v2 OK", "success")

            seg = dip["seg"]
            self.s3_v1.set_image(Image.fromarray((seg["m0_comb"] * 255).astype(np.uint8)), (512, 512))
            self.s3_v2.set_image(Image.fromarray((seg["m1_comb"] * 255).astype(np.uint8)), (512, 512))
            ov = np.zeros((512, 512, 3), dtype=np.uint8)
            ov[seg["m_right"]] = [16, 185, 129]
            ov[seg["m_left"]] = [59, 130, 246]
            self.s3_v3.set_image(Image.fromarray(ov), (512, 512))
            self.s3_v4.set_image(Image.fromarray(dip["masked_224"], mode="L"), (224, 224))
            self.s3_summary.configure(text=f"Mask Source: {seg['source']} | Right Rules: {seg['rules_right']} | Left Rules: {seg['rules_left']}")
            self.s3_card.set_badge("Segmented", "success")

            inf = dip["inference"]
            pred, p_n, p_p = inf["predicted_class"], inf["p_normal"], inf["p_pneumonia"]
            if pred == "PNEUMONIA":
                self.diag_badge.configure(text=f"PREDICTION: PNEUMONIA ({p_p * 100:.1f}%)", fg_color=t.danger_bg, text_color=t.danger)
                self.s4_card.set_badge("PNEUMONIA", "danger")
            else:
                self.diag_badge.configure(text=f"PREDICTION: NORMAL ({p_n * 100:.1f}%)", fg_color=t.success_bg, text_color=t.success)
                self.s4_card.set_badge("NORMAL", "success")
            self.lbl_norm_prob.configure(text=f"NORMAL: {p_n * 100:.2f}%")
            self.lbl_pneu_prob.configure(text=f"PNEUMONIA: {p_p * 100:.2f}%")
            self.prob_bar.set_probabilities(p_n, p_p)
        else:
            self.blocked_banner.pack(fill=tk.X, pady=(0, 12), before=self.s1_card)
            self.s2_card.set_badge("Blocked", "skipped")
            self.s3_card.set_badge("Blocked", "skipped")
            self.s4_card.set_badge("AI Blocked", "danger")
            self.diag_badge.configure(text=f"BLOCKED ({dec.tier} → {dec.destination_folder}/)", fg_color=t.danger_bg, text_color=t.danger)

        self.timer_lbl.configure(text=f"Elapsed: {res['elapsed_sec']:.2f} s")
        self.status_lbl.configure(text=f"Completed: {dec.tier} → {dec.destination_folder}/ ({dec.audit_tag})")
        self._refresh_repo_view(select_folder=dec.destination_folder)

    # -------------------------------------------------------- Gate Repositories
    def _switch_repo_folder(self, folder: str):
        self.active_repo_folder = folder
        self._refresh_repo_view()

    def _refresh_repo_view(self, select_folder: str | None = None):
        if select_folder:
            self.active_repo_folder = select_folder
        counts = self.backend.get_repo_counts()
        self.repo_summary_badge.configure(
            text=f"Inbox: {counts['dip_inbox']} | Forensics: {counts['enhanced_forensics']} | Review: {counts['manual_review']} | Quarantine: {counts['quarantine']}"
        )

        titles = {
            "dip_inbox": "dip_inbox/ (LOW & Promoted)",
            "enhanced_forensics": "enhanced_forensics/ (MEDIUM)",
            "manual_review": "manual_review/ (HIGH)",
            "quarantine": "quarantine/ (CRITICAL)",
        }
        t = self.current_theme
        for f, btn in self.repo_buttons.items():
            is_act = (f == self.active_repo_folder)
            btn.configure(
                text=f"{titles[f]}: {counts[f]}",
                fg_color=t.accent_primary if is_act else t.bg_surface_subtle,
                text_color="#FFFFFF" if is_act else t.text_primary,
            )

        for w in self.repo_list_frame.winfo_children():
            w.destroy()

        target_dir = self.backend.runtime_dir / self.active_repo_folder
        items = sorted(target_dir.glob("*_inspector.json"), key=lambda p: p.stat().st_mtime, reverse=True) if target_dir.exists() else []
        if not items:
            ctk.CTkLabel(self.repo_list_frame, text=f"No packets in {self.active_repo_folder}/ yet.", font=(t.font_family_main, 11), text_color=t.text_tertiary).pack(pady=30)
            self.selected_repo_json = None
            return

        for jp in items:
            data = json.loads(jp.read_text(encoding="utf-8"))
            fg, bg = tier_colors(data.get("tier", "LOW"), t)
            card = ctk.CTkFrame(self.repo_list_frame, fg_color=t.bg_surface, corner_radius=t.radius_control, border_width=1, border_color=t.border)
            card.pack(fill=tk.X, padx=6, pady=4)
            lbl1 = ctk.CTkLabel(card, text=data.get("source_filename", jp.name), font=(t.font_family_main, 11, "bold"), text_color=t.text_primary, anchor="w")
            lbl1.pack(fill=tk.X, padx=10, pady=(8, 2))
            lbl2 = ctk.CTkLabel(card, text=f"{data.get('tier')} • {data.get('audit_tag')}", font=(t.font_family_main, 11, "bold"), text_color=fg, anchor="w")
            lbl2.pack(fill=tk.X, padx=10, pady=(0, 8))
            for w in (card, lbl1, lbl2):
                w.bind("<Button-1>", lambda e, p=jp: self._inspect_repo_item(p))

        self._inspect_repo_item(items[0])

    def _inspect_repo_item(self, json_path: Path):
        self.selected_repo_json = json_path
        data = json.loads(json_path.read_text(encoding="utf-8"))
        parent = json_path.parent
        recv_p = parent / data.get("received_image", "")
        ov_p = parent / data.get("tamper_overlay", "")
        if recv_p.exists():
            self.ri_recv.set_image(Image.open(recv_p))
        if ov_p.exists():
            self.ri_overlay.set_image(Image.open(ov_p))

        s1 = data.get("stage1", {})
        s2 = data.get("stage2", {})
        ws = data.get("wire_overhead", {})
        summary = (
            f"Tier: {data.get('tier')} ({data.get('audit_tag')})\n"
            f"Folder: {data.get('destination_folder')}/\n\n"
            f"r_dev={s1.get('r_dev', 0):.2f}   r_net={s1.get('r_net', 0):.2f}\n"
            f"r_ses={s1.get('r_ses', 0):.2f}   r_img={s2.get('r_img', 0):.2f}\n"
            f"R_ctx={s1.get('r_ctx', 0):.2f}   R_fused={s2.get('r_fused', 0):.4f}\n\n"
            f"SXTV2: {ws.get('sxtv2_bytes', 0):,} B\n"
            f"SXTV1: {ws.get('sxtv1_bytes', 0):,} B\n"
            f"Saved: {ws.get('bytes_saved_vs_v1', 0):,} B ({ws.get('reduction_vs_v1_pct', 0):.1f}%)"
        )
        self.ri_risk_lbl.configure(text=summary)
        self.ri_json_txt.delete("1.0", tk.END)
        self.ri_json_txt.insert("1.0", json.dumps(data, indent=2))

    def _open_active_repo_folder(self):
        d = self.backend.runtime_dir / self.active_repo_folder
        d.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(d)
        except Exception:
            messagebox.showinfo("Folder Path", str(d))

    def _view_repo_raw_bytes(self):
        if self.selected_repo_json and self.selected_repo_json.exists():
            HexDumpViewerDialog(self, self.selected_repo_json.name, self.selected_repo_json.read_bytes(), self.current_theme)

    def _clear_results(self):
        self.stepper.reset_all()
        self.banner.reset()
        self.audit_textbox.delete("1.0", tk.END)
        for ch in (self.chip_sig, self.chip_gcm, self.chip_replay, self.chip_wm, self.chip_hash):
            ch.set_result(None)
        for k in self.risk_kv:
            self.risk_kv[k].configure(text="0.00")
        self.blocked_banner.pack_forget()
        self.status_lbl.configure(text="Results cleared.")

    def _toggle_theme(self):
        if self.theme_toggle.get() == 1:
            ctk.set_appearance_mode("dark")
            self.current_theme = DARK_THEME
        else:
            ctk.set_appearance_mode("light")
            self.current_theme = LIGHT_THEME
        self.sidebar_canvas.configure(bg=self.current_theme.bg_surface)
        self.stepper.update_theme(self.current_theme)
        self.tab_selector.update_theme(self.current_theme)
        self._refresh_repo_view()

    def _show_about_dialog(self):
        messagebox.showinfo(
            "About Clinical Research Workstation v2",
            "Multimodal Pediatric Pneumonia Research Platform\n\n"
            "• CN Subject: SXTV2 Binary Framing, Ed25519 + AES-256-GCM, SQLite WAL NonceStore,\n"
            "  100% 8×8 LSB-HMAC Watermark & Two-Stage Hybrid Max-Mean Risk Engine (4 Tiers)\n"
            "• DIP Subject: Adaptive-M1 v2 Scale-Relative EDT Refinement + CLAHE/Unsharp\n"
            "• AI Subject: EfficientNet-B0 (Adaptive-M1 v2, alpha_out=0.25, theta*=0.50) — 0.8528 Test MCC vs MGDA",
        )


def main():
    app = ClinicalWorkstationApp()
    app.mainloop()


if __name__ == "__main__":
    main()
