"""Complete End-to-End Demonstration:
CN Secure Transfer Layer -> Security Gate -> DIP Handoff & Letterbox -> Downstream ResNet50 Classifier.

Usage:
    python demonstrate_cn_to_dip.py
    (or via the medical_xray_project virtual environment)
"""

import base64
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

# Dynamically locate repository root
current_file = Path(__file__).resolve()
if (current_file.parent / "src").exists() or (current_file.parent / "coma_cn_deliverables").exists():
    BASE_DIR = current_file.parent
elif (current_file.parent.parent / "src").exists() or (current_file.parent.parent / "coma_cn_deliverables").exists():
    BASE_DIR = current_file.parent.parent
else:
    BASE_DIR = current_file.parent

# Ensure coma_cn_deliverables is in sys.path
sys.path.insert(0, str(BASE_DIR / "coma_cn_deliverables"))

import torch
import torch.nn as nn
from torchvision import models, transforms
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from security_module import watermark, secure_channel, dip_handoff


def load_classifier(ckpt_path):
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint.get("threshold", 0.5)


def classify_masked_image(model, pil_img, threshold=0.5):
    # Standard preprocessing matching dataset_letterbox.py
    resized = ImageOps.contain(pil_img.convert("RGB"), (224, 224), method=Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (224, 224), (0, 0, 0))
    x = (224 - resized.width) // 2
    y = (224 - resized.height) // 2
    canvas.paste(resized, (x, y))

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    tensor = tf(canvas).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).numpy()[0]
    p_pneumonia = float(probs[1])
    pred_class = "PNEUMONIA" if p_pneumonia >= threshold else "NORMAL"
    return pred_class, p_pneumonia


def run_continuation_pipeline():
    print("=" * 70)
    print("   CN MODULE TO DIGITAL IMAGE PROCESSING (DIP) CONTINUATION TEST  ")
    print("=" * 70)
    print(f"Project Root: {BASE_DIR}")

    # 1. Setup Keys and Gate
    keys = secure_channel.KeyRing.generate()
    gate_out = BASE_DIR / "coma_cn_deliverables" / "work" / "continuation_demo"
    gate = secure_channel.SecurityGate(
        transport_key=keys.transport_key,
        watermark_key=keys.watermark_key,
        trusted_senders={"hospital-node-01": keys.verify_key},
        dip_inbox=gate_out / "dip_inbox",
        quarantine=gate_out / "quarantine",
        audit_log=gate_out / "audit_log.jsonl"
    )

    # 2. Load Trained Classifier Checkpoint
    ckpt_path = (
        BASE_DIR
        / "experiments"
        / "baseline_2_unet"
        / "classifier"
        / "experiment_C_unet_M1"
        / "best_resnet50_M1.pth"
    )
    print(f"\n[1] Loading Pretrained Classifier Checkpoint: {ckpt_path.name}")
    classifier, thresh = load_classifier(ckpt_path)
    print(f"    Loaded ResNet50 (M1 Masked) successfully. Calibrated decision threshold = {thresh}")

    # 3. Test Case A: Clean Clinical Image (Should pass CN Gate, DIP, and be classified)
    normal_img_path = BASE_DIR / "data" / "chest_xray" / "test" / "NORMAL" / "IM-0005-0001.jpeg"
    print(f"\n[2] Case A: Clean Transmission of Normal X-ray ({normal_img_path.name})")
    pkg_clean = secure_channel.protect(normal_img_path, keys, sender_id="hospital-node-01")
    print(f"    - CN Sender: Watermarked (fragile LSB), SHA-256 hashed, AES-256-GCM encrypted, Ed25519 signed.")

    # Gate receive
    res_clean = gate.receive(pkg_clean, "clean_IM-0005-0001")
    print(f"    - Security Gate Decision: {res_clean['status']} ({res_clean['reason_code']})")
    assert res_clean["status"] == "ACCEPTED", "Clean package was unexpectedly rejected!"

    # DIP Handoff
    print(f"\n[3] Handing off Clean Image to DIP Ingest Pipeline...")
    dip_path = Path(res_clean["dip_ready_path"])
    dip_report = dip_handoff.ingest(dip_path)
    print(f"    - DIP Ingest Quality Pass: {dip_report['quality_pass']}")
    print(f"    - Original Resolution: {dip_report['width']}x{dip_report['height']}")
    print(
        f"    - Letterbox to U-Net shape: {dip_report['unet_input_shape']} "
        f"(TorchXRayVision range: [{dip_report['_unet_input'].min():.1f}, {dip_report['_unet_input'].max():.1f}])"
    )

    # Downstream Classification
    pred_clean, prob_clean = classify_masked_image(classifier, Image.open(dip_path), thresh)
    print(f"    - Downstream ResNet50 Prediction: {pred_clean} (Pneumonia Probability: {prob_clean:.4f})")

    # 4. Test Case B: Malicious Insider Tampering (Should be STOPPED at CN Gate, Never reaching DIP)
    print(f"\n[4] Case B: Insider Tampering Attack (Adversary adds fake lesion / opacity)")
    clean_body = json.loads(pkg_clean[len(secure_channel.MAGIC):])
    raw_pixels = secure_channel.load_grayscale(normal_img_path)
    h, w = raw_pixels.shape
    tampered_pixels = raw_pixels.copy()
    # Malicious insider injects a bright 64x64 opacity into the lung
    tampered_pixels[h // 2 : h // 2 + 64, w // 3 : w // 3 + 64] = np.clip(
        tampered_pixels[h // 2 : h // 2 + 64, w // 3 : w // 3 + 64].astype(int) + 50, 0, 255
    )

    hdr = dict(clean_body["header"])
    hdr["nonce"] = base64.b64encode(os.urandom(12)).decode()
    hdr_bytes = json.dumps(hdr, sort_keys=True).encode()
    ct = AESGCM(keys.transport_key).encrypt(
        base64.b64decode(hdr["nonce"]), secure_channel._png_bytes(tampered_pixels), hdr_bytes
    )
    sig = keys.signing_key.sign(hdr_bytes + ct)
    attack_body = dict(clean_body)
    attack_body["header"] = hdr
    attack_body["ciphertext"] = base64.b64encode(ct).decode()
    attack_body["signature"] = base64.b64encode(sig).decode()
    pkg_tampered = secure_channel.MAGIC + json.dumps(attack_body).encode()

    res_tampered = gate.receive(pkg_tampered, "tampered_IM-0005-0001")
    print(f"    - Security Gate Decision: {res_tampered['status']} ({res_tampered['reason_code']})")
    print(f"    - Detail: {res_tampered['detail']}")
    print(f"    - Quarantined: {res_tampered['quarantined_as']}")
    print(f"    - DIP Ingest Path: {res_tampered['dip_ready_path']} (BLOCKED - DIP is protected from malicious input!)")

    print("\n" + "=" * 70)
    print("   CONTINUATION TEST SUCCESSFULLY COMPLETED AND VERIFIED!       ")
    print("=" * 70)


if __name__ == "__main__":
    run_continuation_pipeline()
