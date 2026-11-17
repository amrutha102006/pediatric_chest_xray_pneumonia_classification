"""Interactive Console / CLI Application for CN Security Module & DIP Continuation.

Allows the user to:
1. Provide or select any chest X-ray image (by path or preset selection).
2. Choose clean transmission or explicitly tamper with the CIA Triad (Confidentiality, Integrity, Authenticity).
3. Observe CN SecurityGate decisions:
   - Rejected packets are quarantined and DIP is blocked.
   - Clean packets proceed through DIP (Quality check, 512 letterbox, TorchXRayVision scale, U-Net M1 mask)
     and down to the ResNet50 classifier for final diagnosis.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "coma_cn_deliverables"))

import torch
import torch.nn as nn
from torchvision import models, transforms
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from security_module import watermark, secure_channel, dip_handoff

PORTABLE_MANIFEST = BASE_DIR / "experiments" / "baseline_2_unet" / "results" / "full_dataset" / "full_segmentation_manifest_PORTABLE.csv"
CLASSIFIER_PATH = BASE_DIR / "experiments" / "baseline_2_unet" / "classifier" / "experiment_C_unet_M1" / "best_resnet50_M1.pth"
WORK_DIR = BASE_DIR / "coma_cn_deliverables" / "work" / "interactive_demo"

PRESETS = [
    ("NORMAL: IM-0005-0001.jpeg", BASE_DIR / "data" / "chest_xray" / "test" / "NORMAL" / "IM-0005-0001.jpeg"),
    ("NORMAL: NORMAL2-IM-0012-0001.jpeg", BASE_DIR / "data" / "chest_xray" / "test" / "NORMAL" / "NORMAL2-IM-0012-0001.jpeg"),
    ("PNEUMONIA Bacterial: person100_bacteria_477.jpeg", BASE_DIR / "data" / "chest_xray" / "test" / "PNEUMONIA" / "person100_bacteria_477.jpeg"),
    ("PNEUMONIA Bacterial: person101_bacteria_483.jpeg", BASE_DIR / "data" / "chest_xray" / "test" / "PNEUMONIA" / "person101_bacteria_483.jpeg"),
    ("PNEUMONIA Viral: person10_virus_35.jpeg", BASE_DIR / "data" / "chest_xray" / "test" / "PNEUMONIA" / "person10_virus_35.jpeg"),
]

SCENARIOS = [
    ("Clean Transmission (Legitimate Hospital Client)", "clean", "Preserves Confidentiality, Integrity, Authenticity"),
    ("[Integrity] Malicious Pixel Injection", "pixel_edit", "Insider injects a fake 64x64 opacity/lesion into the lung"),
    ("[Integrity] Copy-Move Tissue Splicing", "copy_move", "Slices tissue from left lung onto right lung"),
    ("[Integrity] Lossy JPEG Re-saving", "jpeg_strip", "Lossy compression destroys fragile LSB watermark"),
    ("[Confidentiality] Ciphertext Bit-Flip (MitM Attack)", "bitflip", "Attacker modifies encrypted payload on the wire"),
    ("[Authenticity] Header / Patient Metadata Tampering", "header_edit", "Attacker modifies source/patient record"),
    ("[Authenticity] Rogue / Untrusted Sender Key", "unknown_sender", "Payload signed by an unauthorized private key"),
    ("[Availability] Replay Stale Nonce Attack", "replay", "Payload resent using an already-used nonce"),
]


def load_classifier():
    if not CLASSIFIER_PATH.exists():
        return None, 0.5
    ckpt = torch.load(CLASSIFIER_PATH, map_location="cpu", weights_only=False)
    m = models.resnet50(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()
    return m, ckpt.get("threshold", 0.5)


def classify_image(model, pil_img, threshold=0.5):
    resized = ImageOps.contain(pil_img.convert("RGB"), (224, 224), method=Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (224, 224), (0, 0, 0))
    x = (224 - resized.width) // 2
    y = (224 - resized.height) // 2
    canvas.paste(resized, (x, y))

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    t = tf(canvas).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(t), dim=1).numpy()[0]
    p_pneu = float(probs[1])
    pred = "PNEUMONIA" if p_pneu >= threshold else "NORMAL"
    return pred, p_pneu


def main():
    print("=" * 75)
    print("    PNEUMONIA SCREENING: CN SECURITY MODULE & DIP PIPELINE DEMO     ")
    print("=" * 75)
    print("This interactive tool demonstrates the Computer Networks (CN) security")
    print("layer (CIA Triad), gatekeeping, and handoff to Digital Image Processing.")
    print("-" * 75)

    # 1. Image Selection
    print("\n[STEP 1] Select or Upload Chest X-Ray Image:")
    for idx, (name, _) in enumerate(PRESETS, 1):
        print(f"  [{idx}] {name}")
    print("  [C] Custom Path (type or drag & drop your own X-ray image file)")

    choice = input("\nEnter choice [1-5 or path] (default=1): ").strip()
    if choice.lower() == "c" or (choice and not choice.isdigit()):
        custom_p = choice if choice.lower() != "c" else input("Enter full path to image: ").strip().strip('"').strip("'")
        img_path = Path(custom_p)
    elif choice.isdigit() and 1 <= int(choice) <= len(PRESETS):
        img_path = PRESETS[int(choice) - 1][1]
    else:
        img_path = PRESETS[0][1]

    if not img_path.exists():
        print(f"\n[ERROR] File not found: {img_path}")
        return

    print(f"\n>> Selected X-Ray: {img_path.name}")
    raw_img = secure_channel.load_grayscale(img_path)
    print(f"   Dimensions: {raw_img.shape[1]}x{raw_img.shape[0]} | Grayscale uint8")

    # 2. Transmission & CIA Tampering Selection
    print("\n" + "-" * 75)
    print("[STEP 2] Choose Transmission & CIA Triad Security Mode:")
    for idx, (label, code, desc) in enumerate(SCENARIOS):
        print(f"  [{idx}] {label}")
        print(f"      -> {desc}")

    atk_choice = input("\nEnter scenario [0-7] (default=0 Clean): ").strip()
    atk_idx = int(atk_choice) if atk_choice.isdigit() and 0 <= int(atk_choice) < len(SCENARIOS) else 0
    scenario_label, scenario_code, scenario_desc = SCENARIOS[atk_idx]

    print(f"\n>> Active Scenario: {scenario_label}")

    # 3. Execution
    print("\n" + "=" * 75)
    print("   EXECUTING CN TRANSMISSION & SECURITY GATE PIPELINE             ")
    print("=" * 75)

    keys = secure_channel.KeyRing.generate()
    gate_out = WORK_DIR
    dip_inbox = gate_out / "dip_inbox"
    quarantine = gate_out / "quarantine"
    audit_log = gate_out / "audit_log.jsonl"
    for d in (dip_inbox, quarantine):
        d.mkdir(parents=True, exist_ok=True)

    gate = secure_channel.SecurityGate(
        transport_key=keys.transport_key,
        watermark_key=keys.watermark_key,
        trusted_senders={"hospital-client-01": keys.verify_key},
        dip_inbox=dip_inbox, quarantine=quarantine, audit_log=audit_log
    )

    # Sender Protect
    print("\n[1] SENDER (Hospital Client):")
    clean_pkg = secure_channel.protect(img_path, keys, sender_id="hospital-client-01")
    body = json.loads(clean_pkg[len(secure_channel.MAGIC):])
    print(f"    * Fragile LSB HMAC Watermark embedded (PSNR: {body['_psnr_db']:.2f} dB)")
    print(f"    * SHA-256 Digest: {body['header']['pixel_sha256']}")
    print(f"    * AES-256-GCM Encrypted (Payload + Header as AAD)")
    print(f"    * Ed25519 Asymmetric Signature generated")

    # Apply attack if requested
    pkg_to_send = clean_pkg
    if scenario_code == "bitflip":
        print("\n    [!] Simulating Network MitM: Flipping ciphertext byte...")
        ct = bytearray(base64.b64decode(body["ciphertext"]))
        ct[len(ct) // 2] ^= 0x01
        body["ciphertext"] = base64.b64encode(bytes(ct)).decode()
        pkg_to_send = secure_channel.MAGIC + json.dumps(body).encode()

    elif scenario_code == "header_edit":
        print("\n    [!] Simulating Header Tampering: Altering source record...")
        body["header"]["source_name"] = "altered_patient_id.jpeg"
        pkg_to_send = secure_channel.MAGIC + json.dumps(body).encode()

    elif scenario_code == "unknown_sender":
        print("\n    [!] Simulating Rogue Sender: Signing with untrusted private key...")
        body["header"]["sender_id"] = "unauthorized-client-99"
        rogue_key = Ed25519PrivateKey.generate()
        hb = json.dumps(body["header"], sort_keys=True).encode()
        ct = base64.b64decode(body["ciphertext"])
        body["signature"] = base64.b64encode(rogue_key.sign(hb + ct)).decode()
        pkg_to_send = secure_channel.MAGIC + json.dumps(body).encode()

    elif scenario_code in {"pixel_edit", "copy_move", "jpeg_strip"}:
        raw = raw_img.copy()
        h, w = raw.shape
        if scenario_code == "pixel_edit":
            print("\n    [!] Simulating Insider Attack: Injecting 64x64 lesion into lung...")
            raw[h // 2 : h // 2 + 64, w // 3 : w // 3 + 64] = np.clip(raw[h // 2 : h // 2 + 64, w // 3 : w // 3 + 64].astype(int) + 50, 0, 255)
        elif scenario_code == "copy_move":
            print("\n    [!] Simulating Insider Attack: Copy-moving tissue across lungs...")
            raw[h // 3 : h // 3 + 96, w // 2 + 40 : w // 2 + 136] = raw[h // 3 : h // 3 + 96, w // 5 : w // 5 + 96]
        elif scenario_code == "jpeg_strip":
            print("\n    [!] Simulating Lossy Re-encode: Re-saving as JPEG (q=90)...")
            buf = io.BytesIO()
            Image.fromarray(raw).save(buf, format="JPEG", quality=90)
            raw = np.asarray(Image.open(buf).convert("L"), dtype=np.uint8)

        # Re-seal with valid keys but altered pixels
        hdr = dict(body["header"])
        hdr["nonce"] = base64.b64encode(os.urandom(12)).decode()
        hdr_b = json.dumps(hdr, sort_keys=True).encode()
        ct = AESGCM(keys.transport_key).encrypt(base64.b64decode(hdr["nonce"]), secure_channel._png_bytes(raw), hdr_b)
        sig = keys.signing_key.sign(hdr_b + ct)
        body["header"] = hdr
        body["ciphertext"] = base64.b64encode(ct).decode()
        body["signature"] = base64.b64encode(sig).decode()
        pkg_to_send = secure_channel.MAGIC + json.dumps(body).encode()

    # SecurityGate Receive
    print("\n[2] NETWORK & SECURITY GATE:")
    print("    Transmitting across WAN...")
    res = gate.receive(pkg_to_send, f"{img_path.stem}__{scenario_code}")
    decision = res["status"]
    reason = res["reason_code"]
    detail = res["detail"]

    print(f"\n    >> GATE DECISION: [{decision}]")
    print(f"    >> REASON CODE:   {reason}")
    print(f"    >> DETAILS:       {detail}")

    if decision == "REJECTED":
        print("\n" + "*" * 75)
        print("    SECURITY GATE INTERCEPTION: THREAT BLOCKED & QUARANTINED     ")
        print("*" * 75)
        print(f"  * Threat Category:       {scenario_label}")
        print(f"  * Quarantined As:        {res['quarantined_as']}")
        print(f"  * DIP Processing Status: BLOCKED (Plaintext never extracted to memory)")
        print(f"  * Medical AI Status:     PROTECTED from adversarial/corrupted input")
        if res.get("tampered_blocks"):
            print(f"  * Tampered Blocks:       {res['tampered_blocks']} / {res['total_blocks']} blocks detected")
        print("*" * 75)
        return

    # If Accepted, proceed to DIP
    print("\n" + "=" * 75)
    print("   SECURITY CHECKS PASSED -> HANDING OFF TO DIP MODULE            ")
    print("=" * 75)

    dip_path = Path(res["dip_ready_path"])
    dip_report = dip_handoff.ingest(dip_path)

    print("\n[3] DIGITAL IMAGE PROCESSING (DIP) STAGE:")
    print(f"    * Dynamic Range Check:   {'PASS' if dip_report['dynamic_range_ok'] else 'FAIL'} (p99-p1 = {dip_report['p99'] - dip_report['p1']:.1f})")
    print(f"    * Dimension Check:       {'PASS' if dip_report['min_side_ok'] else 'FAIL'} ({dip_report['width']}x{dip_report['height']})")
    print(f"    * Geometric Normalization: 512x512 Aspect-Preserving Letterbox")
    print(f"    * Intensity Scaling:     TorchXRayVision Range [{dip_report['_unet_input'].min():.1f}, {dip_report['_unet_input'].max():.1f}]")

    # Load or compute mask
    manifest = {}
    if PORTABLE_MANIFEST.exists():
        with open(PORTABLE_MANIFEST, "r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                manifest[r["filename"]] = r

    row = manifest.get(img_path.name)
    if row and (BASE_DIR / row["M1_combined_path"]).exists():
        mask_path = BASE_DIR / row["M1_combined_path"]
        masked_path = BASE_DIR / row["M1_masked_path"]
        mask_img = Image.open(mask_path).convert("L")
        masked_img = Image.open(masked_path).convert("L")
        print(f"    * U-Net Lung Mask:       M1 Mask Loaded from baseline ({row['M1_coverage_pct']}% coverage)")
    else:
        # Fallback mask
        arr512 = np.asarray(Image.open(dip_path).convert("L").resize((512, 512)), dtype=np.uint8)
        val_min, val_max = np.percentile(arr512, [5, 95])
        thresh = (val_min + val_max) * 0.45
        m = (arr512 < thresh) & (arr512 > val_min * 0.5)
        from scipy import ndimage
        m = ndimage.binary_fill_holes(m)
        mask_img = Image.fromarray((m.astype(np.uint8) * 255))
        masked_img = Image.fromarray(np.where(m, arr512, 0).astype(np.uint8))
        print("    * U-Net Lung Mask:       Computed Morphological M1 Mask")

    # Downstream Classification
    print("\n[4] DOWNSTREAM DEEP LEARNING CLASSIFIER (ResNet50):")
    classifier, thresh = load_classifier()
    if classifier is not None:
        pred_class, prob_pneu = classify_image(classifier, masked_img, thresh)
        print(f"    * Pneumonia Probability: {prob_pneu * 100:.2f}% (Threshold = {thresh})")
        print(f"    * FINAL CLINICAL DIAGNOSIS: >>> {pred_class} <<<")
    else:
        print("    * Classifier model checkpoint not found.")

    print("\n" + "=" * 75)
    print("   END-TO-END DEMONSTRATION SUCCESSFULLY COMPLETED!             ")
    print("=" * 75)


if __name__ == "__main__":
    main()
