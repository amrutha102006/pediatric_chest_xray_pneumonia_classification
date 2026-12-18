.# COMA (Bayesian optimisation) + CN security module: results and run guide

Prepared 16 Nov 2026 from the handover folder `D:\pneumonia_mega_project_HANDOVER`.
**Status labels:** *Executed* = actually run on your data; *Recorded* = taken from your notebook or saved files; *Pending (GPU)* = code is ready and tested, but the result does not exist yet.

---

## 1. What was done and what is still pending

| Item | Status |
|---|---|
| Bayesian optimisation pipeline for Exp B and Exp C (Optuna TPE + median pruning, validation-only selection, single final test pass) | Code complete. Smoke-tested end to end on a 32-image subset of your data |
| Full Bayesian optimisation runs for Exp B and Exp C | **Pending (GPU).** No GPU was available to me (2 CPU cores, 3–7 GB RAM) |
| Cache of all 5,267 images and M0 masks used by the optimiser (`experiments/bayes_opt/cache512`, 670 MB) | Executed. This saves you about 20 minutes before the first trial |
| Mask-quality audit of M0 and M1 for all 5,267 images | Executed |
| Exp C threshold calibration on validation, then applied to saved test probabilities | Executed (no new test inference) |
| Research-question analysis from saved outputs | Executed |
| CN security module (watermark → encrypt → sign → verify → decrypt → DIP hand-off or quarantine) | Executed. 60 of 60 packages decided correctly |

## 2. How the optimisation works (COMA box of the architecture)

**Objective:** validation MCC at threshold 0.5, plus 0.01 × validation ROC-AUC to break ties. The tie-breaker matters because validation MCC is close to saturated: Exp B reached 0.97 on validation. The test split is never loaded in `optimize.py`.

**Search space (both experiments).** These are the classifier-training and DIP settings:
- `lr` (1e-5–5e-4, log scale) and `weight_decay` (1e-6–5e-2)
- `batch_size` (8, 16 or 32) and `label_smoothing` (0–0.2)
- `class_weight_power`: the class weights are inverse frequency raised to this power, from 0 to 1
- `dropout` (0–0.5), `freeze` (none / stem / layer1 / layer2) and `cosine` LR schedule

There is also augmentation aimed at the acquisition shift your audits found (size, framing and brightness differ between splits):
- `rotation_deg` and `scale_min` (random crop scale)
- `intensity_jitter` and `hflip`

**Exp B only:** `geometry` = direct resize or letterbox. This is the preprocessing selection your geometry audit called for.

**Exp C only:** post-processing of the raw U-Net masks (M0). This is the segmentation part of the search:
- `min_component_frac` and `close_radius`
- `convex_hull` per lung and `dilate_px` (0–16 px at 512 scale)
- `outside_alpha`: 0 gives the hard M1-style mask, larger values keep some faint context outside the lungs
- `outside_fill` (zero or lung mean)

These were chosen because of the failures found in §4 (Q5): on opacified pneumonia lungs the U-Net drops the diseased region.

**Trial 0 is always your recorded baseline configuration**, so the search starts from your current setting and is compared against it. The study is logged to a plain journal file (no SQLite, which Windows Application Control blocks on this laptop), so an interrupted run resumes where it stopped.

**`final_eval.py`** then:
1. retrains the frozen configuration for 10 epochs (one or more seeds)
2. selects the checkpoint by validation MCC
3. calibrates the decision threshold on validation only (maximise MCC subject to validation sensitivity ≥ 0.99)
4. runs the test set **once**

It writes every output on your checklist: all metrics at 0.5 and at the calibrated threshold, confusion matrices, ROC and PR curves, loss curves, best epoch, per-image probabilities, the misclassified list, subgroup performance and timing. For Exp C it also writes the segmentation panel (original, right, left, combined, overlay, M1 masked, optimised mask, optimised overlay, optimised masked) and per-image M1 vs optimised coverage.

`--params baseline` re-runs your recorded settings in the same code, so the comparison is not confounded by code differences. The pipeline's M1 rule matches your saved M1 coverage to within 0.03 percentage points.

### Run it (on the laptop with the RTX 5050)

**Recommended:** open `COMA_Bayesian_Optimization_LocalGPU.ipynb` in Colab connected to your local runtime and run it top to bottom.

The code needs only numpy, scipy, Pillow, matplotlib, torch, torchvision and optuna. It does **not** use pandas, scikit-learn or scikit-image, because pandas is broken in the `pneumonia_resnet50` environment.

The same engine can also run from the command line:

```bat
cd /d D:\pneumonia_mega_project_HANDOVER\coma_cn_deliverables
pip install optuna
python -m bayes_opt.optimize   --root .. --experiment B --trials 15 --epochs 5
python -m bayes_opt.optimize   --root .. --experiment C --trials 20 --epochs 5
python -m bayes_opt.final_eval --root .. --experiment B --params baseline --seeds 42 43 44
python -m bayes_opt.final_eval --root .. --experiment B --params best     --seeds 42 43 44
python -m bayes_opt.final_eval --root .. --experiment C --params baseline --seeds 42 43 44
python -m bayes_opt.final_eval --root .. --experiment C --params best     --seeds 42 43 44
python -m bayes_opt.mask_quality --root .. --params ..\experiments\bayes_opt\fast\experiment_C\best_params.json
```

Results go to `experiments\bayes_opt\fast\experiment_B|C\`. If the image-preparation step fails on Windows, add `--workers 1`.

## 3. Master comparison table (test set, n = 624, threshold 0.5)

| Metric | Full-image baseline (Exp B) | Segmented model (Exp C) | Optimised segmentation |
|---|---|---|---|
| Accuracy | 0.8045 | 0.8926 | Pending (GPU) |
| Balanced accuracy | 0.7410 | 0.8577 | Pending (GPU) |
| Precision | 0.7638 | 0.8549 | Pending (GPU) |
| Sensitivity | 0.9949 | 0.9974 | Pending (GPU) |
| Specificity | 0.4872 | 0.7179 | Pending (GPU) |
| F1 | 0.8641 | 0.9207 | Pending (GPU) |
| MCC | 0.5999 | 0.7793 | Pending (GPU) |
| ROC-AUC | 0.9500 | 0.9646 | Pending (GPU) |
| TN / FP / FN / TP | 114 / 120 / 2 / 388 | 168 / 66 / 1 / 389 | Pending (GPU) |

Both recorded columns were checked against source: Exp B against notebook cell 75, and Exp C against `experiment_C_final_test_metrics.json` and the saved per-image audit.

### Threshold calibration only (one COMA component, not the full optimisation)

| Run | Threshold (validation-chosen) | Test MCC | Specificity | FP | FN |
|---|---|---|---|---|---|
| Exp B, recorded in notebook cell 77 | 0.85 (max validation MCC) | 0.6914 (from 0.5999) | 0.6068 | 92 (from 120) | 2 |
| Exp C, pre-set rule (validation sensitivity ≥ 0.99) | 0.50, so no change | 0.7793 | 0.7179 | 66 | 1 |
| Exp C, looser rule (validation sensitivity ≥ 0.98), *exploratory* | 0.575 | 0.7954 | 0.7393 | 61 | 1 |

The 0.98 row is exploratory: I looked at the test result of both rules, so it must not be reported as a pre-specified result. **Calibration can only help a little for Exp C.** Most of its false positives get a probability close to 1.0 (see `fig_expC_normal_prob_shift.png`). No threshold separates them without losing pneumonia cases. That is why the full search targets geometry, augmentation and mask post-processing rather than the threshold alone.

## 4. Research questions

**Q1. Does segmentation improve classification?** Yes, on this test set and with one seed per model. Compared with Exp B, Exp C improved:
- accuracy 0.8045 → 0.8926
- balanced accuracy 0.7410 → 0.8577
- F1 0.8641 → 0.9207
- MCC 0.5999 → 0.7793
- ROC-AUC 0.9500 → 0.9646

**Confound:** Exp C changed two things at once. It added the mask **and** letterbox geometry (Exp B used direct resize), and it also used batch size 8, weight decay 1e-4 and no flips. Your full-image letterbox run (notebook cell 105) reached MCC 0.6638. So part of the gain comes from geometry, and the part from the mask alone is roughly 0.66 → 0.78. Report it that way.

**Q2. Does it reduce false pneumonia predictions?** Yes. False positives dropped from 120 to 66 and specificity rose from 0.487 to 0.718 (`fig_confusion_B_vs_C.png`). The remaining false positives are concentrated in the NORMAL2- images: 53 of 165 are wrong (32%), against 13 of 69 for the IM- images (19%). They are also concentrated in small images. The FP rate by original-area quartile is 56% → 36% → 16% → 5% for Exp C, against 85% → 48% → 40% → 33% for Exp B (`fig_fp_by_area.png`). The size association is weaker after segmentation but has not gone away.

**Q3. Does it preserve pneumonia detection?** Yes. Sensitivity went from 0.9949 to 0.9974, and false negatives from 2 to 1. Exp B missed `person153_bacteria_726.jpeg` (probability 0.46) and `person154_bacteria_728.jpeg` (probability 0.05). Exp C catches the first (probability 0.999). It still misses the second, though with a much higher score (0.42), so that image is now close to the threshold. Bacterial: 1 error in 242. Viral: 0 errors in 148.

**Q4. Does the model focus on lung regions?** In Exp C the classifier can only see pixels inside the lung mask, which is true by construction (hard mask, outside = 0). `results/segmentation_outputs_typical.png` shows the original, right, left, combined, overlay and masked X-ray. This shows where the model *can* look, not where it *does* look. To show attention you would need Grad-CAM on the Exp C checkpoint, which is not done yet.

**Q5. Are the masks anatomically reasonable?** Mostly, on the descriptors below. There are no reference masks, so **no Dice or IoU is reported**: these are plausibility flags for visual review, not accuracy. M1 results over all 5,267 images:
- **Empty masks:** 0.
- **Mean coverage:** 42.2% for NORMAL and 39.8% for PNEUMONIA.
- **Morphology** (M0 → M1):
  - fragmented masks: 613 → 133
  - mean left-lung components in PNEUMONIA: 1.46 → 1.15
- **Images with at least one flag** (M0 → M1):
  - NORMAL: 137 → 87
  - PNEUMONIA: 1,073 → 746
- **The flags are strongly class-dependent:**
  - coverage < 25%: 141 PNEUMONIA vs 3 NORMAL
  - L/R imbalance > 2.5: 61 PNEUMONIA vs 0 NORMAL
  - missing lung: 3 PNEUMONIA vs 0 NORMAL

`results/segmentation_failure_examples.png` shows the cause: on opacified lungs the U-Net leaves out the consolidated region, so the masked image can lose the very pathology it should keep. There are two consequences. First, mask *shape* differs by class, which is a possible shortcut for the classifier. Second, this is why the Exp C search includes dilation, convex hull and a soft outside mask.

**Q6. Does segmentation generalise (validation vs test)?** Only partly.
- Exp B: validation MCC 0.9697 vs test 0.5999.
- Exp C: validation MCC 0.9235 vs test 0.7793. The gap is smaller, but still large.

The gap is almost entirely NORMAL false positives: the validation FP rate is 8.8% and the test rate is 28.2%. This matches the geometry and acquisition shift in your audits. Validation does not represent the test NORMAL population well, so **validation-tuned optimisation may not transfer**. Run the final comparison with 3 seeds.

**Q7. Does it work across image groups?** Not evenly (Exp C test accuracy by group):
- NORMAL2-: 0.679
- IM-: 0.812
- bacterial: 0.996
- viral: 1.000

On validation the same groups score 0.875, 0.971, 0.993 and 0.989. Files: `expC_test_subgroups.csv` and `expC_val_subgroups.csv`.

**Q8. Is the improvement worth the computational cost?**
- **Segmentation:** your full U-Net run wrote all 5,267 × 7 outputs in 38.6 min (from file timestamps), about 0.44 s per image on the RTX 5050, including morphology and saving.
- **Classifier training:** the epoch time is about the same for both, roughly 131–135 s.
- **Gain:** at roughly half a second extra per image, Exp C cut false positives by 45% (120 → 66) without losing sensitivity. That looks worth it for screening.

Classification-only inference time per image was not recorded. `final_eval.py` now logs it.

**Q9. Does optimisation improve segmentation?** **Pending (GPU).** `mask_quality.py --params best_params.json` will give the before/after descriptor table, and `final_eval.py` will give the optimised mask, overlay and masked panels. Again, no Dice or IoU without reference masks.

**Q10. Does optimisation improve the final classifier?** **Pending (GPU).** It will fill column 3 and the baseline-vs-optimised comparison at matched seeds.

## 5. CN security module (`security_module/`)

Flow: **watermark → SHA-256 → AES-256-GCM encrypt (header as AAD) → Ed25519 sign → transmit** → gate checks:
1. signature
2. GCM tag
3. replay / freshness
4. block watermark
5. hash

If every check passes, the gate writes the decrypted image to `dip_inbox/` together with its metadata. `dip_handoff.ingest()` then runs the quality checks and builds the 512 letterbox U-Net input. If any check fails, the plaintext is discarded, the package goes to `quarantine/`, and a reason code is written to `audit_log.jsonl`.

The watermark is a keyed, fragile, 8×8 block LSB HMAC. It **localises** tampering and catches an insider who holds the transport and signing keys but not the watermark key.

**Demo on 6 of your test X-rays** (`python -m security_module.run_demo --images <folder> --out <folder>`): **60 of 60 packages decided correctly.** All 6 clean packages were accepted and all 54 attacked packages were rejected:

| Attack | Gate result |
|---|---|
| ciphertext bit flip | SIGNATURE_INVALID |
| header edited | SIGNATURE_INVALID |
| ciphertext edited and re-signed | DECRYPTION_FAILED_TAMPERED |
| insider pixel edit (64×64 patch) | TAMPERING_DETECTED, localised (81 of 38,048 blocks) |
| insider copy-move | TAMPERING_DETECTED |
| JPEG re-save | WATERMARK_MISSING_OR_INVALID |
| un-watermarked original substituted | WATERMARK_MISSING_OR_INVALID |
| replay | REPLAY_DETECTED |
| unknown sender | UNKNOWN_SENDER |

**Overhead:**
- Watermark PSNR: 51.2 dB (at most ±1 grey level).
- Protect time: about 287 ms per image. Gate time: about 314 ms per image (CPU).
- Package size: about 53% above a lossless PNG. Most of that comes from base64 transport and the LSB noise reducing PNG compression.

**Limitations:**
- Keys are generated in-process for the demo. Production would need a key store or KMS and certificate-based sender identities.
- TLS is still required for the network hop.
- LSB watermarking needs lossless transport. JPEG is rejected by design.
- The effect of ±1 grey-level changes on the classifier has not been measured. It should be checked on the validation set.

## 6. Files

- `bayes_opt/`: `optimize.py` and `final_eval.py` (need torch); `mask_quality.py` and `data_ops.py` (torch-free); `common.py` (shared training code).
- `security_module/`: `secure_channel.py`, `watermark.py`, `dip_handoff.py`, `run_demo.py`.
- `results/analysis/`: figures, metrics JSON, subgroup CSVs and the misclassified list.
- `results/security_demo/`: per-package results, summary and figure.
- `results/segmentation_*.png`: segmentation panels.
- `experiments/bayes_opt/mask_quality/`: per-image and summary mask-quality CSVs.
- `experiments/bayes_opt/cache512/`: optimiser cache (safe to delete; rebuilds automatically).
- `work/`: helper scripts and the smoke-test tarball (safe to delete).
