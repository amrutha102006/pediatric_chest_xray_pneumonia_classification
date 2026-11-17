# Experiment A vs Experiment B: Preprocessing Comparison

## 1. Objective

Compare two preprocessing strategies for pediatric chest X-ray
pneumonia classification using the same ResNet50 architecture.

- Experiment A: Direct resize to 224 x 224.
- Experiment B: Aspect-preserving letterbox resize to 224 x 224.

## 2. Experimental configuration

Both experiments used:

- ResNet50 with ImageNet pretrained weights (IMAGENET1K_V2).
- Full model fine-tuning.
- Input size: 224 x 224.
- Batch size: 8.
- Epochs: 10.
- Optimizer: AdamW.
- Learning rate: 0.0001.
- Weighted CrossEntropyLoss.
- CUDA mixed precision (FP16).
- Best checkpoint selected using validation MCC.
- Frozen candidate-disjoint train/validation/test split.

Dataset:
- Train: 3977 images.
- Validation: 666 images.
- Test: 624 images.

## 3. Training results

| Metric | A: Direct resize | B: Letterbox |
|---|---:|---:|
| Best epoch | 6 | 7 |
| Best validation MCC | 0.969653 | 0.973499 |

## 4. Test performance at threshold 0.50

| Metric | A: Direct resize | B: Letterbox |
|---|---:|---:|
| Accuracy | 0.8045 | 0.8349 |
| Balanced accuracy | 0.7410 | 0.7808 |
| Precision | 0.7638 | 0.7923 |
| Sensitivity | 0.9949 | 0.9974 |
| Specificity | 0.4872 | 0.5641 |
| F1-score | 0.8641 | 0.8831 |
| MCC | 0.5999 | 0.6638 |
| ROC-AUC | 0.9500 | 0.9567 |

## 5. Confusion matrices

Experiment A:
- TN = 114
- FP = 120
- FN = 2
- TP = 388

Experiment B:
- TN = 132
- FP = 102
- FN = 1
- TP = 389

Net change:
- 18 fewer false positives.
- 1 fewer false negative.
- Specificity increased by 7.69 percentage points.
- MCC increased by approximately 0.064.

## 6. Prediction transition analysis

| Transition | Count |
|---|---:|
| Corrected by letterboxing | 37 |
| New false positives | 19 |
| False positives in both | 83 |
| Correct NORMAL in both | 95 |
| Correct PNEUMONIA in both | 388 |
| False negative in both | 1 |
| False negative corrected | 1 |

Letterboxing corrected 37 original false positives but introduced
19 new false positives. A total of 83 false positives persisted.

## 7. False-positive subgroup analysis

| Feature | Persistent FP (83) | Corrected FP (37) | New FP (19) |
|---|---:|---:|---:|
| Median area | 1,563,660 | 3,185,499 | 2,202,730 |
| Median aspect ratio | 1.470 | 1.212 | 1.384 |
| Median brightness | 124.722 | 132.608 | 120.291 |
| Median contrast | 60.146 | 59.514 | 61.989 |
| Median sharpness proxy | 149.854 | 129.921 | 117.170 |
| Median A probability | 0.997 | 0.830 | 0.108 |
| Median B probability | 0.996 | 0.069 | 0.913 |

These descriptive differences suggest that the effect of letterboxing
varies across image groups. They do not establish causation.

## 8. Findings

1. Letterboxing achieved better test performance than direct resizing
   in this experimental run.
2. The largest improvement was in NORMAL-class specificity.
3. Pneumonia sensitivity remained very high.
4. Letterboxing corrected some errors but introduced new ones.
5. A substantial group of 83 NORMAL images remained false positives
   under both preprocessing strategies.
6. Earlier geometry audits found substantial class-dependent image
   size differences and an association between smaller test NORMAL
   images and higher pneumonia probabilities.

## 9. Limitations

- Only one training run per preprocessing strategy has been completed.
- Random-seed variability has not been measured.
- The test set contains the original test records, including documented
  duplicate images.
- Filename-derived candidate groups are not verified patient identities.
- Image geometry associations do not establish that the model uses
  image size as a shortcut.
- No external dataset validation has been performed.
- Threshold 0.50 was used for this comparison; no test-set threshold
  optimization was performed.

## 10. Decision

Retain Experiment A as the direct-resize baseline.

Select Experiment B as the preferred preprocessing candidate for
further investigation, not as a conclusively proven superior model.

Preserve both checkpoints and prediction files.

Recommended next steps:
1. Inspect the 83 persistent false positives.
2. Repeat the preprocessing comparison using another training seed.
3. Investigate image acquisition and model shortcut behaviour.
4. Continue to the segmentation experiment only after documenting
   the baseline comparisons.

## 11. Result locations

Experiment A:
- checkpoints/best_resnet50.pth
- training_logs/training_history.csv
- test_outputs/test_metrics.json
- test_outputs/test_predictions.csv

Experiment B:
- letterbox/checkpoints/best_resnet50_letterbox.pth
- letterbox/training_logs/training_history_letterbox.csv
- letterbox/test_outputs/test_metrics_letterbox.json
- letterbox/test_outputs/test_predictions_letterbox.csv
- letterbox/test_outputs/direct_vs_letterbox_prediction_comparison.csv
