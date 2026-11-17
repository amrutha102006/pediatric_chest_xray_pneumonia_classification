# Pneumonia Project — Handover Guide

## 1. Purpose

This folder contains the project data, segmentation outputs, experiment records, and classification notebook required to continue the chest X-ray pneumonia project, particularly the U-Net segmentation optimization work.

## 2. Dataset

Location: `data/chest_xray/`

Contains the original chest X-ray dataset, with 5,856 images organized by:
- train / val / test
- NORMAL / PNEUMONIA

The corrected experimental subset contains 5,267 images. Its split assignments are defined by the corrected split manifests.

## 3. Corrected split manifests

Location: `experiments/pneumonia_corrected_grouped_baseline/manifests/`

Files:
- `corrected_split_manifest_local.csv`
- `corrected_split_manifest.csv`

These record the corrected dataset split. Do not independently reshuffle the dataset when reproducing the experiments.

## 4. U-Net segmentation outputs

Location: `experiments/baseline_2_unet/results/full_dataset/`

Important folders:
- `M0/` — baseline segmentation outputs
- `M1/` — refined segmentation outputs
- `M1/masked_images/` — final masked X-rays used in the classification experiment

The M1 masked dataset contains 5,267 images.

## 5. Segmentation manifests

Two full-dataset manifests are included:

- `full_segmentation_manifest.csv` — original experiment manifest, containing the original absolute paths.
- `full_segmentation_manifest_PORTABLE.csv` — portable version using paths relative to this project folder.

The portable manifest contains 5,267 records and maps each original X-ray to its corresponding M0 and M1 segmentation outputs.

The original manifest should be preserved as the experiment record.

## 6. Classification notebook

Location: `notebooks/corrected_dataset_resnet50.ipynb`

This is the copied corrected-dataset ResNet50 notebook.

Check and update any machine-specific paths or environment settings before running it on another computer.

## 7. Important instructions

1. Keep the original X-ray dataset unchanged.
2. Preserve the corrected split manifests.
3. Do not overwrite the original segmentation outputs.
4. Use the portable segmentation manifest when accessing files on another computer.
5. Set the project root to the location of this folder on the new computer.
6. Verify dependencies and paths before rerunning experiments.

## 8. Verification status

- Original dataset copied: 5,856 images.
- Corrected segmentation manifest: 5,267 records.
- Successful segmentation records: 5,267.
- Missing original images in the handover: 0.
- Missing M1 masked images in the handover: 0.
- Portable manifest created: 5,267 records.
- Old absolute paths in the checked portable manifest columns: 0.

These checks verify file presence and manifest mapping. They do not independently establish segmentation quality or guarantee that every experiment can be reproduced without environment setup.
