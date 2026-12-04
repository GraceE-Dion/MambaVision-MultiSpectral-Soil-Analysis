### MTSU Smart Sensing and Automation Laboratory · Lambda GPU Cluster

This repository documents an experimental pipeline for soil moisture classification and laser-region detection using Vision Transformer (ViT-Base) and YOLOv8s architectures.

The study uses 902 images from five soil-moisture image collections, representing 11 moisture classes (Level 0 through Level 10). The dataset comprises 632 training images, 180 validation images and 90 test images.

The experimental workflow includes whole-image classification, laser-region classification, noise-augmented training, class-weighted loss evaluation, object detection, cross-split similarity analysis and source-stratified performance assessment.

The folder provides the training and evaluation scripts, experimental configurations, performance results and supporting audit documentation to support transparency and reproducibility.

All reported performance metrics correspond to the specified image-level dataset partition. The study does not establish generalization to independent physical soil samples.

All numbers below come from the run logs (`provenance/gate3_logs`), `run_status.csv` and the audit outputs. Each statement is marked in the text as measured, read from a script, or not established. Phase numbers are internal labels; descriptive configuration names are given first.

**Contents:** [1 Purpose and scope](#1-purpose-and-scope) · [2 Dataset](#2-dataset) · [3 Methods](#3-methods) · [4 Environment](#4-computational-environment) · [5 Results](#5-results) · [6 Apparent laser color](#6-apparent-laser-colour-by-source-script-70) · [7 Provenance and verification](#7-experimental-provenance-and-verification) · [8 Reproducing the experiments](#8-reproducing-the-experiments) · [9 Limitations](#9-limitations)

---

## 1. Purpose and Scope

**Question.** How well can moisture level (11 levels, Level_0 to Level_10) be predicted from laser-reflection imagery across five image collections, using a Vision Transformer classifier (ViT-Base) and a YOLOv8s detector?

**Scope.** The study uses five defined image collections and preserves each image's recorded train, validation and test assignment. No new random split was made. The experiments were run on the MTSU Lambda GPU cluster. The 17 run-plan scripts were copied from the project's script set with only the dataset paths changed (Section 7). Additional scripts handle workspace construction, controlled execution, the originals-only laser-region experiment, the supplementary audits and figure generation (Section 8).

**What the results establish.** Classification and detection performance on a specified five-source, image-level partition (632 / 180 / 90). They do not demonstrate generalization to independent physical soil samples (Section 9).

---

## 2. Dataset

### 2.1 Composition

| Source (Roboflow ID) | Images | Test images | Apparent laser color (Section 6) |
| :--- | ---: | ---: | :--- |
| `soil-moisture-v4` | 351 | 35 | blue |
| `soil-moisture-v4-uv` | 202 | 20 | blue |
| `soil-moisture-v4-ir` | 149 | 15 | blue |
| `soil-moisture-ir` | 100 | 10 | violet |
| `soil-moisture-5sagf` | 100 | 10 | blue |
| **Total** | **902** | **90** | |

**Split: 632 train / 180 validation / 90 test.** Each image keeps the train, validation or test assignment recorded for it in the consolidated master dataset; no new random split was made. The image-level partition is the unit of evaluation (Section 9).

The workspace builder (`61_build_five_source_workspace.py`) selects the five collections by source prefix in the file name. It verified the retained per-class counts against the recorded expected counts (Section 2.2), confirmed that no file from any other collection exists in the workspace, confirmed that the ViT and YOLO datasets hold the same images per split with matching class labels, and hash-verified every copied file against its source.

### 2.2 Images per moisture level (originals)

| Level | Train | Validation | Test |
|---|---:|---:|---:|
| 0 | 32 | 12 | 8 |
| 1 | 53 | 23 | 10 |
| 2 | 78 | 17 | 15 |
| 3 | 57 | 15 | 8 |
| 4 | 108 | 30 | 14 |
| 5 | 104 | 28 | 8 |
| 6 | 42 | 12 | 10 |
| 7 | 42 | 14 | 4 |
| 8 | 58 | 11 | 5 |
| 9 | 32 | 4 | 4 |
| 10 | 26 | 14 | 4 |
| **Total** | **632** | **180** | **90** |

One test image equals 1.11 percentage points of accuracy. Several levels have 4 test images, so per-class results are coarse.

### 2.3 Derived datasets

- **Whole-image ViT dataset** (`Master_Soil_Moisture`): the 902 images.
- **Laser-region crops** (`Master_Laser_Crops`): crops of the annotated laser region. The workspace copied the matching files from the consolidated master laser-crop dataset and did not regenerate them. The training folder also holds two pre-generated noise copies of each original training crop, giving 1,896 training files (632 originals plus 1,264 noisy copies). Validation and test crops are never augmented.
- **Originals-only crops** (`Master_Laser_Crops_Originals`, script 66): symlinks to the 632 / 180 / 90 original crops only. See Section 5.1.
- **YOLO dataset** (`Master_YOLO`): the same 902 images with box labels and a `data.yaml`.

### 2.4 Label consistency

Roboflow and the Hugging Face `imagefolder` loader assign class indices by sorting folder names as text, which places `10` before `2`. Every training and evaluation script rebuilds the numeric mapping from the folder names (`hf_to_correct`) before use. The class-weight audit (script 20) reads folder names directly from disk and is not affected.

---

## 3. Methods

### 3.1 Preprocessing (read from the scripts; the workspace used the existing crops and noise copies and did not regenerate them)

**Bounding-box crop (`12_laser_crop_pipeline.py`, run when the master dataset was built).** The first line of each YOLO label file is used. The annotated rectangle is padded by 0.05 in normalized units on each side (separately in x and y, so not equal in pixels), truncated to integers and clipped to the image. Crops keep the padded rectangle's aspect ratio and vary in size. If both annotated width and height are at least 0.95 of the image, the whole image is returned. Whether any five-source image has more than one box has not been checked. The distribution of crop sizes for the five-source set has not been computed.

**Noise copies (`15_noise_augmentation.py`, run when the master dataset was built; training originals only).** Two copies per training original, saved as .jpg: (1) random flip plus Gaussian noise (mean 0, standard deviation 25, clipped to 0 to 255); (2) random flip plus salt-and-pepper noise with parameter 0.05. The salt-and-pepper implementation samples approximately 7.5% of image positions for salt and 7.5% for pepper, with replacement. Consequently the nominal parameter of 0.05 does not correspond to exactly 5% of unique pixels being modified; the realized proportion was not measured (derived from the code). No random seed is set in script 15, so the copies cannot be reproduced exactly by running it again. The experiments therefore used the existing copies and did not regenerate them.

**On-the-fly transforms (training split only).**

| Configuration | Script | Transforms |
|---|---|---|
| Whole-image, no augmentation | 09c | none |
| Whole-image, on-the-fly augmentation | 09 | horizontal flip p 0.5; vertical flip p 0.5; rotation up to 15 degrees; color jitter (brightness 0.3, contrast 0.3, saturation 0.2, hue 0.1); random resized crop to 224 (scale 0.7 to 1.0, aspect ratio 0.8 to 1.2); Gaussian blur (kernel 3, sigma 0.1 to 2.0); random sharpness adjustment (factor 2, p 0.3) |
| Laser-region, originals only | 13 | none |
| Laser-region, noise-augmented (with and without class weights) | 22, 23 | horizontal flip p 0.5; vertical flip p 0.5; rotation up to 15 degrees; color jitter (same values); random resized crop to 224 (scale 0.8 to 1.0, aspect ratio at the torchvision default 3/4 to 4/3); no blur, no sharpness |

**Resizing and normalization.** Every ViT image passes through `ViTImageProcessor.from_pretrained('google/vit-base-patch16-224-in21k')` with no overrides. The saved processor of the corrected laser-region model (the only one inspected) shows resize to 224 by 224 (bilinear), rescale by 1/255, and normalization with mean (0.5, 0.5, 0.5) and standard deviation (0.5, 0.5, 0.5). Images are converted to RGB first. There is no aspect-ratio-preserving resize and no center crop.

### 3.2 ViT classification

| Item | Setting |
|---|---|
| Backbone | `google/vit-base-patch16-224-in21k`, new 11-class head, dropout 0.1 (hidden) and 0.1 (attention) |
| Optimizer | AdamW, learning rate 2e-5, weight decay 0.01, warmup 100 steps, cosine schedule |
| Epochs | 17 (whole-image, no augmentation), 25 (whole-image, augmented), 40 (all laser-region configurations) |
| Effective batch size | 16 for whole-image configurations; 32 for laser-region configurations |
| Label smoothing | 0.1 through the Trainer's default loss in every configuration except the class-weighted run (Section 3.2.1) |
| Initialization | Each run starts from the pretrained checkpoint; no run inherits another run's weights |
| Seeds | Whole-image (both configurations), the superseded first laser-region run and the originals-only laser-region run: single run each, seed 42 (the Trainer default; confirmed in the saved training arguments). Noise-augmented and class-weighted: five matched seeds (42, 123, 456, 789, 1024) |
| Checkpoint | Model after the final epoch. No checkpoint selection and no early stopping |

**Effective batch size.** The scripts set 16 per device for the laser-region configurations and no value for the whole-image ones (library default 8 per device). The saved training arguments of all 14 trained models confirm 16 and 8 per device, with gradient accumulation 1, no dropped last batch and no automatic batch-size search. Training logs give 40 steps per epoch for 632 whole images (effective batch 16), 20 steps per epoch for 632 originals-only crops and 60 steps per epoch for the 1,896-image set (effective batch 32). Of the device counts 1, 2, 3, 4 and 8, only two devices reproduces the logged step totals in every run. The two-GPU count is therefore derived from the saved arguments and the step counts; it was not logged, and the parallelization strategy was not recorded. The host has two RTX 3090 GPUs. Consequently the 100 warmup steps cover about 2.5 epochs for the whole-image runs, 5 epochs for the originals-only laser-region run and about 1.7 epochs for the 1,896-image runs.

**Checkpoint rule.** In every ViT training script `save_strategy="no"` and `load_best_model_at_end=False`; the model is written once after the last epoch. The settings `metric_for_best_model` and `greater_is_better` are present but have no effect. Validation accuracy is logged each epoch but is not used for selection. The test set is not used for any selection.

#### 3.2.1 Loss formulations and label smoothing

- **Noise-augmented configuration:** the Trainer's default cross-entropy with label smoothing 0.1.
- **Class-weighted configuration:** a custom `compute_loss` builds `CrossEntropyLoss(weight=class_weights)`. The argument `label_smoothing_factor=0.1` is still set but the custom loss replaces the Trainer's default path, so label smoothing is not applied. This is from reading script 23; it was not tested by a run.

The two configurations therefore differ in more than class weighting: one is "label smoothing without weights", the other "weights without label smoothing". Their comparison cannot isolate the effect of class weighting.

Cluster verification (November 4, 2026): the saved `training_args.bin` of all 14 trained ViT models reports `label_smoothing_factor` 0.1. The installed `trainer.py` builds the label smoother (line 544) and its default `compute_loss` applies it when the batch has labels (lines 2108 to 2142). Not shown: the condition on lines 542 to 546, and no log records the smoothed loss directly.

#### 3.2.2 Class weights (class-weighted configuration)

Weight for class i = total / (11 x count_i), computed at run time from the training folder (1,896 files). Because every original has exactly two noisy copies, every count is three times the original count, so the weights equal those from the 632 originals. The seed-42 run log confirms the counts `[96, 159, 234, 171, 324, 312, 126, 126, 174, 96, 78]`. Weights (Levels 0 to 10): 1.7955, 1.0840, 0.7366, 1.0080, 0.5320, 0.5524, 1.3680, 1.3680, 0.9906, 1.7955, 2.2098. They are not normalized to a mean of 1.

### 3.3 YOLOv8s detection

| Item | Setting |
|---|---|
| Model | YOLOv8s, pretrained `yolov8s.pt`, 11 classes |
| Training | up to 50 epochs, image size 640, batch 16, lr0 0.001, weight decay 0.0005, one GPU |
| Configurations | **Baseline** (script 32): seed 0, patience 10. **Baseline replicate** (script 38): seed 1, otherwise identical. **Modified augmentation** (script 39): seed 0, patience 20, modified augmentation |
| Label smoothing | Omitted in all three. The installed `ultralytics` 8.4.171 treats it as deprecated and non-functional, so it is omitted identically across the three |
| Checkpoint | `best.pt`: the checkpoint with the highest validation fitness on the 180-image validation split. In the installed `ultralytics` 8.4.171 the detection fitness is mAP@0.50-0.95 alone (read from the installed source). Training-time validation used NMS IoU 0.7. The test split is not used for selection |
| Evaluation | test split, confidence 0.001, NMS IoU threshold 0.6, image size 640. mAP@0.50 and mAP@0.50-0.95 use the standard matching thresholds (0.50, and 0.50 to 0.95 in steps of 0.05) |

**Augmentation actually used** (effective arguments recorded after training):

| Setting | Baseline and replicate | Modified augmentation |
|---|---|---|
| hsv_h | 0.015 | 0.5 |
| hsv_s | 0.7 | 0.5 |
| hsv_v | 0.4 | 0.4 |
| flipud | 0.0 | 0.3 |
| fliplr | 0.5 | 0.5 |
| mixup | 0.0 | 0.2 |
| mosaic, scale, translate, degrees | 1.0, 0.5, 0.1, 0.0 | unchanged |

The baselines were not unaugmented: they used the Ultralytics default augmentation. The modified configuration changed four settings (hue up, saturation down, vertical flip, mixup) and the patience, so it is "modified augmentation", not "additional augmentation".

The `iou=0.6` argument is the non-maximum-suppression threshold, not the matching criterion for mAP.

**Training length and early stopping** (from each run's `results.csv` and training log). Epochs completed and best epoch: baseline replicate 47 and 37 (stopped by patience 10), baseline 39 and 29 (stopped by patience 10); modified augmentation 50 and 49 (patience 20, not triggered).

**Mosaic.** The Ultralytics `close_mosaic` setting was 10 in all three runs, so mosaic augmentation was disabled from epoch 41 in the runs that reached it: the baseline replicate for epochs 41 to 47 and the modified-augmentation run for epochs 41 to 50, which includes its selected checkpoint (epoch 49). The baseline stopped at epoch 39 and never reached it, and the selected checkpoints of the baseline and its replicate (epochs 29 and 37) were reached with mosaic enabled. The logs of the two runs that reached epoch 41 record the closing of the dataloader mosaic. Other recorded settings, identical in the baseline and modified runs: `copy_paste` 0, `shear` 0, `perspective` 0, `bgr` 0.

### 3.4 Statistics

- "±" values over five seeds are **sample** standard deviations (n - 1). Checked against the per-seed accuracies: 0.0241 (noise-augmented) and 0.0169 (class-weighted) with n - 1.
- Paired tests (script 25) pair by matched seed (five pairs, class-weighted minus noise-augmented) for accuracy, macro-F1 and balanced accuracy: paired t-test (`ttest_rel`) and Wilcoxon signed-rank (`wilcoxon`), default arguments, two-sided. No correction for multiple comparisons. With five pairs the smallest attainable two-sided Wilcoxon p-value is 0.0625, so that test cannot reach 0.05; it is reported as a consistency check only.
- Macro-F1 is the unweighted mean of the 11 per-class F1 scores (`zero_division=0`); balanced accuracy is the mean per-class recall.

### 3.5 Cross-split similarity audit (script 69, whole images only)

Each image is converted to grayscale, resized to 17 pixels wide by 16 high (Lanczos, aspect ratio not preserved), and a 256-bit horizontal difference hash is computed (a bit is 1 if a pixel is brighter than its left neighbour). Distance is the Hamming distance out of 256 bits. For each held-out image the nearest training image is found. Exact duplicates are checked separately with SHA-256. Only original (non-augmented) images are hashed. The 10-bit threshold is a convention for visually near-identical images and was not calibrated against known duplicate pairs.

---

## 4. Computational Environment

| Item | Specification |
|---|---|
| Hardware | NVIDIA RTX 3090, MTSU Lambda GPU cluster (ViT runs used two GPUs, derived from saved arguments and step counts, not logged; YOLO used one, device 0) |
| Environment | conda environment `vit_yolo`, Python 3.10 |
| Core packages | `torch` 2.5.1+cu121, `torchvision` 0.20.1+cu121, `transformers` 5.18.0, `ultralytics` 8.4.171 |

---

## 5. Results

All results are on the 90-image held-out test set. Single runs are marked.

### 5.1 ViT classification

| Configuration | Training data | Runs | Accuracy | Macro-F1 |
|---|---|---|---|---|
| Whole-image, no augmentation (Phase 1) | 632 whole images, 17 epochs | 1 | 100.00% (90/90) | 1.00 |
| Whole-image, on-the-fly augmentation (Phase 2) | 632 whole images, 25 epochs | 1 | 100.00% (90/90) | 1.00 |
| **Laser-region, originals only (Phase 3, corrected)** | 632 original crops, 40 epochs | 1 | **93.33% (84/90)** | 0.94 |
| Laser-region, noise-augmented (Phase 4A) | 1,896 crops, on-the-fly transforms | 5 seeds | 90.89% ± 2.41 | 91.69% ± 2.47 |
| Laser-region, noise-augmented, class-weighted loss (Phase 4B) | same data as above | 5 seeds | 90.67% ± 1.69 | 91.71% ± 1.28 |
| Superseded: first laser-region run | 1,896 crops (included noisy copies), no on-the-fly transforms | 1 | 90.00% (81/90) | 0.91 |

The superseded run is kept as a documented deviation. Script 13 reads the whole `Master_Laser_Crops` folder, which also holds the noise copies, so the first "no augmentation" run trained on 1,896 images, not 632. The originals-only run (script 66) restores the intended condition and is the laser-region baseline.

#### Whole-image result and the similarity audit

Both whole-image configurations reached 100% (90/90). A post hoc perceptual-hash audit (Section 3.5) found substantial visual similarity between training and held-out whole images:

- No byte-identical files across splits.
- 70 of 90 test images (77.8%) have a training image within 10 bits: all 35 v4, 15 v4-ir and 20 v4-uv test images (maximum 4 bits), and none of the 10 5sagf and 10 ir test images (median 24 and 26 bits).
- 28 of 90 test images and 50 of 180 validation images have a hash distance of 0.
- All 35 v4 test images have their nearest training image in another source (20 v4-uv, 15 v4-ir).
- A hash-only nearest-neighbour label rule classifies 90 of 90 test images (and 177 of 180 validation images) correctly, equal to the ViT result. The 20 5sagf and ir images are included in that 90.

The image-level partition therefore does not provide a strong test of generalization to visually independent samples. The whole-image accuracy is reported as performance under the evaluated partition, not as evidence of perfect generalization. Not established: that identical hashes mean identical pixels, that the same physical soil sample appears in several splits, or which cues the ViT uses. Side-by-side inspection of pairs has not been done. The laser-region crops were not audited, so the laser-region result is neither shown to be free of, nor shown to be affected by, near-duplicate effects. No sample-grouped split or retraining has been done.

#### Laser-region (originals only) detail

Per class (precision / recall / F1): Level 2 0.93 / 0.93 / 0.93; Level 3 0.78 / 0.88 / 0.82; Level 4 0.88 / 1.00 / 0.93; Level 5 0.80 / 0.50 / 0.62; all other levels 1.00. Six errors: Level 5 four (1 to Level 2, 1 to Level 3, 2 to Level 4), Level 2 one (to Level 3), Level 3 one (to Level 5).

Training behavior, descriptive only: validation accuracy rises over the first 8 epochs and stabilizes near 0.95 from about epoch 27; training loss ends at 1.15 and validation loss at 1.39, with validation loss above training loss from about epoch 12. The curves alone do not establish a mechanism.

### 5.2 Seed robustness and loss formulation

| Seed | Noise-augmented acc | Class-weighted acc | Noise-augmented macro-F1 | Class-weighted macro-F1 | Noise-augmented bal. acc | Class-weighted bal. acc |
|---|---|---|---|---|---|---|
| 42 | 0.8778 | 0.9000 | 0.8870 | 0.9139 | 0.8962 | 0.9189 |
| 123 | 0.9222 | 0.9111 | 0.9303 | 0.9168 | 0.9311 | 0.9250 |
| 456 | 0.8889 | 0.9000 | 0.8941 | 0.9117 | 0.8955 | 0.9136 |
| 789 | 0.9222 | 0.8889 | 0.9300 | 0.9047 | 0.9311 | 0.9120 |
| 1024 | 0.9333 | 0.9333 | 0.9430 | 0.9385 | 0.9424 | 0.9371 |
| **Mean ± SD** | 0.9089 ± 0.0241 | 0.9067 ± 0.0169 | 0.9169 ± 0.0247 | 0.9171 ± 0.0128 | 0.9192 ± 0.0219 | 0.9213 ± 0.0102 |

Paired tests (class-weighted minus noise-augmented, five pairs): accuracy mean difference -0.0022 (t = -0.2325, p = 0.8276); macro-F1 +0.0003 (p = 0.9803); balanced accuracy +0.0021 (p = 0.8039); Wilcoxon p = 1.0000 for all three. No consistent difference was detected. Five pairs give low power, so this is a "not detected" result, not evidence of no effect. Because the two configurations also differ in label smoothing (Section 3.2.1), any observed difference reflects the combined change in loss formulation, not class weighting alone.

The originals-only configuration achieved 93.33% accuracy in a single run, compared with 90.89% ± 2.41 percentage points across five seeds for the noise-augmented configuration. Because the originals-only configuration was not evaluated across matched seeds, this comparison does not establish whether noise augmentation improves or reduces classification accuracy.

Per class (mean over seeds): Level 3 recall 0.475 in both configurations (F1 0.593 and 0.571); Level 5 precision 0.551 and 0.542 (F1 0.664 and 0.662); Level 2 F1 0.860 and 0.871. Levels 0, 6 and 9 (the smallest training classes) reach recall 1.000 in every seed of both configurations. Levels 3 and 5 are the weakest classes and are not minority classes by training frequency. Test support per class is small (Levels 7, 9 and 10 have 4 images; Levels 3 and 5 have 8).

### 5.3 YOLOv8s detection (single run per configuration)

| Configuration | Precision | Recall | mAP@0.50 | mAP@0.50-0.95 | Inference |
|---|---|---|---|---|---|
| Baseline replicate (Phase 5, seed 1) | 0.963 | 0.966 | 0.991 | 0.760 | 2.18 ms |
| Baseline (Phase 6, seed 0) | 0.964 | 0.988 | 0.991 | 0.744 | 2.19 ms |
| Modified augmentation (Phase 7, seed 0) | 0.969 | 0.978 | 0.995 | 0.763 | 2.20 ms |

Model: 72 layers (fused), 11,129,841 parameters, 28.5 GFLOPs, about 2.2 ms per image on an RTX 3090. The first two rows are the same configuration under two seeds (repeatability); the third is a distinct configuration. Differences between the three are small and are reported as observed differences, not as an effect of any augmentation strategy. Validation-split values printed at the end of training are separate from these test-split values.

### 5.4 Detection by source dataset

Source-stratified metrics from the same five-source-trained models, not separately trained source-specific models. Single run per configuration. Subsets of 10 to 35 images do not support effect claims.

Precision / mAP@0.50 / mAP@0.50-0.95:

| Source (test n) | Baseline replicate (Phase 5) | Baseline (Phase 6) | Modified augmentation (Phase 7) |
|---|---|---|---|
| 5sagf (10) | 0.636 / 0.895 / 0.738 | 0.850 / 0.995 / 0.804 | 0.935 / 0.995 / 0.814 |
| ir (10) | 0.982 / 0.995 / 0.841 | 0.971 / 0.995 / 0.785 | 0.849 / 0.995 / 0.831 |
| v4 (35) | 0.956 / 0.995 / 0.769 | 0.944 / 0.995 / 0.747 | 0.944 / 0.995 / 0.764 |
| v4-ir (15) | 0.963 / 0.995 / 0.568 | 0.945 / 0.995 / 0.557 | 0.962 / 0.995 / 0.576 |
| v4-uv (20) | 0.968 / 0.995 / 0.864 | 0.956 / 0.995 / 0.828 | 0.969 / 0.995 / 0.856 |

**Localization versus detection.** Level 10 reaches AP@0.50 of 0.995 in all three configurations while its AP@0.50-0.95 ranges from 0.545 to 0.596, and `soil-moisture-v4-ir` has the lowest mAP@0.50-0.95 (0.557 to 0.576) in all three. Detection at the 0.50 criterion is near-ceiling; the shortfall appears at stricter localization thresholds. The cause has not been isolated.

### 5.5 Publication figures

Generated by script 68 from the saved logs and result files, with descriptive titles and no internal training-target lines.

| Figure | Content |
|---|---|
| Fig. 1 | Laser-region ViT validation accuracy by epoch (originals only) |
| Fig. 2 | Laser-region ViT training and validation loss |
| Fig. 3 | Laser-region ViT test confusion matrix (84 of 90 correct) |
| Fig. 4 | Per-seed test accuracy, noise-augmented versus class-weighted loss (not an isolated test of class weighting) |
| Fig. 5 | Confusion matrices summed over five seeds (five evaluations of the same 90 test images, 450 predictions per configuration, not 450 independent images) |
| Fig. 6 | YOLOv8s mAP@0.50 and mAP@0.50-0.95 by configuration |
| Fig. 7 | YOLOv8s mAP@0.50-0.95 by source dataset and configuration (single runs; n per source shown) |

<!-- Images are generated into images/ by 72_readme_images.py. Remove any image that the script reports as not produced. -->

<h3 align="center">Whole-image ViT (no augmentation, 17 epochs)</h3>
<p align="center">
  <img src="images/whole_image_training_curves.png" width="49%" />
  <img src="images/whole_image_classification_report.png" width="49%" />
</p>
<p align="center">
  <img src="images/whole_image_confusion_matrix.png" width="70%" />
</p>
<hr>

<h3 align="center">Laser-region ViT (originals only)</h3>
<p align="center">
  <img src="images/fig1_laser_region_vit_validation_accuracy.png" width="49%" />
  <img src="images/fig2_laser_region_vit_loss.png" width="49%" />
</p>
<p align="center">
  <img src="images/fig3_laser_region_vit_confusion_matrix.png" width="70%" />
</p>
<hr>

<h3 align="center">Seed robustness: noise-augmented versus class-weighted loss</h3>
<p align="center">
  <img src="images/fig4_seed_paired_accuracy.png" width="70%" />
</p>
<p align="center">
  <img src="images/fig5_summed_confusion_matrices.png" width="90%" />
</p>
<hr>

<h3 align="center">YOLOv8s detection</h3>
<p align="center">
  <img src="images/fig6_yolov8s_overall.png" width="49%" />
  <img src="images/fig7_yolov8s_by_source.png" width="49%" />
</p>
<p align="center">
  <img src="images/yolo_training_curves_baseline_replicate.png" width="49%" />
  <img src="images/yolo_confusion_matrix_baseline_replicate.png" width="49%" />
</p>
<p align="center">
  <img src="images/yolo_training_curves_baseline.png" width="49%" />
  <img src="images/yolo_confusion_matrix_baseline.png" width="49%" />
</p>
<p align="center">
  <img src="images/yolo_training_curves_modified_augmentation.png" width="49%" />
  <img src="images/yolo_confusion_matrix_modified_augmentation.png" width="49%" />
</p>
<hr>

---

## 6. Apparent Laser Colour by Source (script 70)

Measured inside the first annotated box of every image (train, validation, test): the brightest 5% of pixels (core) and the most saturated 5% (halo, by saturation times value). Per source:

| Source | Brightest 5%: hue (degrees) | Near-white share | Most vivid 5%: hue (degrees) | Mean saturation |
|---|---:|---:|---:|---:|
| v4 | 232 | 0.45 | 241 | 0.59 |
| v4-uv | 245 | 0.22 | 243 | 0.72 |
| v4-ir | 213 | 0.76 | 238 | 0.42 |
| ir | 261 | 0.57 | 257 | 0.49 |
| 5sagf | 247 | 0.13 | 241 | 0.83 |

Hue is in degrees (240 is blue, 270 violet). A high near-white share means the spot saturates toward white in the photograph.

**This measures apparent colour in the photographs only, not laser wavelength.** Apparent colour depends on the camera, white balance and exposure. The measurement does not agree with every nominal label: nominal spectrum labels in different project documents disagree for `soil-moisture-v4` (visible versus ultraviolet), and Table 1 of the journal manuscript lists `soil-moisture-5sagf` as near-infrared white while its images show a saturated blue spot. The wavelengths and camera details must come from the acquisition records. This README therefore assigns no wavelength to any source, and no spectrum label is used in the analysis.

---

## 7. Experimental Provenance and Verification

| Component | Status |
|---|---|
| Workspace build (script 61) | Verified: retained per-class counts, identical image sets and class labels between the ViT and YOLO datasets, and SHA-256 of every copied file. The original project folder was confirmed unchanged by a before-and-after snapshot: 10,838 files compared by path, size and modification time (not by content hash; script, markdown and log files excluded) |
| Controlled runs (script 63) | 27 planned steps and 2 supplementary originals-only steps, all completed with exit code 0 (`provenance/run_status.csv`) |
| Cross-split similarity audit (script 69) | Complete (whole images only) |
| Laser colour measurement (script 70) | Complete |
| Publication figures (script 68) | Generated; figure 3 reproduces 84 of 90 correct |
| Execution | The controlled runner (script 63) executed the fixed steps; the master orchestrator was not used |

**What the logs establish:** dataset counts, per-step timing and exit status, per-run metrics. **What only the scripts establish:** hyperparameters and loss definitions.

**Script integrity.** Each of the 17 run-plan scripts in `scripts/` was compared line by line with its source script; the only differences are dataset path lines. The pushed copies match the SHA-256 recorded in `provenance/build_manifest.json` for all 17 run-plan scripts (cluster check, November 5, 2026). The manifest records the builder's output, not a hash taken at run time, so this assumes the scripts were not edited in the workspace after the build. Scripts 61, 63, 66, 68, 69, 70 and the originals-only copies of 13 and 14 are not in the manifest; they were compared with the project copies. Scripts 60, 62 and 64 (class audit, workspace audit, results collector) were not part of that comparison.

**Template text in outputs.** Some evaluation logs print template lines for source names that have 0 images in this study, and some scripts print historical comparison lines. These are not results of this study and are not cited.

---

## 8. Reproducing the Experiments

**Paths.** `/data/Grace/ViT_YOLO_5src` is the workspace used on the MTSU cluster; substitute your own location with the builder's `--workspace` option. The builder rewrites the dataset paths in the 17 run-plan scripts to that workspace when it copies them, so the copies in `scripts/` contain the cluster path and are not meant to be edited by hand. They are the builder's output, not its input: the builder takes the unpatched scripts from `--repo-dir`, which by default is the folder that holds the builder itself, so `--repo-dir .` must be passed when it is run from `five_source_rerun/scripts/` in this layout. Script 40 lists source names from `--source_data_dir` (default `/data/Grace/ViT_YOLO/source_data`; read-only), which can be changed on the command line.

**Inputs that must be supplied.** The builder reads the consolidated master datasets (whole-image folders, laser crops with their pre-generated noise copies, and the YOLO dataset) through `--vit-src`, `--laser-src` and `--yolo-src`. This folder does not contain scripts that regenerate them identically: the noise copies were made without a random seed (Section 3.1), so a rebuilt set would differ in its noise realization, and the results would not be exactly reproducible from rebuilt copies.

**Order.** Run everything from the workspace root with the `vit_yolo` environment active, except step 1.

```bash
# 1. Build the workspace. Run from the repository root. The builder reads the unpatched
#    run-plan scripts and Master_YOLO from --repo-dir (the root), not from five_source_rerun/scripts.
#    Dry run first, then build.
python five_source_rerun/scripts/61_build_five_source_workspace.py --repo-dir .
python five_source_rerun/scripts/61_build_five_source_workspace.py --repo-dir . --execute
#   Options for another machine: --workspace, --vit-src, --laser-src, --yolo-src
#   (--yolo-src defaults to <repo-dir>/Master_YOLO)

# 2. The builder copies only the 17 run-plan scripts. Copy the helper scripts into the workspace
#    (63 and 66 locate the workspace from their own folder).
cp five_source_rerun/scripts/63_run_gate3.py \
   five_source_rerun/scripts/66_phase3_originals_only.py \
   five_source_rerun/scripts/68_publication_figures.py \
   five_source_rerun/scripts/69_leakage_check.py \
   five_source_rerun/scripts/70_laser_colour_measurement.py \
   five_source_rerun/scripts/72_readme_images.py \
   /data/Grace/ViT_YOLO_5src/

# 3. Controlled runs
cd /data/Grace/ViT_YOLO_5src
python 63_run_gate3.py --list
nohup python 63_run_gate3.py --group yolo > gate3_yolo.log 2>&1 &
nohup python 63_run_gate3.py --group vit  > gate3_vit.log  2>&1 &
# Wait until BOTH training groups have finished with exit code 0, then:
python 63_run_gate3.py --group eval

# 4. Originals-only laser-region experiment (after step 3 has finished; see note below)
nohup python 66_phase3_originals_only.py > phase3_originals.log 2>&1 &

# 5. Audits (read-only) and figures
python 69_leakage_check.py
python 70_laser_colour_measurement.py
python 68_publication_figures.py

# 6. README images (run after steps 3 to 5; writes to ./images/)
python 72_readme_images.py
```

**Notes on ordering (from reading the scripts; the sequence as written was not re-executed for this README).**
- The `eval` group needs the models, logs and result folders written by the `yolo` and `vit` groups, so it must start only after both finish. The runner stops at the first failed step and skips steps already recorded as COMPLETED, so an interrupted group can be restarted.
- Script 66 builds its own dataset from the workspace laser crops, generates the originals-only copies of scripts 13 and 14, then trains and evaluates; it does not depend on the evaluation group. It appends rows to `provenance/run_status.csv`, while script 63 rewrites that file in full, so do not run the two at the same time.
- Script 68 reads the originals-only run, the multi-seed panel and confusion matrices, and the by-source detection files, so it runs last. Script 69 and script 70 are read-only on the datasets and can run at any time after the build.
- Each ViT run starts from the pretrained checkpoint; the noise-augmented and class-weighted runs take the seed as an argument and are run for 42, 123, 456, 789 and 1024 by script 63.

**Dependencies.** Versions confirmed on the cluster environment (not tested from a clean install):

```bash
conda create -n vit_yolo python=3.10
conda activate vit_yolo
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install transformers==5.18.0 ultralytics==8.4.171
```


The full environment listing from the cluster is in `provenance/pip_freeze_vit_yolo.txt` (captured November 12, 2026, after the runs).

The scripts also use `datasets`, `evaluate`, `scikit-learn`, `scipy`, `pandas`, `matplotlib`, `Pillow` and `PyYAML`; their versions were not recorded.

Dataset-derived quantities (class counts, class weights) are computed by the training scripts at run time. The class weights printed at run time match the expected values in Section 3.2.2.

### Folder contents (`five_source_rerun/scripts/`)

| Script | Role |
|---|---|
| `61_build_five_source_workspace.py` | Builds the workspace, verifies counts and hashes, rewrites dataset paths in the run-plan scripts |
| `63_run_gate3.py` | Controlled runner with a run-status record |
| `09c_vit_training_phase1.py` | ViT, whole image, no augmentation (17 epochs) |
| `09_vit_training_phase1_phase2.py` | ViT, whole image, on-the-fly augmentation (25 epochs) |
| `13_vit_training_phase3.py` | ViT, laser region (reads the whole crop folder; see Section 5.1) |
| `22_vit_training_phase4a_multiseed.py` | ViT, laser region, noise-augmented (one seed per call) |
| `23_vit_training_phase4b_multiseed.py` | ViT, laser region, noise-augmented, class-weighted loss (one seed per call) |
| `09d_evaluate_phase1.py`, `09b_evaluate_phase1_phase2.py` | Test evaluation of the whole-image models |
| `10_metrics_phase1_phase2.py`, `14_vit_metrics_phase3.py` | Curves, classification reports and confusion matrices |
| `24_vit_metrics_multiseed.py` | Per-seed metric panel and summary |
| `25_paired_significance_multiseed.py` | Paired tests across seeds |
| `26_vit_full_classification_report_multiseed.py` | Per-class reports and confusion matrices for all seeds |
| `20_class_weight_audit.py` | Class-weight audit from the folders on disk |
| `38_yolov8_training_phase5.py`, `32_yolov8_training_phase6.py`, `39_yolov8_training_phase7.py` | YOLOv8s: baseline replicate, baseline, modified augmentation |
| `40_yolov8_eval_by_source.py` | Test-set and per-source detection evaluation |
| `66_phase3_originals_only.py` | Builds the originals-only dataset and runs the originals-only laser-region experiment |
| `13_vit_training_phase3_originals_only.py`, `14_vit_metrics_phase3_originals_only.py` | Copies of 13 and 14 generated by script 66 (dataset and output folders only) |
| `68_publication_figures.py` | Publication figures |
| `69_leakage_check.py` | Cross-split similarity audit |
| `70_laser_colour_measurement.py` | Apparent laser colour measurement |
| `72_readme_images.py` | Generates the whole-image figures and collects the other README images into `images/` |

---

## 9. Limitations

- **Image-level partition, not sample-level.** The whole-image 100% accuracy was obtained on an image-level partition in which 70 of 90 test images had a nearest training image within a Hamming distance of 10 bits using the specified 256-bit difference hash. This substantial cross-split visual similarity limits conclusions about generalization to independent physical soil samples. Whether any two collections re-image the same physical soil has not been established.
- **Laser-region crops not audited** for near-duplicates. Their result is neither shown to be unaffected nor shown to be affected. The whole-image versus laser-region comparison is confounded by the whole-image overlap.
- **Small test set.** 90 images; one image is 1.11 points. Several levels have 4 test images and several per-source subsets have 10 to 35.
- **Single runs.** The whole-image, originals-only laser-region and all YOLOv8s results are single runs. The 5-seed results cover only the noise-augmented and class-weighted configurations. The two baseline YOLO seeds give a two-seed repeatability indication, not a variance estimate.
- **Loss confound.** The class-weighted configuration differs from the noise-augmented one in label smoothing as well as class weights. That the custom loss bypasses label smoothing comes from reading the code, not from a run.
- **No checkpoint selection for ViT.** The final-epoch model is evaluated. YOLO uses `best.pt` selected on validation. The two rules differ.
- **Noise copies are unseeded.** The salt-and-pepper parameter does not correspond to 5% of unique pixels, and the copies were taken from the master dataset, not regenerated; an exact rebuild is not possible.
- **YOLO augmentation.** The baselines used the Ultralytics default augmentation. The modified configuration changes four settings and the patience together. In addition, mosaic was disabled from epoch 41 in the runs that reached it, which includes the modified run's selected checkpoint (epoch 49); the selected checkpoints of the baseline and its replicate (epochs 29 and 37) were reached with mosaic enabled. No change can therefore be isolated.
- **Weak detection areas without a determined cause.** Level 10 localization at strict IoU thresholds and `soil-moisture-v4-ir` localization are lowest in all three configurations. The `5sagf` precision of the replicate (0.636) is lower than the other two (0.850, 0.935); with 10 images this is not interpretable as an effect.
- **Levels 3 and 5.** They are the weakest ViT classes. The visual or acquisition reason has not been established.
- **Laser wavelength unknown.** Section 6 reports apparent colour only.
- **Unshown library detail.** The condition on `trainer.py` lines 542 to 546 was not displayed; the label-smoothing application is supported by the saved arguments and the library lines that were shown.

---

*Version: November 5, 2026.*
