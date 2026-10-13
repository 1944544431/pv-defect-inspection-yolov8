# PV Defect Inspection with YOLOv8

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu121-ee4c2c.svg)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-111F68.svg)](https://github.com/ultralytics/ultralytics)
[![CUDA](https://img.shields.io/badge/CUDA-12.1-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)

> A YOLOv8-based computer vision project for automated photovoltaic (PV) module defect detection, with a focus on improving difficult **crack** cases through hard-case mining and targeted retraining.

## Overview

This project explores how to improve PV defect detection under difficult visual conditions rather than relying on a single training run.

The workflow follows a reproducible error-analysis loop:

**Baseline → Error Analysis → Targeted Experiment → Independent Test → Failure Analysis → Hard-case Mining → Retraining → Final Comparison**

The detector recognizes four classes:

- `bird_drop`
- `cracked`
- `dusty`
- `panel`

The processed dataset contains **4,500 training images, 950 validation images, and 921 independent test images**. The independent Test split contains **2,528 ground-truth boxes**, including **1,370 cracked instances**.

## Results

### Independent Test — Standard Ultralytics Metrics

The table below reports standard Ultralytics metrics on the unchanged 921-image Test split.

| Experiment | Main idea | Overall mAP50 | Overall mAP50-95 | Cracked Recall | Cracked mAP50 | Cracked mAP50-95 |
|---|---|---:|---:|---:|---:|---:|
| **Exp3** | YOLOv8s + 640 baseline | 0.626 | **0.401** | 0.552 | 0.543 | 0.280 |
| Exp6 | YOLOv8s + 1280 | **0.684** | 0.389 | **0.688** | **0.656** | 0.253 |
| Exp9 | Small-crack-aware training | 0.560 | 0.354 | 0.588 | 0.529 | 0.271 |
| **Exp10** | **Hard-case 5% oversampling** | 0.649 | 0.399 | 0.604 | 0.553 | **0.282** |

Exp10 versus the Exp3 baseline:

- Overall Recall: **0.576 → 0.645** (+6.9 pp)
- Overall mAP50: **0.626 → 0.649** (+2.3 pp)
- Cracked Recall: **0.552 → 0.604** (+5.2 pp)
- Cracked mAP50: **0.543 → 0.553** (+1.0 pp)
- Cracked mAP50-95: **0.280 → 0.282** (+0.2 pp)

Exp10 also has a measurable trade-off: overall Precision decreases from **0.737 to 0.686**, and the `dusty` class becomes harder to detect. Therefore Exp10 is treated as a **crack-focused final candidate**, while Exp3 remains the historical baseline for all experiment comparisons.

### Exp10 — Per-class Test Results

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| bird_drop | 0.751 | 0.833 | 0.785 | 0.374 |
| **cracked** | **0.678** | **0.604** | **0.553** | **0.282** |
| dusty | 0.399 | 0.303 | 0.362 | 0.257 |
| panel | 0.917 | 0.840 | 0.895 | 0.683 |

## Qualitative Results

### Sample Defect Images

<p align="center">
  <img src="demo_images/demo_01.webp" width="31%" alt="PV defect sample 1">
  <img src="demo_images/demo_02.webp" width="31%" alt="PV defect sample 2">
  <img src="demo_images/demo_03.webp" width="31%" alt="PV defect sample 3">
</p>
<p align="center">
  <img src="demo_images/demo_04.webp" width="31%" alt="PV defect sample 4">
  <img src="demo_images/demo_05.webp" width="31%" alt="PV defect sample 5">
  <img src="demo_images/demo_06.webp" width="31%" alt="PV defect sample 6">
</p>

### Hard-case Recovery Examples

Exp10 qualitative analysis includes **13 strict cases recovered by Exp10** and **9 persistent cases still missed by both Exp3 and Exp10** on the hard-case analysis subset.

The visualization files are retained under:

- [`analysis_exp10_final_visualization/recovered_13/`](analysis_exp10_final_visualization/recovered_13/)
- [`analysis_exp10_final_visualization/persistent_9/`](analysis_exp10_final_visualization/persistent_9/)

These examples are used for error analysis rather than as an additional test benchmark.

## Method

### 1. Establish a strong baseline

**Exp3 = YOLOv8s + 640×640 full-image inference**

The baseline is intentionally kept fixed as the common reference for later experiments.

### 2. Diagnose the failure modes

Several directions were investigated:

**Higher resolution — Exp6**

- YOLOv8s at 1280×1280
- Improved cracked recall on the independent Test set
- Also changed which images were detected, so higher resolution alone was not a sufficient replacement

**Full + Tile inference — Exp8**

- Full image: 640×640
- Tile: 320×320, resized to 640×640
- 20% tile overlap
- Increased small-target recall in custom GT-level analysis
- Produced a very large candidate-box / false-positive burden

**Small-crack-aware training — Exp9**

- Original training images: 4,500
- Added targeted local crops: 1,451
- Final training images: 5,951
- Focused on cracked boxes occupying <0.5% of the image area
- Increased cracked Recall, but independent-Test mAP decreased

### 3. Mine hard cases from the baseline

Instead of continuing global architecture or inference changes, the next step was to inspect where the baseline failed.

On the 4,500-image training split:

- Cracked GT: **6,486**
- Missed cracked GT under the baseline analysis: **241**
- Weak-confidence cracked GT: **1,094**
- Hard-case training images selected: **109**

The hard-case images were enriched for difficult cracked scenes. Their class composition was:

| Hard-case group | Images | Share |
|---|---:|---:|
| cracked only | 11 | 10.1% |
| cracked + panel | 90 | 82.6% |
| cracked + dusty | 8 | 7.3% |

### 4. Targeted hard-case retraining — Exp10

**Exp10 = YOLOv8s + 640×640 + hard-case 5% oversampling**

Training configuration:

- Base model: `yolov8s.pt`
- Image size: 640
- Epochs: 100
- Batch size: 8
- Hard-case copies added: 225
- Final train images: 4,725
- Optimizer: Ultralytics `auto` → AdamW
- Seed: 0
- Deterministic: True

Best weights:

`runs/detect/runs/yolov8s_exp10_hard5/weights/best.pt`

## Hard-case Analysis

A targeted comparison on the **109 hard-case training images** showed how the model changed on the failure subset.

> This is a training-subset diagnostic, not a formal Test metric.

| Hard-case group | Exp3 cracked box recall | Exp10 cracked box recall | Change |
|---|---:|---:|---:|
| cracked only | 18.00% | **48.00%** | +30.00 pp |
| cracked + panel | 69.98% | **82.32%** | +12.35 pp |
| cracked + dusty | 21.25% | **49.17%** | +27.92 pp |

At the image level, the hard-case analysis found **13 images recovered by Exp10 and 0 images lost by Exp10** under the selected analysis rule.

A separate qualitative review identified **9 persistent hard cases** where some cracked ground truths remained missed by both models.

## What Did Not Work

The project keeps unsuccessful experiments because they explain how the final direction was chosen.

| Experiment | Approach | Main observation | Decision |
|---|---|---|---|
| Exp5 | Generic local-crop augmentation | No stable overall improvement | Stop |
| Exp6 | 1280×1280 full-image training | Higher crack recall, but not a clear replacement | Stop |
| Exp8 | Global Full + Tile inference | Recall potential but excessive candidate/FP burden | Stop |
| Exp9 | Small-crack-aware training | Crack recall improved, mAP declined | Stop |
| Conf sweep | Lower / class-specific confidence | Trades Precision for Recall; does not recover missed cracks reliably | Stop |
| Selective Tile v1 | Trigger tiles only on difficult images | 0 new cracked TP, +436 cracked FP | Stop |

This makes the project less about "trying random YOLO settings" and more about **using error analysis to decide what to test next**.

## Evaluation Notes

Two metric families are kept separate:

### Standard Ultralytics Metrics

Used for the formal independent Test comparison:

- Precision
- Recall
- mAP50
- mAP50-95

These are the headline model metrics.

### Custom GT-level Diagnostics

Used for failure analysis and operating-point experiments:

- single-threshold TP / FP / FN
- IoU = 0.50 matching
- one-to-one GT/prediction matching
- cracked GT-level Recall
- paired per-image comparisons

Custom diagnostics are **not substituted for standard Ultralytics mAP**.

For example, the paired Exp3 vs Exp10 Test analysis at CONF=0.001 / IoU=0.50 found:

- Exp3 cracked GT hit: **1,045 / 1,370**
- Exp10 cracked GT hit: **1,099 / 1,370**
- Exp10 recovered from Exp3 misses: **110**
- Exp10 lost from Exp3 hits: **56**
- Exact McNemar p-value: **3.36e-05**

This supports the observation that Exp10 recovers additional cracked cases, while aggregate metrics still need to be interpreted together with the four-class trade-offs.

## Reproduction

### Environment

- Python 3.11
- PyTorch 2.5.1+cu121
- Ultralytics 8.4.131
- CUDA 12.1
- NVIDIA GeForce RTX 3060 Laptop GPU

Install PyTorch (CUDA 12.1 version) first:

```bash
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
```

Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

### Train the baseline (Exp3)

```bash
yolo detect train \
  model=yolov8s.pt \
  data=dataset/processed/v1_clean/data.yaml \
  imgsz=640 \
  epochs=100 \
  batch=8 \
  device=0 \
  workers=4 \
  project=runs \
  name=exp3_baseline
```

### Train the hard-case model (Exp10)

```bash
yolo detect train \
  model=yolov8s.pt \
  data=dataset/processed/v1_exp10_hard5/data.yaml \
  imgsz=640 \
  epochs=100 \
  batch=8 \
  device=0 \
  workers=2 \
  project=runs \
  name=yolov8s_exp10_hard5
```

### Evaluate on the independent Test split

Standard Ultralytics metrics:

```bash
yolo detect val \
  model=runs/detect/runs/yolov8s_exp10_hard5/weights/best.pt \
  data=dataset/processed/v1_clean/data.yaml \
  split=test \
  imgsz=640 \
  batch=8 \
  device=0 \
  workers=4 \
  project=runs \
  name=final_exp10_test \
  plots=True
```

Custom GT-level cracked diagnostics:

```bash
python evaluate_final_test.py \
  --data dataset/processed/v1_clean/data.yaml \
  --test-images dataset/processed/v1_clean/test/images \
  --output runs/final_test_evaluation
```

The custom diagnostic uses a different protocol from Ultralytics mAP. See **Evaluation Notes** above.

### Run the final Exp10 model

The project records the reproducible model path as:

`runs/detect/runs/yolov8s_exp10_hard5/weights/best.pt`

The trained weights are intentionally not committed to Git because model files are large. Please download `best.pt` from the GitHub Releases page and place it at the path above before running inference.

## Repository Structure

```text
pv-defect-inspection-yolov8/
├── README.md
├── requirements.txt
├── dataset/
│   └── processed/
│       └── v1_clean/
│           └── data.yaml
├── demo_images/
├── analysis/
│   ├── experiment_convergence_2026-09-17.md
│   ├── final_test_results.md
│   ├── exp10_test_result_2026-09-20.md
│   └── exp10_training_result_2026-09-20.md
├── analysis_exp3_vs_exp10_test/
├── analysis_exp3_exp10_allclass_test/
├── analysis_exp10_hardcase_composition/
├── analysis_exp10_hardcase_cooccurrence/
├── analysis_exp10_final_visualization/
├── predict.py
├── evaluate_final_test.py
├── final_test_significance.py
├── exp10_hardcase_class_composition.py
├── exp10_hardcase_cooccurrence_analysis.py
├── exp10_hardcase_visualize.py
├── exp10_select_final_visualizations.py
├── exp10_generate_missing_persistent.py
├── exp10_finalize_visualization_summary.py
├── generate_exp9_smallcrack_dataset.py
├── exp3_selective_tile_v1.py
├── exp7_tiled_predict.py
├── exp8_hybrid_predict.py
└── .gitignore
```

## Key Takeaways

1. **The main bottleneck was not simply input resolution.** The baseline's difficult cracked cases were concentrated in a small, identifiable subset.
2. **Global inference tricks had clear trade-offs.** Tiling and confidence tuning could move the Precision/Recall operating point, but did not provide a clean solution to missed cracks.
3. **Hard-case mining gave a more targeted improvement path.** Exp10 improved cracked Recall and mAP on the unchanged independent Test split while preserving the same YOLOv8s + 640 inference setting.
4. **Evaluation was treated as an engineering problem.** Official metrics, custom diagnostics, paired comparisons, and qualitative failure inspection were kept separate and used for different questions.

## Project Status

The current experiment stage is **converged**. The project is now focused on:

- reproducible evaluation
- hard-case analysis
- qualitative visualization
- documentation and presentation

Rather than adding more experiments without a clear failure-mode hypothesis, the next practical step is to improve deployment packaging, inference UX, and presentation.

## License

No open-source license has been added yet.