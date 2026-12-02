# PV Defect Inspection with YOLOv8

**Language / 语言：** [中文](README.md) | **English**

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-ee4c2c.svg)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-111F68.svg)](https://github.com/ultralytics/ultralytics)
[![GPU](https://img.shields.io/badge/GPU-RTX%203060%20Laptop-76B900.svg)](https://developer.nvidia.com/cuda-zone)

> A YOLOv8-based computer vision project for automated photovoltaic (PV) module defect detection, with a focused study on difficult crack cases and hard-case mining.

## Highlights

- **4-class detection:** `bird_drop`, `cracked`, `dusty`, `panel`
- **Independent Test:** 921 images / 2,528 GT boxes / 1,370 cracked instances
- **Main idea:** use error analysis to identify difficult samples, then retrain on a targeted hard-case subset
- **Final candidate:** YOLOv8s + 640×640 + 5% hard-case oversampling

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> For CUDA-enabled PyTorch, install it first:
> `pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121`

### 2. Get model weights

Download `best.pt` from the [v1.0-exp10 release](https://github.com/1944544431/pv-defect-inspection-yolov8/releases/tag/v1.0-exp10) and place it at:

```
runs/detect/runs/yolov8s_exp10_hard5/weights/best.pt
```

### 3. Run inference on demo images

```bash
python predict.py --model runs/detect/runs/yolov8s_exp10_hard5/weights/best.pt --source demo_images --output prediction_results --mode full --device 0 --conf 0.25
```

Use `--device cpu` if no NVIDIA GPU is available.

Outputs: annotated images + `predictions.csv` in `prediction_results/`.

> **Note:** The Quick Start is for inference demonstration only. The reported Test metrics (mAP, Recall) were obtained using the Ultralytics validation protocol documented in the experiment records, not by running `predict.py`.

## Visual Results

The following examples show **Exp10 (YOLOv8s, 640×640, full-image inference, conf=0.25)** on the same demo images. The left column is the original input; the right column shows the model's actual predicted bounding boxes, classes, and confidence scores. Predictions are produced by `predict.py`, **not manually annotated**, and are not independent Test-set metrics.

| Original input | Exp10 predictions |
|:---:|:---:|
| <img src="demo_images/demo_01.webp" width="100%" alt="Original image 1"> | <img src="demo_images/predictions/demo_01.webp" width="100%" alt="Exp10 prediction 1"> |
| <img src="demo_images/demo_02.webp" width="100%" alt="Original image 2"> | <img src="demo_images/predictions/demo_02.webp" width="100%" alt="Exp10 prediction 2"> |
| <img src="demo_images/demo_03.webp" width="100%" alt="Original image 3"> | <img src="demo_images/predictions/demo_03.webp" width="100%" alt="Exp10 prediction 3"> |
| <img src="demo_images/demo_04.webp" width="100%" alt="Original image 4"> | <img src="demo_images/predictions/demo_04.webp" width="100%" alt="Exp10 prediction 4"> |
| <img src="demo_images/demo_05.webp" width="100%" alt="Original image 5"> | <img src="demo_images/predictions/demo_05.webp" width="100%" alt="Exp10 prediction 5"> |
| <img src="demo_images/demo_06.webp" width="100%" alt="Original image 6"> | <img src="demo_images/predictions/demo_06.webp" width="100%" alt="Exp10 prediction 6"> |

Hard-case visualizations:

- [13 recovered cases](results/analysis_exp10_final_visualization/recovered_13/)
- [9 persistent cases](results/analysis_exp10_final_visualization/persistent_9/)

The qualitative images are used for error analysis and presentation; they are not additional Test-set metrics.

## Independent Test Results

All headline values below are **standard Ultralytics Test metrics** on the unchanged Test split.

| Experiment | Main idea | Overall mAP50 | Overall mAP50-95 | Cracked Recall | Cracked mAP50 | Cracked mAP50-95 |
|---|---|---:|---:|---:|---:|---:|
| **Exp3** | YOLOv8s + 640 baseline | 0.626 | **0.401** | 0.552 | 0.543 | 0.280 |
| Exp9 | Small-crack-aware training | 0.560 | 0.354 | 0.588 | 0.529 | 0.271 |
| **Exp10** | **Hard-case 5% oversampling** | 0.649 | 0.399 | 0.604 | 0.553 | **0.282** |

> **Metric-scope note:** Exp6 (1280 input) has **no standard mAP record on the independent Test split**. The values 0.684 / 0.389 / 0.688 / 0.656 / 0.253 that previously appeared in this table are **validation** metrics and have been removed. On Test, Exp6 only has a custom GT-level diagnostic result (cracked recall 77.37%, see `analysis/final_test_results.md`), which follows a different protocol and is not directly comparable to the rows above.

### Exp3 → Exp10

| Metric | Exp3 | Exp10 | Change |
|---|---:|---:|---:|
| Overall Precision | 0.737 | 0.686 | -5.1 pp |
| Overall Recall | 0.576 | 0.645 | +6.9 pp |
| Overall mAP50 | 0.626 | 0.649 | +2.3 pp |
| Overall mAP50-95 | 0.401 | 0.399 | -0.2 pp |
| Cracked Recall | 0.552 | 0.604 | +5.2 pp |
| Cracked mAP50 | 0.543 | 0.553 | +1.0 pp |
| Cracked mAP50-95 | 0.280 | 0.282 | +0.2 pp |

Exp10 is **not an unconditional replacement** for Exp3. The independent Test shows improved cracked detection together with a broader four-class trade-off, especially for `dusty`.

### Exp10 Per-class Test Metrics

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| bird_drop | 0.751 | 0.833 | 0.785 | 0.374 |
| **cracked** | **0.678** | **0.604** | **0.553** | **0.282** |
| dusty | 0.399 | 0.303 | 0.362 | 0.257 |
| panel | 0.917 | 0.840 | 0.895 | 0.683 |

## Method

### 1. Establish a baseline

**Exp3 — YOLOv8s, 640×640 full-image inference**

A fixed baseline was established before testing alternative resolutions, augmentations, and inference strategies.

### 2. Explore broad solutions

| Route | What was tested | Main finding |
|---|---|---|
| Resolution | Exp6, 1280×1280 | Better crack recall, but no clean replacement for the baseline |
| Tiling | Exp7 / Exp8, 320×320 tiles | Small-target recovery, but large FP / localization trade-offs |
| Targeted crops | Exp9, small-crack-aware training | Crack Recall increased, but Test mAP decreased |

These experiments were retained as evidence for why the project moved from global tuning to targeted error analysis.

### 3. Mine hard cases

Baseline analysis on the 4,500-image training split identified:

- **6,486** cracked GTs
- **241** missed cracked GTs
- **1,094** weak-confidence cracked GTs
- **109** selected hard-case images

Hard-case composition:

| Group | Images | Share |
|---|---:|---:|
| cracked only | 11 | 10.1% |
| cracked + panel | 90 | 82.6% |
| cracked + dusty | 8 | 7.3% |

### 4. Targeted retraining

**Exp10 — YOLOv8s + 640×640 + hard-case 5% oversampling**

- Original train set: 4,500 images
- Added hard-case copies: 225
- Final train set: 4,725 images
- Epochs: 100
- Batch size: 8
- Optimizer: Ultralytics `auto` → AdamW
- Seed: 0
- Deterministic: True

Best weights:

`runs/detect/runs/yolov8s_exp10_hard5/weights/best.pt`

Model weights are intentionally excluded from Git because of file size.

## Hard-case Analysis

The targeted 109-image training-subset comparison showed:

| Hard-case group | Exp3 Recall | Exp10 Recall | Change |
|---|---:|---:|---:|
| cracked only | 18.00% | **48.00%** | +30.00 pp |
| cracked + panel | 69.98% | **82.32%** | +12.35 pp |
| cracked + dusty | 21.25% | **49.17%** | +27.92 pp |

A strict qualitative selection contains:

- **13 recovered cases**
- **9 persistent hard cases**

This subset is a diagnostic view of the model's failure mode, not a replacement for the independent Test evaluation.

### Paired Exp3 vs Exp10 Test Analysis

Using a separate GT-level one-to-one matching protocol at IoU ≥ 0.50:

- Both found: **989**
- Recovered by Exp10: **110**
- Lost by Exp10: **56**
- Missed by both: **215**
- Exact McNemar p-value: **3.36e-05**

The paired gain is concentrated in cracks smaller than **0.5% of image area**.

See the full [paired analysis](analysis/exp10_paired_test_analysis_2026-09-20.md).

## What Did Not Work

| Experiment | Strategy | Why it was closed |
|---|---|---|
| Exp5 | Generic local-crop augmentation | No stable overall improvement |
| Exp6 | 1280 full-image training | Recall improved, but per-image trade-offs remained |
| Exp7 / Exp8 | Global tiling | Small-target benefit came with large localization / FP costs |
| Exp9 | Small-crack-aware training | Crack Recall improved, but Test mAP decreased |
| Confidence sweeps | Global / class-specific thresholds | Precision–Recall trade-off without reliable recovery of missed cracks |
| Selective Tile v1 | Tiles only on difficult images | +0 cracked TP and +436 cracked FP |

The purpose of retaining these experiments is to show the decision process rather than only the final result.

## Evaluation

The project deliberately separates two evaluation layers.

### Standard Ultralytics Metrics

Used for the formal independent Test comparison:

- Precision
- Recall
- mAP50
- mAP50-95

### Custom GT-level Diagnostics

Used to study failure cases and operating points:

- IoU ≥ 0.50 one-to-one GT/prediction matching
- single-threshold TP / FP / FN
- cracked GT-level Recall
- paired per-image recovery analysis
- exact McNemar tests

Custom diagnostics are **not substituted for standard Ultralytics mAP**.

## Reproduction

### Environment

- Python 3.11
- PyTorch 2.5.1 (CUDA-enabled installation)
- Ultralytics 8.4.131
- NVIDIA GeForce RTX 3060 Laptop GPU

Install dependencies:

```bash
pip install -r requirements.txt
```

The dataset and trained weights are intentionally not stored in the repository. Place the processed dataset at the path referenced by your local `data.yaml`.

### Train the 640 baseline

```bash
yolo detect train model=yolov8s.pt data=dataset/processed/v1_clean/data.yaml imgsz=640 epochs=100 batch=8 device=0 workers=4 project=runs name=exp3_baseline
```

### Evaluate on the independent Test split

```bash
yolo detect val model=runs/detect/<run_name>/weights/best.pt data=dataset/processed/v1_clean/data.yaml split=test imgsz=640 batch=8 device=0 workers=4 project=runs name=test_results plots=True
```

For the exact Exp10 training and Test protocol, use the [Exp10 training record](analysis/exp10_training_result_2026-09-20.md) and [Exp10 Test record](analysis/exp10_test_result_2026-09-20.md).

## Documentation

- [Experiment map](docs/experiment-map.md)
- [Experiment convergence](analysis/experiment_convergence_2026-09-17.md)
- [Exp10 training result](analysis/exp10_training_result_2026-09-20.md)
- [Exp10 independent Test result](analysis/exp10_test_result_2026-09-20.md)
- [Exp3 vs Exp10 paired analysis](analysis/exp10_paired_test_analysis_2026-09-20.md)
- [Final Test protocol](analysis/final_test_results.md)
- [Final model inference guide](analysis/final_model_inference_2026-09-17.md)

## Repository Structure

```text
pv-defect-inspection-yolov8/
├── README.md
├── LICENSE
├── requirements.txt
├── predict.py                 # main inference entry point
├── evaluate_final_test.py     # custom GT-level diagnostic (NOT standard mAP)
├── demo_images/               # sample defect images
├── docs/                      # experiment map and progress notes
├── analysis/                  # experiment logs (markdown)
├── results/                   # analysis outputs (CSV, JSON, visualization)
├── scripts/                   # dataset building, auditing, and analysis tools
├── experiments/               # historical one-off experiment scripts
└── .gitignore
```

**Key directories:**

- `scripts/` — reusable tooling for dataset construction, auditing, and evaluation. Used during the initial data pipeline, not required to run the trained model.
- `experiments/` — one-off experiment scripts (Exp5–Exp10, confidence sweeps, tiling, McNemar tests). Kept intentionally for reproducibility and error-analysis evidence.
- `analysis/` — Markdown logs that record the design decisions behind each experiment.
- `analysis_*/` — CSV and visualization outputs produced by the analysis scripts.

Generated intermediates, training outputs, datasets, and model weights are excluded through `.gitignore`. Model weights are available from the [v1.0-exp10 release](https://github.com/1944544431/pv-defect-inspection-yolov8/releases/tag/v1.0-exp10).

## Takeaways

1. Difficult crack detection was better addressed through **targeted error analysis** than through unlimited global hyperparameter tuning.
2. Higher resolution and tiling exposed useful mechanisms, but both introduced deployment or localization trade-offs.
3. Hard-case oversampling improved cracked detection on the unchanged independent Test split while keeping the same YOLOv8s + 640 inference setup.
4. The project treats **experiment design, failure analysis, and reproducibility** as first-class parts of the computer vision workflow.

## Status

**Experiment stage: converged.**

The current focus is reproducible inference, qualitative presentation, documentation, and portfolio preparation rather than adding experiments without a new failure-mode hypothesis.

## License

**Source code:** released under the [MIT License](LICENSE).

**Dataset, demo images, and sample data:** NOT covered by the MIT License. They remain the property of their original data providers and are redistributed here for academic and portfolio purposes only. If you plan to reuse the dataset or demo images, verify the license of the original data source first.
If any content in this repository inadvertently infringes copyright, please contact the author for removal.