# Exp10 Training Result — Hard-case 5% Oversampling (2026-09-20)

## Training

Experiment: **Exp10 — YOLOv8s + 640 + Hard-case 5% oversampling**

Training dataset:

- Original train images: 4,500
- Added hard-case copies: 225
- Final train images: 4,725
- Valid images: 950

Initialization and core configuration:

- Model initialization: `yolov8s.pt`
- imgsz: 640
- epochs: 100
- batch: 8
- device: 0
- workers: 2
- optimizer: auto
- seed: 0
- deterministic: True
- close_mosaic: 10

The run used Ultralytics 8.4.131 with PyTorch 2.5.1+cu121 on an NVIDIA GeForce RTX 3060 Laptop GPU.

Important runtime note: because `optimizer=auto` was used, the explicitly supplied `lr0=0.01` and `momentum=0.937` were ignored and the optimizer was automatically selected as AdamW(lr=0.00125, momentum=0.9). This is also the recorded behavior of the reproduced training command and should be retained as part of the experiment record.

## Training completion

- 100/100 epochs completed
- Training time: **2.984 hours**
- Best weights:
  `runs/detect/runs/yolov8s_exp10_hard5/weights/best.pt`
- Last weights:
  `runs/detect/runs/yolov8s_exp10_hard5/weights/last.pt`

## Validation result

Ultralytics validation on the unchanged 950-image validation set:

| Metric | Exp10 Valid |
|---|---:|
| Overall Precision | 0.693 |
| Overall Recall | 0.695 |
| Overall mAP50 | 0.714 |
| Overall mAP50-95 | 0.448 |
| Cracked Precision | 0.665 |
| Cracked Recall | **0.747** |
| Cracked mAP50 | **0.720** |
| Cracked mAP50-95 | 0.352 |

Per-class validation:

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| bird_drop | 0.698 | 0.600 | 0.676 | 0.339 |
| cracked | 0.665 | 0.747 | 0.720 | 0.352 |
| dusty | 0.566 | 0.508 | 0.542 | 0.363 |
| panel | 0.842 | 0.924 | 0.919 | 0.737 |

## Interpretation

The validation result is promising, particularly for cracked:

- Cracked Recall reached **74.7%**
- Cracked mAP50 reached **72.0%**

However, these are **validation** results only. They must not be used to claim that Exp10 improves over the Exp3 independent Test benchmark.

The decisive next step is an **independent Test evaluation on the unchanged 921-image Test set**, using the same Ultralytics validation protocol used for Exp3.

## Decision status

**Exp10 is not yet promoted to the final model.**

Current reference remains Exp3 until the independent Test comparison is completed.

