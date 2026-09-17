# Experiment Convergence Record — 2026-09-17

## Scope

This record closes the current Exp3–Exp9 / post-processing exploration stage and separates **standard Ultralytics metrics** from **custom operating-point metrics**. Custom TP/FP/FN results below are for threshold/post-processing analysis and should not be substituted for official `yolo val` mAP metrics.

## Main model / benchmark

Current main model: **Exp3 — YOLOv8s, 640×640**.

Independent Test set: 921 images; 2,528 GT boxes; 1,370 cracked GT boxes.

Official Ultralytics Test result for Exp3:

| Metric | Exp3 |
|---|---:|
| Overall Precision | 0.737 |
| Overall Recall | 0.576 |
| Overall mAP50 | 0.626 |
| Overall mAP50-95 | 0.401 |
| Cracked Recall | 0.552 |
| Cracked mAP50 | 0.543 |
| Cracked mAP50-95 | 0.280 |

## Exp6 — 1280×1280

Official validation result remained strong, but per-image Test comparison against Exp3 showed no unambiguous replacement value:

- Valid overall: P 0.729, R 0.637, mAP50 0.684, mAP50-95 0.389.
- Valid cracked: P 0.649, R 0.688, mAP50 0.656, mAP50-95 0.253.
- Exp3 vs Exp6 on 553 validation images containing cracked GT: both_found 441, missed_by_both 56, lost_by_exp6 45, recovered_by_exp6 11.

Decision: **do not continue 1280 expansion**.

## Exp8 — Full + Tile hybrid

Exp8 produced a high custom cracked Recall at low confidence but an extremely large false-positive burden. The current custom Test `predictions.json` contained 228,600 final predictions; 81.74% came from Tile predictions. Confidence sweeps showed no practically attractive P/R operating point.

Decision: **do not continue full-image Tile tuning**.

## Exp9 — Small-Crack-Aware training

Dataset generation:

- Original train images: 4,500
- Exp9 train images: 5,951
- Added crop images: 1,451
- Training images containing a small crack GT: 809
- Small-crack GT count: 2,618
- Generated crops: 404 for <0.1% GT-box area fraction; 1,047 for 0.1–0.5%.
- Valid/test were unchanged.

Training: YOLOv8s 640, batch 8, 100 epochs, workers 4, completed in **3.112 hours**.

Official Exp9 Test result:

| Metric | Exp9 Test |
|---|---:|
| Overall Precision | 0.773 |
| Overall Recall | 0.483 |
| Overall mAP50 | 0.560 |
| Overall mAP50-95 | 0.354 |
| Cracked Precision | 0.640 |
| Cracked Recall | 0.588 |
| Cracked mAP50 | 0.529 |
| Cracked mAP50-95 | 0.271 |

Exp9 increased cracked Recall from the Exp3 Test value of 0.552 to 0.588, but overall Recall and mAP decreased and cracked mAP50/mAP50-95 also decreased.

Decision: **do not continue the Small-Crack-Aware training route**.

## Exp3 confidence operating-point sweep

Raw Exp3 Test predictions were exported once at `conf=0.001` using the YOLO CLI and then evaluated on CPU over multiple thresholds. Total raw prediction boxes: 33,242.

Custom class-aware IoU=0.50 TP/FP/FN results for cracked:

| CONF | Precision | Recall | F1 | TP | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 0.0413 | 0.7628 | 0.0784 | 1045 | 24251 | 325 |
| 0.050 | 0.2969 | 0.6781 | 0.4130 | 929 | 2200 | 441 |
| 0.100 | 0.4476 | 0.6460 | 0.5288 | 885 | 1092 | 485 |
| 0.150 | 0.5254 | 0.6343 | 0.5747 | 869 | 785 | 501 |
| 0.200 | 0.5878 | 0.6109 | 0.5991 | 837 | 587 | 533 |
| 0.300 | 0.6600 | 0.5781 | 0.6163 | 792 | 408 | 578 |
| 0.500 | 0.7342 | 0.4737 | 0.5759 | 649 | 235 | 721 |

The highest cracked F1 among tested thresholds was at CONF=0.30. Precision >=60% with highest recall occurred at CONF=0.30 in the global sweep.

Decision: **confidence thresholding only trades precision for recall; it does not recover reliable missed cracks without substantial false positives**.

## Class-specific cracked confidence sweep

With non-cracked classes fixed at CONF=0.30 and cracked CONF varied:

| Cracked CONF | Cracked P | Cracked R | F1 | TP | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.2969 | 0.6781 | 0.4130 | 929 | 2200 | 441 |
| 0.10 | 0.4476 | 0.6460 | 0.5288 | 885 | 1092 | 485 |
| 0.15 | 0.5254 | 0.6343 | 0.5747 | 869 | 785 | 501 |
| 0.20 | 0.5878 | 0.6109 | 0.5991 | 837 | 587 | 533 |
| 0.25 | 0.6324 | 0.5978 | 0.6146 | 819 | 476 | 551 |
| 0.30 | 0.6600 | 0.5781 | 0.6163 | 792 | 408 | 578 |
| 0.50 | 0.7342 | 0.4737 | 0.5759 | 649 | 235 | 721 |

Because the experiment operates on already exported/NMS-filtered predictions, this should be treated as a **post-processing operating-point experiment**, not a replacement for standard Ultralytics validation.

Decision: **no additional benefit from a class-specific confidence rule**.

## Selective Tile v1

Trigger rule:

- no cracked prediction from Exp3 Full inference, OR
- maximum cracked confidence < 0.20.

Triggered images: **359 / 921 = 38.98%**.

Tile configuration: 320×320, stride 256 (20% overlap), resized to 640 for inference.

Tiles generated: **3,231**.

Tile inference was rerun with the correct Exp3 best.pt model after an initial implementation mistake that accidentally used the base `yolov8s.pt` weights. Only the corrected run is recorded here.

Custom Full-only vs Selective-Tile evaluation, using final cracked CONF=0.25, other classes CONF=0.30, class-aware post-merge NMS, and IoU=0.50:

| | Full only | Selective Tile | Change |
|---|---:|---:|---:|
| Cracked TP | 813 | 813 | +0 |
| Cracked FP | 412 | 848 | +436 |
| Cracked FN | 557 | 557 | +0 |
| Cracked Precision | 0.6637 | 0.4895 | -0.1742 |
| Cracked Recall | 0.5934 | 0.5934 | +0.0000 |
| Cracked F1 | 0.6266 | 0.5365 | -0.0901 |

Selective Tile added **zero cracked TP** while adding **436 cracked FP**. It also increased dusty FP by 260 and panel FP by 1,187 in the custom evaluation.

Decision: **do not continue this Selective Tile strategy**.

## Current convergence decision

The following routes are now closed for the current project stage:

- Exp5 generic local-crop training augmentation
- Exp6 1280 expansion
- Exp8 full-image Tile expansion
- Exp9 small-crack-aware training augmentation
- global confidence-threshold tuning as a capability improvement
- class-specific cracked confidence tuning
- Selective Tile v1

The project should retain **Exp3 YOLOv8s 640** as the primary benchmark/model reference while experiment records are consolidated.

## Reproducibility note

Confidence/post-processing experiments should be kept separate from official Ultralytics `yolo val` results. The former use custom single-threshold TP/FP/FN matching at IoU=0.50; the latter report the framework's standard precision/recall/mAP metrics.
