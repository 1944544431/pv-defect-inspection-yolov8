# Exp10 Independent Test Result — 2026-09-20

## Test protocol

Unchanged independent Test set:

- 921 images
- 2,528 GT boxes
- 1,370 cracked GT boxes
- Ultralytics 8.4.131
- imgsz=640
- batch=8
- device=0
- workers=2
- Model: `runs/detect/runs/yolov8s_exp10_hard5/weights/best.pt`

Command:

```cmd
yolo detect val ^
model="D:\Other\pv-defect-inspection-yolov8\runs\detect\runs\yolov8s_exp10_hard5\weights\best.pt" ^
data="D:\Other\pv-defect-inspection-yolov8\dataset\processed\v1_clean\data.yaml" ^
split=test ^
imgsz=640 ^
batch=8 ^
device=0 ^
workers=2 ^
project="runs" ^
name="exp10_test_final"
```

## Exp3 vs Exp10

| Metric | Exp3 Test | Exp10 Test | Delta |
|---|---:|---:|---:|
| Overall Precision | 0.737 | 0.686 | -0.051 |
| Overall Recall | 0.576 | 0.645 | +0.069 |
| Overall mAP50 | 0.626 | 0.649 | +0.023 |
| Overall mAP50-95 | 0.401 | 0.399 | -0.002 |
| Cracked Precision | 0.652* | 0.678 | +0.026 |
| Cracked Recall | 0.552 | 0.604 | +0.052 |
| Cracked mAP50 | 0.543 | 0.553 | +0.010 |
| Cracked mAP50-95 | 0.280 | 0.282 | +0.002 |

*Exp3 cracked Precision was not part of the previously recorded headline benchmark and should be treated cautiously unless rechecked from the original Test run.

## Per-class Exp10 Test

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| bird_drop | 0.751 | 0.833 | 0.785 | 0.374 |
| cracked | 0.678 | 0.604 | 0.553 | 0.282 |
| dusty | 0.399 | 0.303 | 0.362 | 0.257 |
| panel | 0.917 | 0.840 | 0.895 | 0.683 |

## Interpretation

Exp10 demonstrates a real Test-set improvement on the primary cracked target:

- cracked Recall: +5.2 percentage points
- cracked mAP50: +1.0 percentage point
- cracked mAP50-95: +0.2 percentage points
- overall Recall: +6.9 percentage points
- overall mAP50: +2.3 percentage points

The trade-off is:

- overall Precision: -5.1 percentage points
- overall mAP50-95: -0.2 percentage points
- dusty Recall is substantially lower in Exp10 than in the baseline.

Therefore Exp10 is **not an unqualified replacement** for Exp3. It is a stronger candidate when cracked detection is prioritized, but the broader four-class balance worsens, especially for dusty.

## Next evaluation decision

Do not launch Exp11 yet.

First, compare Exp3 and Exp10 using a paired per-image analysis on the unchanged Test set to determine whether the cracked Recall gain corresponds to a meaningful increase in recovered cracked cases and whether the Precision trade-off is concentrated in dusty/panel errors.

The next analysis should report:

1. cracked GT found by both models
2. recovered by Exp10
3. lost by Exp10
4. missed by both
5. per-class changes in false positives
6. optional McNemar/paired significance analysis if the existing project tooling can support it

This keeps the final model decision evidence-based rather than relying only on aggregate mAP values.

