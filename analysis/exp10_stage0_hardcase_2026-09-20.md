# Exp10 Stage 0 — Train Hard-case Analysis (2026-09-20)

## Purpose

Use the current primary model, Exp3 YOLOv8s + 640x640, to analyze **training-set** cracked ground truths and identify hard cases before creating the Exp10 training set.

This stage does not modify the original dataset or any validation/test data.

## Setup

- Baseline model: `runs/detect/runs/yolov8s_exp3_capacity-2/weights/best.pt`
- Dataset: `dataset/processed/v1_clean`
- Train images: 4,500
- Images containing cracked GT: 2,474
- Cracked GT boxes: 6,486
- Prediction confidence for analysis: 0.001
- GT/prediction matching IoU: 0.50
- Deployment-style confidence reference: 0.25

## Results

| Category | Count | Rate |
|---|---:|---:|
| Cracked GT total | 6,486 | 100.00% |
| True miss | 241 | 3.72% |
| Weak hit (matched, conf < 0.25) | 1,094 | 16.87% |
| Solid hit (matched, conf >= 0.25) | 5,151 | 79.41% |

There were 109 images containing at least one true missed cracked GT.

## Area distribution of all cracked GT

| GT area fraction | Count |
|---|---:|
| <0.1% | 669 |
| 0.1%-0.5% | 1,949 |
| 0.5%-2% | 1,612 |
| 2%-5% | 598 |
| >=5% | 1,658 |

## Area distribution of true missed cracked GT

| GT area fraction | Count |
|---|---:|
| <0.1% | 147 |
| 0.1%-0.5% | 57 |
| 0.5%-2% | 18 |
| 2%-5% | 6 |
| >=5% | 13 |

Therefore, 204/241 = 84.65% of the true missed cracked GT are smaller than 0.5% of the image area. This provides direct evidence that very small cracks are the dominant part of the current train-set hard-miss population.

## Exp10 Stage 1 dataset

The first intervention is deliberately conservative:

- Keep all 4,500 original training images.
- Select the 109 images containing true Exp3 hard misses.
- Oversample only these images.
- No copy-paste.
- No loss/source-code changes.
- No input-size change.
- No inference tiling.
- No validation/test modification.
- Add exactly 225 image copies, i.e. 5% of the original 4,500-image training set.
- Final training set: 4,725 images.

Construction completed at:

`dataset/processed/v1_exp10_hard5`

The original `v1_clean` dataset remains unchanged.

## Interpretation

The hard-case criterion for Exp10 is based on **actual model failure**, not only on small GT area. The area statistics are used to characterize the failure population and justify the small-crack focus.

The first training experiment will test whether modest oversampling of true hard-miss images improves cracked generalization without reproducing the Test degradation observed in Exp9.

