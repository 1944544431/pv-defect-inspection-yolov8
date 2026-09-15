# Exp3 / Exp6 / Exp7 / Exp8 实验结果

## Evaluation protocol

- Validation set: 950 images, 640×640 processed images.
- Cracked ground truths: 1,457.
- GT-level metric: one-to-one matching, IoU ≥ 0.50.
- Confidence threshold for saved candidates: 0.001.
- This is a custom GT-level paired analysis, not the official Ultralytics mAP/Recall metric.

## Experiments

| Exp | Strategy |
|---|---|
| Exp3 | YOLOv8s, full image, 640×640 |
| Exp6 | YOLOv8s, full image, 1280×1280 |
| Exp7 | 320×320 tiles, 20% overlap, each tile resized to 640×640, tile-only |
| Exp8 | Full-image 640×640 + 320×320 tiled inference, merged by class-aware NMS |

## GT-level Recall

| Size bin | Exp3 | Exp6 | Exp7 | Exp8 |
|---|---:|---:|---:|---:|
| <0.1% | 21.95% | 40.24% | 39.02% | **43.90%** |
| 0.1%-0.5% | 93.82% | 91.45% | 82.18% | **93.45%** |
| 0.5%-2% | 94.60% | 94.60% | 74.04% | **95.63%** |
| 2%-5% | 64.67% | 84.43% | 67.07% | **86.23%** |
| >=5% | 92.94% | **94.80%** | 27.88% | 92.57% |
| **Overall** | 86.48% | 89.22% | 65.82% | **90.25%** |

## Paired significance tests

Exact two-sided McNemar tests on the same 1,457 cracked GTs:

- Exp8 vs Exp3, overall: +3.77 pp, p = 4.693405e-07, significant.
- Exp8 vs Exp3, <0.1%: +21.95 pp, p = 7.629395e-06, significant.
- Exp8 vs Exp3, 2%-5%: +21.56 pp, p = 4.405936e-08, significant.
- Exp8 vs Exp6, overall: +1.03 pp, p = 0.2926371, not significant.

## Mechanism findings

Exp7 tile-only inference improved very small targets but severely degraded large-target localization. For >=5% GTs, Exp7 recall fell to 27.88%, and among Exp3-hit/Exp7-miss cases the highest Exp7 best IoU was only 0.498921, confirming that the drop was not caused by one-to-one matching competition.

Exp8 restored full-image context while retaining tiled local enlargement. Among Exp8 GT hits, 1,081 were matched to the full-image branch and 234 to the tile branch.

Compared with Exp3, Exp8 recovered 87 GTs and lost 32 (net +55). Compared with Exp6, Exp8 recovered 96 and lost 81 (net +15).

There were 40 GTs in the four-model analysis where Exp3 missed, Exp7 recovered, etc.; in particular, 28 GTs were missed by Exp3 and Exp6 but found by both Exp7 and Exp8, while 4 GTs were missed by Exp3, Exp6 and Exp7 but found by Exp8.

## Interpretation

The experiment supports a hybrid inference design: full-image inference preserves global spatial context and large-object localization, while tiled inference supplies additional local resolution for difficult small cracks. Exp8 produced the highest numerical GT-level Recall (90.25%), significantly improving over the 640 baseline, while its 1.03 pp gain over the 1280 baseline was not statistically significant.
