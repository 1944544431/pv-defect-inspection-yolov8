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

Exp7 tile-only inference improved very small targets but severely degraded large-target localization. For >=5% GTs, Exp7 recall fell to 27.88%. Among Exp3-hit/Exp7-miss cases in this size bin, the highest Exp7 best IoU was only 0.498921; there were no Exp7 misses with best IoU >= 0.50. This supports genuine localization degradation rather than one-to-one matching competition as the main explanation for the drop.

Exp8 restored full-image context while retaining tiled local enlargement. Among Exp8 GT hits, 1,081 were matched to the full-image branch and 234 to the tile branch, so the final matched hits were approximately 82.2% full-image and 17.8% tile-sourced.

Compared with Exp3, Exp8 recovered 87 GTs and lost 32 (net +55). By size bin, the net gains were +18 (<0.1%), -2 (0.1%-0.5%), +4 (0.5%-2%), +36 (2%-5%), and -1 (>=5%). The strongest gains therefore occur in the <0.1% and 2%-5% groups.

Compared with Exp6, Exp8 recovered 96 GTs and lost 81 (net +15). The corresponding net changes by size bin were +3, +11, +4, +3, and -6 from smallest to largest.

Among GTs missed by both Exp3 and Exp6 but found by Exp8, there were 32 cases: 9 (<0.1%), 6 (0.1%-0.5%), 4 (0.5%-2%), 12 (2%-5%), and 1 (>=5%). Of these 32 unique Exp8 recoveries, 29 were ultimately matched to the tile branch and 3 to the full-image branch. This provides direct evidence that the tile branch contributes detections unavailable to both full-image baselines.

The four-model patterns further show 330 GTs with pattern 1101 (Exp3 hit, Exp6 hit, Exp7 miss, Exp8 hit), indicating that the hybrid design restores cases lost by tile-only inference while retaining the full-image detections. There were also 28 GTs with pattern 0011 (Exp3 and Exp6 miss, Exp7 and Exp8 hit) and 4 GTs with pattern 0001 (all three preceding experiments miss, Exp8 hit).

## Interpretation

The experiment supports a hybrid inference design: full-image inference preserves global spatial context and large-object localization, while tiled inference supplies additional local resolution for difficult small cracks. Exp8 produced the highest numerical GT-level Recall (90.25%), significantly improving over the 640 baseline, while its 1.03 pp gain over the 1280 baseline was not statistically significant.

The key empirical pattern is that the tile branch is most useful as a complementary path rather than a replacement for full-image inference. Exp7 alone raised very-small-target recall but caused severe large-target localization degradation; Exp8 recovered the large-target behavior while retaining additional small-target detections.
