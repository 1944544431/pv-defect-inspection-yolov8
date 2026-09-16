# Independent Final Test Results

## 1. Test set

The processed dataset provides an independent `test` split:

- Test images: 921
- Test label files: 921
- Images containing `cracked`: 596
- Cracked ground truths: 1,370
- `cracked` class ID: 1

This test set was not used to select the Exp3–Exp8 inference strategy.

## 2. Evaluation protocol

The final comparison uses the same custom GT-level metric family used during the development experiments:

- Target class: `cracked`
- Candidate confidence threshold: 0.001
- IoU threshold: 0.50
- One-to-one GT/prediction matching
- One GT can be matched to at most one prediction and vice versa
- Primary metric: cracked GT-level Recall = matched cracked GT / total cracked GT

This is a paired custom GT-level evaluation, not official Ultralytics mAP or Recall.

## 3. Compared methods

| Method | Inference strategy |
|---|---|
| Exp3 | YOLOv8s, full image, 640×640 |
| Exp6 | YOLOv8s, full image, 1280×1280 |
| Exp8 | Full image 640×640 + 320×320 tiles with 20% overlap, tile inputs resized to 640×640, class-aware global NMS |

## 4. Overall results

| Method | Hit | Total cracked GT | Recall |
|---|---:|---:|---:|
| Exp3 | 1,014 | 1,370 | 74.01% |
| Exp6 | 1,060 | 1,370 | 77.37% |
| Exp8 | **1,080** | 1,370 | **78.83%** |

Relative differences:

- Exp6 vs Exp3: +3.36 percentage points
- Exp8 vs Exp3: +4.82 percentage points
- Exp8 vs Exp6: +1.46 percentage points

## 5. Recall by cracked-object size

| Size bin | Exp3 | Exp6 | Exp8 |
|---|---:|---:|---:|
| <0.1% | 42.78% | 56.11% | **61.11%** |
| 0.1%-0.5% | 80.74% | 76.05% | **81.73%** |
| 0.5%-2% | 74.51% | **77.45%** | 77.12% |
| 2%-5% | 63.83% | 71.28% | **75.53%** |
| >=5% | 83.64% | **90.13%** | 86.23% |

The largest numerical gains of Exp8 over Exp3 occur for `<0.1%` and `2%-5%` targets.

## 6. Paired exact McNemar tests

### Exp3 vs Exp8

Overall discordant pairs:

- Exp3 hit / Exp8 miss: 40
- Exp3 miss / Exp8 hit: 106
- Exact two-sided p = **4.448054793e-08**

The paired difference is statistically significant at the 0.05 level.

By size:

| Size bin | Exp8 recovered | Exp8 lost | Exact p |
|---|---:|---:|---:|
| <0.1% | 36 | 3 | 3.608874977e-08 |
| 0.1%-0.5% | 18 | 14 | 0.5966148959 |
| 0.5%-2% | 17 | 9 | 0.1686375439 |
| 2%-5% | 12 | 1 | 0.00341796875 |
| >=5% | 23 | 13 | 0.132498164 |

Significant size groups are `<0.1%` and `2%-5%` under the unadjusted 0.05 threshold.

### Exp6 vs Exp8

Overall discordant pairs:

- Exp6 hit / Exp8 miss: 125
- Exp6 miss / Exp8 hit: 145
- Exact two-sided p = **0.2475085852**

The paired difference is not statistically significant at the 0.05 level.

By size:

| Size bin | Exp8 recovered | Exp8 lost | Exact p |
|---|---:|---:|---:|
| <0.1% | 30 | 21 | 0.2624375357 |
| 0.1%-0.5% | 49 | 26 | 0.01058211705 |
| 0.5%-2% | 22 | 23 | 1.0 |
| 2%-5% | 14 | 10 | 0.5412561893 |
| >=5% | 30 | 45 | 0.1053422689 |

The `0.1%-0.5%` group shows a significant paired difference in the unadjusted size-specific test, but the overall Exp6 vs Exp8 difference is not significant.

## 7. Interpretation

The independent test set confirms the main development finding without reproducing the validation-set numbers exactly. Exp8 gives the highest numerical cracked GT-level Recall among the three compared methods, and its improvement over Exp3 is statistically significant in the paired exact McNemar test.

The strongest Exp8-over-Exp3 gains occur for extremely small cracks (`<0.1%`) and medium-small cracks (`2%-5%`). This is consistent with the intended role of the tile branch: increasing local effective resolution for difficult targets while the full-image branch preserves global context.

Exp8 should not be described as statistically superior to Exp6 on the final test set, because the overall paired comparison is not significant (`p = 0.248`). The evidence supports describing Exp8 as the highest numerical performer on this test set, with a statistically significant improvement over the 640 baseline.

## 8. Reproducibility files

- `evaluate_final_test.py` — runs Exp3/Exp6/Exp8 on the independent test set and writes per-GT and summary CSV files.
- `final_test_significance.py` — computes exact two-sided McNemar tests from `per_gt_final_test.csv` without requiring `statsmodels`.

Generated local result files are under `runs/final_test_evaluation/` and are treated as experiment artifacts rather than source code.
