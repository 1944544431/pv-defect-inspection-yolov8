# Exp3 vs Exp10 Paired Test Analysis — 2026-09-20

## Scope

Paired GT-level comparison on the unchanged independent Test set:

- 921 images
- 1,370 cracked GT boxes
- Exp3: YOLOv8s + 640
- Exp10: YOLOv8s + 640 + 5% hard-miss oversampling
- IoU >= 0.50 counts as a GT hit
- Predictions generated at conf=0.001 for candidate-level paired analysis

## Overall paired result

| Category | Count |
|---|---:|
| Both found | 989 |
| Recovered by Exp10 | 110 |
| Lost by Exp10 | 56 |
| Missed by both | 215 |

Therefore Exp10 has a net gain of 54 cracked GT hits over Exp3 in this paired candidate-level analysis.

Custom paired recall:

- Exp3: 76.28%
- Exp10: 80.22%
- Difference: +3.94 percentage points

Exact McNemar paired-test p-value: 3.3575e-05.

This p-value indicates a strong paired difference under this specific GT-level matching protocol. It is not a substitute for standard Ultralytics Test metrics.

## By crack size

| Size bin | GT | Exp3 Recall | Exp10 Recall | Recovered | Lost | Delta |
|---|---:|---:|---:|---:|---:|---:|
| <0.1% | 180 | 50.56% | 59.44% | 21 | 5 | +8.89 pp |
| 0.1%-0.5% | 405 | 66.91% | 78.02% | 62 | 17 | +11.11 pp |
| 0.5%-2% | 306 | 81.05% | 80.72% | 14 | 15 | -0.33 pp |
| 2%-5% | 94 | 79.79% | 79.79% | 6 | 6 | 0.00 pp |
| >=5% | 385 | 93.51% | 91.95% | 7 | 13 | -1.56 pp |

The gain is therefore concentrated in cracks smaller than 0.5% of image area. Exp10 shows no benefit for medium/large cracks and a slight regression for >=5% cracks.

## Combined with official Test evaluation

Official Ultralytics Test metrics:

- Overall mAP50: 0.626 -> 0.649 (+2.3 pp)
- Overall Recall: 0.576 -> 0.645 (+6.9 pp)
- Overall Precision: 0.737 -> 0.686 (-5.1 pp)
- Cracked Recall: 0.552 -> 0.604 (+5.2 pp)
- Cracked mAP50: 0.543 -> 0.553 (+1.0 pp)
- Cracked mAP50-95: 0.280 -> 0.282 (+0.2 pp)
- Overall mAP50-95: 0.401 -> 0.399 (-0.2 pp)

## Decision

Exp10 is a **real improvement for the primary small-crack detection objective**, not merely a validation-set improvement. The paired analysis directly supports that the gain comes mainly from <0.5% crack targets.

However, Exp10 also lowers overall Precision and substantially hurts dusty Test recall (0.303). Therefore it should remain a candidate rather than being declared the unconditional final model.

## Next experiment recommendation

Do not immediately jump from 5% to 10% oversampling.

Before another training run, perform a Test-set false-positive / per-class change analysis for Exp3 vs Exp10, especially:

- dusty missed / false-positive changes
- panel false-positive changes
- whether the overall precision drop is concentrated in dusty-vs-panel or other class confusions

If the precision loss is acceptable for the project's final objective, a modest increase from 5% may be justified. If the loss is concentrated in dusty and is unacceptable, keep 5% and investigate a more targeted hard-case composition rather than simply increasing the oversampling ratio.

