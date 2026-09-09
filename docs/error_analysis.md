# Error Analysis — Post Experiment 4

## Scope
Error analysis was performed using the best YOLOv8s checkpoint from Experiment 3:
`runs/detect/runs/yolov8s_exp3_capacity-2/weights/best.pt`

The analysis focused on `cracked` (class 1) and `dusty` (class 2) on the held-out test split.

## Prediction setup
- Input size: 640
- Device: CUDA:0
- Confidence threshold: 0.25
- Prediction classes: `1,2`
- Prediction labels were saved under `runs/detect/runs/exp5_error_analysis/labels`.

## Corrected zero-prediction analysis
An initial zero-prediction count of 630 images was found to be invalid because the prediction directory path was initially specified incorrectly. After correcting the path, the actual prediction directory contained 598 TXT files.

Among the 630 test images containing at least one `cracked` or `dusty` ground-truth instance:
- 594 images had at least one class-1/class-2 prediction TXT file.
- 36 images had no class-1/class-2 prediction at all.

Therefore, the verified complete zero-prediction set is **36 images**, not 630.

## Composition of the 36 zero-prediction images
- All 36 images contain `cracked` (class 1).
- No `dusty` (class 2) image is present in this complete zero-prediction set.
- Total `cracked` ground-truth instances: 75.
- Median ground-truth box area ratio: 0.00365234375 of the full image.
- Mean ground-truth box area ratio: 0.0802335310.
- Minimum ground-truth box area ratio: 0.00031311035.
- Maximum ground-truth box area ratio: 1.0.

These measurements indicate that small/finely localized cracks are a strong candidate error mode. However, the maximum area ratio of 1.0 also shows that some zero-prediction cases may contain anomalous annotations, so the complete zero-prediction set should not be interpreted as a pure small-object benchmark.

## Source-pattern observation
The 36 zero-prediction images are concentrated in several source-name families, including `cracked-321`, `cracked-436`, `cracked-38`, `cracked-435`, `pv_crack-26`, `pv_crack-152`, `good-*`, and `Rusak969`. This concentration suggests that source/domain characteristics may contribute in addition to object size.

## Current interpretation
1. Small or finely localized cracks are the leading hypothesis for a substantial portion of the verified complete misses.
2. A small number of very large or whole-image `cracked` boxes are annotation-quality anomalies that require manual inspection before using them to justify a modeling change.
3. The analysis does **not** justify the causal statement that all or 78% of misses are caused by small objects; that percentage depends on image-level categorization rules and should be treated as a working hypothesis rather than a proven cause.
4. Experiment 4 already tested a simple increase from 640px to 832px with YOLOv8s and did not improve held-out test performance (mAP50-95 0.401 -> 0.387). Therefore, a future small-object experiment should not assume that simply increasing the full-image resolution will solve the problem.

## Next experimental direction
Keep YOLOv8s at 640px as the fixed reference configuration. Before starting Experiment 5, manually inspect the anomalous `pv_crack-26` / `pv_crack-152` annotations and a small sample of the concentrated zero-prediction source families. The next intervention should target small/finely localized defects or source-specific difficulty, while keeping the experiment single-factor and avoiding stacked changes.
