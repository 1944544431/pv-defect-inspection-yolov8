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

These measurements indicate that small/finely localized cracks are a strong candidate error mode. However, the maximum area ratio of 1.0 also shows that some zero-prediction cases contain very large or whole-image `cracked` boxes, so the complete zero-prediction set should not be interpreted as a pure small-object benchmark.

## Large-box annotation review
The `pv_crack-26` and `pv_crack-152` samples were reviewed visually by the project owner and confirmed as valid `cracked` examples. Their large or whole-image boxes are retained as legitimate representations of severe/large-area cracked defects rather than being automatically removed based only on box size.

Accordingly, the current analysis does **not** treat these samples as confirmed annotation errors. The appropriate interpretation is that they are hard examples with unusually large crack extents, and their presence should be considered when analyzing model behavior.

## Source-pattern observation
The 36 zero-prediction images are concentrated in several source-name families, including `cracked-321`, `cracked-436`, `cracked-38`, `cracked-435`, `pv_crack-26`, `pv_crack-152`, `good-*`, and `Rusak969`. This concentration suggests that source/domain characteristics may contribute in addition to object size.

## Tiled/local-crop diagnostic
A four-way spatial tiling diagnostic was run on the 36 complete zero-prediction images using the same Experiment 3 YOLOv8s checkpoint. Each image was split into TL/TR/BL/BR quadrants and each crop was independently resized/predicted at 640px with class 1 only.

Results:
- 36 images were tested.
- 27/36 images (75.0%) produced at least one `cracked` prediction after local tiling.
- 9/36 images (25.0%) remained completely undetected after tiling.
- The tiled diagnostic generated 92 class-1 predictions across the 36 images.

Because predictions from separate tiles were not merged back into original-image coordinates, these counts are an image-level diagnostic rather than a valid detection mAP/recall measurement. The result nevertheless provides strong evidence that reduced target scale in the full-image input is an important contributor to the original zero-prediction behavior.

The tiled diagnostic also showed that `pv_crack-26` / `pv_crack-152` examples can be detected at high confidence in local crops, so their large GT boxes should not be interpreted as proof of annotation failure.

## Residual 9 tiled misses
The 9 images that remained undetected after tiling were all `good-*` samples. Each contained exactly one `cracked` GT box with normalized box area ratios between 0.001406 and 0.007344. These are still small targets, suggesting that very weak visual cues and/or source-domain differences may remain after simple spatial zooming.

## Training-set crack size distribution
On the final clean training split (`v1_clean`), there are 6486 `cracked` instances. Their normalized GT box area statistics are:
- Area < 0.001: 669 instances (10.3%).
- Area < 0.0025: 1508 instances (23.3%).
- Area < 0.005: 2618 instances (40.4%).
- Area < 0.01: 3583 instances (55.2%).
- Median area ratio: 0.0072998046875.
- Mean area ratio: 0.1259765957.

Thus, more than half of all training `cracked` instances occupy less than 1% of the image area, while more than 40% occupy less than 0.5%. This supports prioritizing a small-defect intervention rather than assuming that full-image resolution scaling alone is sufficient.

## Current interpretation
1. Small or finely localized cracks are the leading current hypothesis for a substantial portion of complete misses.
2. The four-way tiling diagnostic provides direct evidence that local enlargement can recover detections for many originally missed images (27/36, 75.0%), while remaining misses show that scale is not the only difficulty.
3. `pv_crack-26` / `pv_crack-152` large boxes are currently treated as valid severe-crack annotations based on visual review, not as confirmed label errors.
4. Source-family concentration suggests that acquisition/domain characteristics may contribute to the remaining errors.
5. The analysis does **not** justify a causal statement that 75% of misses are caused by small objects; 75% is the proportion of zero-prediction images that became detectable under the tiled diagnostic.
6. Experiment 4 already tested a simple increase from 640px to 832px with YOLOv8s and did not improve held-out test performance (mAP50-95 0.401 -> 0.387). Therefore, a future small-object experiment should target local object scale rather than simply increasing the full-image input resolution.

## Next experimental direction
Keep YOLOv8s at 640px as the fixed reference configuration. The next experiment should introduce a **single-factor local-crop/small-object augmentation intervention** on the training data, while leaving validation and test data unchanged. The intervention should be evaluated against the Experiment 3 YOLOv8s@640 reference using the same training/evaluation protocol.
