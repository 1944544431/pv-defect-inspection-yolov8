# Project Progress

## Current Milestone

**YOLOv8n baseline + Gaussian blur Experiment 2 + YOLOv8s capacity Experiment 3 + higher-resolution Experiment 4 completed — 832px did not improve test performance; post-Experiment 4 error analysis and tiled/local-crop diagnostic completed; keep YOLOv8s@640 as the reference configuration and target local small-defect scale in Experiment 5.**

### Completed
- Initialized project `pv-defect-inspection-yolov8`.
- Selected Solar PV Maintenance Combined Dataset v3.
- Audited source groups and duplicate images.
- Built a joint source-group + exact-hash split planner.
- Converted mixed polygon annotations to standard YOLO Detection boxes.
- Visually reviewed annotation conflicts and encoded the decisions in the final dataset builder.
- Built `dataset/processed/v1_clean`.
- Completed final clean-dataset audit.
- Trained the first YOLOv8n baseline for 100 epochs on CUDA:0.
- Evaluated the best baseline checkpoint on the held-out `test` split.
- Built and audited `dataset/processed/v2_blur_aug` with Gaussian-blurred training images.
- Trained Experiment 2 with the same YOLOv8n training configuration.
- Evaluated Experiment 2 on the same held-out `test` split.
- Trained Experiment 3 using YOLOv8s on the unchanged `v1_clean` dataset.
- Evaluated Experiment 3 on the same held-out `test` split.
- Trained Experiment 4 using YOLOv8s with 832px input resolution on the unchanged `v1_clean` dataset.
- Evaluated Experiment 4 on the same held-out `test` split.
- Performed post-Experiment 4 error analysis on `cracked` and `dusty` using the Experiment 3 YOLOv8s checkpoint.
- Corrected the prediction-output path used during zero-prediction analysis and verified the actual complete zero-prediction set.
- Performed a four-way tiled/local-crop diagnostic on all 36 complete zero-prediction images.
- Confirmed that `pv_crack-26` / `pv_crack-152` are retained as valid `cracked` hard examples after visual review rather than being automatically removed based on box size.
- Quantified the `cracked` training-set size distribution to guide the next experiment.

### Final dataset statistics
- Total images: 6371
- Train: 4500
- Valid: 950
- Test: 921
- Classes: `bird_drop`, `cracked`, `dusty`, `panel`
- Exact duplicate leakage across splits: 0
- Source-group overlap across splits: 0
- Missing labels: 0
- Invalid/orphan annotation issues: 0

### YOLOv8n baseline
- Model: `yolov8n.pt`
- Image size: 640
- Epochs: 100
- Batch: 8
- Device: RTX 3060 Laptop GPU / CUDA:0
- Ultralytics: 8.4.131
- PyTorch: 2.5.1+cu121
- Test Precision: 0.739
- Test Recall: 0.517
- Test mAP50: 0.609
- Test mAP50-95: 0.381
- Strongest class on test: `panel` (mAP50 0.913)
- Main test weaknesses: `cracked` mAP50 0.495, `dusty` mAP50 0.425, `bird_drop` recall 0.264

### Experiment 2 — Gaussian blur augmentation
- Model: `yolov8n.pt`
- Additional training images: 742 Gaussian-blurred images generated from 30% of train images containing `cracked`
- Validation/test data unchanged from v1_clean
- Test Precision: 0.693
- Test Recall: 0.538
- Test mAP50: 0.611
- Test mAP50-95: 0.401
- Overall mAP50 delta vs baseline: +0.002
- Overall mAP50-95 delta vs baseline: +0.020
- Overall precision delta: -0.046
- Overall recall delta: +0.021
- `cracked` mAP50: 0.495 → 0.525
- `cracked` mAP50-95: 0.253 → 0.272
- `dusty` mAP50: 0.425 → 0.376
- `panel` remained the strongest class but mAP50 decreased slightly: 0.913 → 0.903

### Experiment 3 — YOLOv8s model capacity comparison
- Model: `yolov8s.pt`
- Dataset: unchanged `v1_clean`
- Same image size, epochs, batch size, device, workers, optimizer selection, and seed as the YOLOv8n baseline
- Test Precision: 0.737
- Test Recall: 0.576
- Test mAP50: 0.626
- Test mAP50-95: 0.401
- Recall delta vs baseline: +0.059
- mAP50 delta vs baseline: +0.017
- mAP50-95 delta vs baseline: +0.020
- `cracked` mAP50: 0.495 → 0.543
- `dusty` mAP50: 0.425 → 0.452
- `panel` mAP50: 0.913 → 0.914
- `bird_drop` mAP50: 0.605 → 0.596; test set contains only 3 images for this class, so this estimate is unstable
- Best checkpoint: `runs/detect/runs/yolov8s_exp3_capacity-2/weights/best.pt`
- Test results: `runs/detect/yolov8s_exp3_capacity_test`

### Experiment 4 — Higher input resolution (832)
- Model: `yolov8s.pt`
- Dataset: unchanged `v1_clean`
- Image size: 832
- Epochs: 100
- Batch: 4
- Test Precision: 0.753
- Test Recall: 0.566
- Test mAP50: 0.622
- Test mAP50-95: 0.387
- mAP50 delta vs Experiment 3: -0.004
- mAP50-95 delta vs Experiment 3: -0.014
- `cracked` mAP50: 0.543 → 0.539
- `dusty` mAP50: 0.452 → 0.425
- `panel` mAP50: 0.914 → 0.916
- `bird_drop` mAP50: 0.596 → 0.609; test set contains only 3 images for this class, so this estimate is unstable
- Training time: 4.322 hours, compared with 2.411 hours for Experiment 3
- Best checkpoint: `runs/detect/runs/yolov8s_exp4_832/weights/best.pt`
- Test results: `runs/detect/yolov8s_exp4_832_test`

### Post-Experiment 4 error analysis
- Reference checkpoint: Experiment 3 YOLOv8s at 640px.
- Target classes: `cracked` (class 1) and `dusty` (class 2).
- Prediction output directory: `runs/detect/runs/exp5_error_analysis/labels`.
- Test images containing `cracked` or `dusty`: 630.
- Images with at least one class-1/class-2 prediction TXT: 594.
- Complete zero-prediction images: 36.
- All 36 complete zero-prediction images contain `cracked`; none are `dusty`.
- Complete zero-prediction set contains 75 `cracked` GT instances.
- Median GT box area ratio within the zero-prediction set: 0.00365234375.
- Minimum GT box area ratio: 0.00031311035.
- Zero-prediction images are concentrated in several source-name families, so source-specific difficulty may also contribute.
- Detailed notes are recorded in `docs/error_analysis.md`.

### Tiled/local-crop diagnostic
- Applied to all 36 complete zero-prediction images using the Experiment 3 YOLOv8s checkpoint.
- Each image was split into four quadrants and each crop was resized/predicted at 640px.
- 27/36 images (75.0%) produced at least one `cracked` prediction after local tiling.
- 9/36 images (25.0%) remained undetected after tiling.
- Total tiled class-1 predictions: 92.
- These are diagnostic image-level results, not a valid merged detection recall/mAP measurement.
- The result supports local target scale as an important contributor to the original full-image misses.
- The 9 residual tiled misses were all `good-*` images, each with one `cracked` GT box and normalized area 0.001406–0.007344.

### Cracked training-set size distribution
- Total `cracked` training instances: 6486.
- Area < 0.001: 669 instances (10.3%).
- Area < 0.0025: 1508 instances (23.3%).
- Area < 0.005: 2618 instances (40.4%).
- Area < 0.01: 3583 instances (55.2%).
- Median area ratio: 0.0072998046875.
- Mean area ratio: 0.1259765957.

### Current conclusion
The strongest current reference configuration is YOLOv8s at 640px. Increasing model capacity from YOLOv8n to YOLOv8s produced a modest improvement, while Gaussian blur was not a broad improvement and 832px increased cost without improving held-out test performance. Error analysis now provides direct diagnostic evidence that local enlargement can recover many originally missed cracked images, while the residual misses remain very small and may also reflect weak visual cues or source-domain differences. Large-box `pv_crack-26` / `pv_crack-152` examples are retained as valid severe-crack samples based on visual review.

### Next step
Before Experiment 5, build a single-factor local-crop/small-object augmentation dataset from the unchanged `v1_clean` source. Keep validation/test unchanged, keep YOLOv8s@640 as the reference configuration, and compare against Experiment 3 using the same training/evaluation protocol.
