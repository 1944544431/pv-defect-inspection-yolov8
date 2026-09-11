# Project Progress

## Current Milestone

**YOLOv8n baseline + Gaussian blur Experiment 2 + YOLOv8s capacity Experiment 3 + higher-resolution Experiment 4 + tiled/local error analysis + Experiment 5 local-crop augmentation completed. YOLOv8s@640 on `v1_clean` remains the strongest reference configuration.**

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
- Built `dataset/processed/v2_local_crop_aug` for Experiment 5.
- v2_local_crop_aug adds 338 local-crop training images selected from 1125 training images containing small `cracked` targets, using a 30% selection fraction and seed 42.
- Validation and test splits were copied unchanged from `v1_clean`.
- Strict v2 annotation audit completed with zero invalid annotations across train/valid/test.
- Hash audit of the generated v2 dataset found 0 duplicate image pairs.
- Added reproducible scripts `scripts/build_local_crop_aug_dataset.py` and `scripts/audit_local_crop_aug_v2.py` to the repository.
- Trained Experiment 5 with YOLOv8s@640 using `v2_local_crop_aug`.
- Evaluated Experiment 5 on the unchanged held-out test split.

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

### Experiment 5 dataset — v2_local_crop_aug
- Base dataset: `dataset/processed/v1_clean`.
- Training candidate images containing a small `cracked` target (`area < 0.01`): 1125.
- Selected candidates: 338 (30%, seed 42).
- Generated local crops: 338; skipped: 0.
- Crop strategy: approximately 60% of the original short-side, centered on a selected small cracked target, then resized to 640×640.
- Resulting split sizes: train 4838, valid 950, test 921.
- Strict annotation audit: 0 invalid annotations across train/valid/test.
- Hash audit: 0 duplicate image pairs.
- v2 class instance counts: train {bird_drop: 33, cracked: 7540, dusty: 868, panel: 4696}; valid {bird_drop: 30, cracked: 1457, dusty: 177, panel: 892}; test {bird_drop: 30, cracked: 1370, dusty: 178, panel: 950}.
- `valid` and `test` remain unchanged copies of `v1_clean`.

### Experiment 5 — Local Crop Augmentation Result
- Best checkpoint: `runs/detect/runs/yolov8s_exp5_local_crop-2/weights/best.pt`.
- Test Precision: 0.651
- Test Recall: 0.604
- Test mAP50: 0.625
- Test mAP50-95: 0.394
- `cracked` test mAP50: 0.538; mAP50-95: 0.271
- `dusty` test mAP50: 0.394
- `panel` test mAP50: 0.913
- Compared with Experiment 3: overall mAP50 -0.001, mAP50-95 -0.007, recall +0.028, precision -0.086, `cracked` mAP50 -0.005, `cracked` mAP50-95 -0.009, `dusty` mAP50 -0.058, `panel` mAP50 -0.001.
- The run reached epoch 90 before a Windows DataLoader worker failed; the environment was repaired and training resumed from `last.pt` for epochs 91–100. The recovery is recorded in `docs/experiment5_local_crop.md`.
- Conclusion: this specific local-crop augmentation did not improve the held-out test performance. It increased recall but substantially reduced precision and degraded `dusty`.

### Current conclusion
The strongest reference remains YOLOv8s at 640px on `v1_clean`. Model-capacity scaling from YOLOv8n to YOLOv8s helped, Gaussian blur was not a broad improvement, 832px increased cost without improving test performance, and generic local-crop augmentation did not improve the held-out test metrics. The tiled diagnostic still indicates that local target scale matters, but generic local crops alone are insufficient as an end-to-end intervention.

### Next step
Do not stack another augmentation onto Experiment 5. Return to the YOLOv8s@640 + `v1_clean` reference and analyze the remaining `cracked` and `dusty` errors more precisely before selecting the next single-factor intervention.
