# Experiment Log

## Dataset v1 — Final Clean Dataset

### Source
- Dataset: Solar PV Maintenance Combined Dataset
- Export: Roboflow v3, YOLOv8 export
- Raw dataset location: `dataset/raw/v3`

### Raw dataset audit
- Images: 6437
- Source groups: 608
- Exact duplicate groups: 66
- Cross-split exact duplicate groups in the raw export: 51
- Cross-source exact duplicate groups: 8
- Annotation rows: 16904
- Original 5-column detection rows: 15756
- Polygon rows: 1148
- Unexpected annotation rows: 0

### Cleaning method
1. Keep `dataset/raw/v3` immutable.
2. Convert variable-length polygon annotations to standard YOLO 5-column detection boxes.
3. Treat source groups and exact image hashes as joint connected components for split planning.
4. Use a class-aware 70/15/15 target split with explicit handling for the rare `bird_drop` class.
5. Review exact-duplicate annotation conflicts visually before selecting a representative.
6. Select one representative image per exact hash.

### Manual annotation review
Thirteen exact-duplicate conflict groups were visually reviewed. The user selected the preferred annotation copy for each group; the final builder records these decisions in `cleanup_manifest.csv`.

### Final dataset
Location: `dataset/processed/v1_clean`

- Images: 6371
- Train: 4500
- Valid: 950
- Test: 921

### Final class counts
| Split | bird_drop | cracked | dusty | panel |
|---|---:|---:|---:|---:|
| Train | 33 | 6486 | 854 | 4339 |
| Valid | 30 | 1457 | 177 | 892 |
| Test | 30 | 1370 | 178 | 950 |

### Final validation
- Unique exact hashes: 6371
- Cross-split exact duplicate groups: 0
- Within-split exact duplicate groups: 0
- Missing labels: 0
- Invalid/orphan annotation issues: 0
- Source-group overlap: 0 for all split pairs
- Exact-hash overlap: 0 for all split pairs
- Final audit status: VALID

## Experiment 1 — YOLOv8n Baseline

### Configuration
- Model: `yolov8n.pt` pretrained weights
- Task: object detection
- Image size: 640
- Epochs: 100
- Batch size: 8
- Device: CUDA:0, NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB)
- Workers: 2
- Optimizer: AdamW selected automatically by `optimizer=auto`
- Initial learning rate selected automatically: 0.00125
- AMP: enabled and checks passed
- Seed: 0
- Ultralytics: 8.4.131
- PyTorch: 2.5.1+cu121
- Dataset: `dataset/processed/v1_clean/data.yaml`
- Run directory: `runs/detect/runs/baseline_yolov8n_v1-2`

### Training result
- Training completed successfully: 100/100 epochs
- Total training time: 2.149 hours
- Model parameters: 3,011,628 during training; 3,006,428 after fusion during validation
- Best checkpoint: `runs/detect/runs/baseline_yolov8n_v1-2/weights/best.pt`

### Best checkpoint validation metrics
| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| all | 950 | 2556 | 0.773 | 0.582 | 0.692 | 0.448 |
| bird_drop | 3 | 30 | 1.000 | 0.155 | 0.598 | 0.307 |
| cracked | 553 | 1457 | 0.642 | 0.764 | 0.731 | 0.370 |
| dusty | 49 | 177 | 0.585 | 0.492 | 0.511 | 0.360 |
| panel | 783 | 892 | 0.866 | 0.916 | 0.931 | 0.754 |

### Test-set evaluation
The held-out test split was evaluated using the same best checkpoint without retraining.

- Test split: `test` (921 images)
- Command: `yolo detect val` with `split=test`, `imgsz=640`, `batch=8`, `device=0`
- Results directory: `runs/detect/baseline_yolov8n_v1_test`

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| all | 921 | 2528 | 0.739 | 0.517 | 0.609 | 0.381 |
| bird_drop | 3 | 30 | 1.000 | 0.264 | 0.605 | 0.295 |
| cracked | 596 | 1370 | 0.616 | 0.581 | 0.495 | 0.253 |
| dusty | 45 | 178 | 0.452 | 0.354 | 0.425 | 0.290 |
| panel | 690 | 950 | 0.888 | 0.869 | 0.913 | 0.685 |

### Baseline observations
- The baseline completed without runtime or CUDA errors.
- Validation overall mAP50 was 0.692 and mAP50-95 was 0.448; test-set mAP50 was 0.609 and mAP50-95 was 0.381.
- `panel` remained the strongest class on the held-out test set, with mAP50 = 0.913 and mAP50-95 = 0.685.
- `cracked` dropped from validation mAP50 = 0.731 to test mAP50 = 0.495, indicating weaker generalization for defect localization/classification.
- `dusty` was also weak on test, with mAP50 = 0.425 and recall = 0.354.
- `bird_drop` remained difficult because only 3 test images contain 30 instances; recall improved from 0.155 on validation to 0.264 on test, but remains low and the very small image count makes this estimate unstable.
- Overall, the baseline provides a fixed reference point for subsequent error analysis and model/data improvements.

## Experiment 2 — Gaussian Blur Augmentation

### Configuration
- Model: `yolov8n.pt` pretrained weights
- Task: object detection
- Image size: 640
- Epochs: 100
- Batch size: 8
- Device: CUDA:0, NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB)
- Workers: 2
- Optimizer: AdamW selected automatically by `optimizer=auto`
- Initial learning rate selected automatically: 0.00125
- AMP: enabled
- Seed: 0 for training; augmentation dataset generation seed: 42
- Ultralytics: 8.4.131
- PyTorch: 2.5.1+cu121
- Dataset: `dataset/processed/v2_blur_aug/data.yaml`
- Base dataset: `dataset/processed/v1_clean`
- Training augmentation dataset: 742 additional Gaussian-blurred images selected from 2474 train images containing `cracked` (30%)
- Validation and test splits were copied unchanged from `v1_clean`.
- Augmentation operation: Gaussian blur only, using 3x3 or 5x5 kernels.
- Augmentation manifest: `dataset/processed/v2_blur_aug/blur_aug_manifest.csv`
- v2 dataset audit: VALID; 7113 images; cross-split exact duplicate groups = 0; missing labels = 0; invalid/orphan annotation issues = 0.
- Run directory: `runs/detect/runs/yolov8n_exp2_blur`

### Training result
- Training completed successfully: 100/100 epochs
- Total training time: 2.286 hours
- Best checkpoint: `runs/detect/runs/yolov8n_exp2_blur/weights/best.pt`

### Best checkpoint validation metrics
| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| all | 950 | 2556 | 0.786 | 0.625 | 0.689 | 0.429 |
| bird_drop | 3 | 30 | 0.711 | 0.411 | 0.547 | 0.234 |
| cracked | 553 | 1457 | 0.738 | 0.709 | 0.722 | 0.360 |
| dusty | 49 | 177 | 0.795 | 0.480 | 0.558 | 0.372 |
| panel | 783 | 892 | 0.900 | 0.900 | 0.929 | 0.750 |

### Held-out test evaluation
- Test split: `test` (921 images)
- The test set is unchanged from `v1_clean` and contains 2528 instances.
- Results directory: `runs/detect/yolov8n_exp2_blur_test`

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| all | 921 | 2528 | 0.693 | 0.538 | 0.611 | 0.401 |
| bird_drop | 3 | 30 | 0.784 | 0.364 | 0.638 | 0.373 |
| cracked | 596 | 1370 | 0.652 | 0.575 | 0.525 | 0.272 |
| dusty | 45 | 178 | 0.414 | 0.348 | 0.376 | 0.275 |
| panel | 690 | 950 | 0.922 | 0.865 | 0.903 | 0.682 |

### Comparison with baseline
| Metric | Baseline Test | Experiment 2 Test | Delta |
|---|---:|---:|---:|
| Precision | 0.739 | 0.693 | -0.046 |
| Recall | 0.517 | 0.538 | +0.021 |
| mAP50 | 0.609 | 0.611 | +0.002 |
| mAP50-95 | 0.381 | 0.401 | +0.020 |

### Experiment 2 observations
- Gaussian blur produced a very small overall mAP50 increase (+0.002) and a larger mAP50-95 increase (+0.020), while precision decreased by 0.046 and recall increased by 0.021 on the held-out test set.
- `cracked` improved from mAP50 = 0.495 to 0.525 and mAP50-95 = 0.253 to 0.272, but recall decreased slightly from 0.581 to 0.575.
- `dusty` deteriorated substantially on test: mAP50 decreased from 0.425 to 0.376 and precision from 0.452 to 0.414, while recall remained nearly unchanged (0.354 to 0.348).
- `panel` changed little overall and remained the strongest class, although mAP50 decreased from 0.913 to 0.903.
- `bird_drop` metrics improved in mAP50 and mAP50-95, but the test set contains only 3 images, so this result should be treated as unstable evidence rather than a strong conclusion.
- Conclusion: Gaussian blur is not a broad improvement strategy for this dataset. It provides a modest positive effect for `cracked` and overall mAP50-95, but the gain is small and comes with a notable precision trade-off and a clear degradation on `dusty`.

### Next step
Do not stack additional augmentations or loss changes onto this experiment. Use the observed class-wise behavior to design the next single-factor experiment, with priority on the weak `dusty` class and the limited `cracked` generalization gain.

## Experiment 3 — YOLOv8s Model Capacity Comparison

### Configuration
- Model: `yolov8s.pt` pretrained weights
- Task: object detection
- Image size: 640
- Epochs: 100
- Batch size: 8
- Device: CUDA:0, NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB)
- Workers: 2
- Optimizer: AdamW selected automatically by `optimizer=auto`
- Initial learning rate selected automatically: 0.00125
- AMP: enabled
- Seed: 0
- Ultralytics: 8.4.131
- PyTorch: 2.5.1+cu121
- Dataset: `dataset/processed/v1_clean/data.yaml`
- Purpose: compare model capacity against the YOLOv8n baseline while keeping the dataset and training configuration otherwise unchanged.
- Run directory: `runs/detect/runs/yolov8s_exp3_capacity-2`

### Training result
- Training completed successfully: 100/100 epochs
- Total training time: 2.411 hours
- Model parameters: 11,137,148 during training; 11,127,132 after fusion during validation
- Model compute: 28.4 GFLOPs
- Best checkpoint: `runs/detect/runs/yolov8s_exp3_capacity-2/weights/best.pt`

### Best checkpoint validation metrics
| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| all | 950 | 2556 | 0.741 | 0.635 | 0.689 | 0.442 |
| bird_drop | 3 | 30 | 0.731 | 0.367 | 0.515 | 0.254 |
| cracked | 553 | 1457 | 0.703 | 0.748 | 0.735 | 0.365 |
| dusty | 49 | 177 | 0.659 | 0.525 | 0.579 | 0.387 |
| panel | 783 | 892 | 0.873 | 0.901 | 0.927 | 0.761 |

### Held-out test evaluation
The held-out test split was evaluated using the best YOLOv8s checkpoint without retraining.

- Test split: `test` (921 images)
- Command: `yolo detect val` with `split=test`, `imgsz=640`, `batch=8`, `device=0`, `workers=2`, `plots=True`
- Results directory: `runs/detect/yolov8s_exp3_capacity_test`

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| all | 921 | 2528 | 0.737 | 0.576 | 0.626 | 0.401 |
| bird_drop | 3 | 30 | 0.582 | 0.604 | 0.596 | 0.308 |
| cracked | 596 | 1370 | 0.699 | 0.552 | 0.543 | 0.280 |
| dusty | 45 | 178 | 0.714 | 0.315 | 0.452 | 0.313 |
| panel | 690 | 950 | 0.953 | 0.835 | 0.914 | 0.703 |

### Comparison with YOLOv8n baseline on the held-out test set
| Metric | YOLOv8n Baseline | Experiment 3 YOLOv8s | Delta |
|---|---:|---:|---:|
| Precision | 0.739 | 0.737 | -0.002 |
| Recall | 0.517 | 0.576 | +0.059 |
| mAP50 | 0.609 | 0.626 | +0.017 |
| mAP50-95 | 0.381 | 0.401 | +0.020 |
| cracked mAP50 | 0.495 | 0.543 | +0.048 |
| dusty mAP50 | 0.425 | 0.452 | +0.027 |
| panel mAP50 | 0.913 | 0.914 | +0.001 |
| bird_drop mAP50 | 0.605 | 0.596 | -0.009 |

### Experiment 3 observations
- Increasing model capacity from YOLOv8n to YOLOv8s produced the strongest overall improvement among the first three experiments on the held-out test set.
- Overall recall increased by 0.059 while precision remained nearly unchanged (-0.002).
- Overall mAP50 increased from 0.609 to 0.626, and mAP50-95 increased from 0.381 to 0.401.
- `cracked` improved from mAP50 = 0.495 to 0.543, while `dusty` improved from 0.425 to 0.452.
- `panel` remained essentially unchanged and continued to be the strongest class, with mAP50 = 0.914.
- `bird_drop` remained unstable because only 3 test images contain 30 instances; its mAP50 decreased slightly from 0.605 to 0.596 even though recall increased substantially from 0.264 to 0.604.
- The validation set showed the same general pattern: recall increased from 0.582 to 0.635 and `dusty` mAP50 increased from 0.511 to 0.579, while overall mAP50 changed little (0.692 to 0.689). The held-out test result therefore provides the more important evidence for this comparison.
- Conclusion: the YOLOv8s model is a better baseline candidate than YOLOv8n for the current dataset, mainly because of improved recall and better test-set performance on `cracked` and `dusty` without a meaningful precision penalty.

### Next step
Use YOLOv8s as the stronger baseline for the next single-factor experiment. Prioritize targeted improvement of `dusty` and `cracked`, while avoiding simultaneous changes to model size, augmentation, and loss settings.

## Experiment 4 — Higher Input Resolution (832)

### Configuration
- Model: `yolov8s.pt` pretrained weights
- Task: object detection
- Image size: 832
- Epochs: 100
- Batch size: 4
- Device: CUDA:0, NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB)
- Workers: 2
- Optimizer: AdamW selected automatically by `optimizer=auto`
- Initial learning rate selected automatically: 0.00125
- AMP: enabled and checks passed
- Seed: 0
- Ultralytics: 8.4.131
- PyTorch: 2.5.1+cu121
- Dataset: `dataset/processed/v1_clean/data.yaml`
- Purpose: test whether higher input resolution improves detection of fine-grained defects while keeping the YOLOv8s model and dataset fixed.
- Run directory: `runs/detect/runs/yolov8s_exp4_832`

### Training result
- Training completed successfully: 100/100 epochs
- Total training time: 4.322 hours
- Model parameters: 11,137,148 during training; 11,127,132 after fusion
- Model compute: 28.4 GFLOPs
- Best checkpoint: `runs/detect/runs/yolov8s_exp4_832/weights/best.pt`

### Best checkpoint validation metrics
| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| all | 950 | 2556 | 0.705 | 0.653 | 0.696 | 0.435 |
| bird_drop | 3 | 30 | 0.641 | 0.467 | 0.550 | 0.264 |
| cracked | 553 | 1457 | 0.616 | 0.743 | 0.724 | 0.340 |
| dusty | 49 | 177 | 0.725 | 0.476 | 0.573 | 0.377 |
| panel | 783 | 892 | 0.838 | 0.925 | 0.937 | 0.759 |

### Held-out test evaluation
The held-out test split was evaluated using the best YOLOv8s 832 checkpoint without retraining.

- Test split: `test` (921 images)
- Command: `yolo detect val` with `split=test`, `imgsz=832`, `batch=4`, `device=0`, `workers=2`, `plots=True`
- Results directory: `runs/detect/yolov8s_exp4_832_test`

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| all | 921 | 2528 | 0.753 | 0.566 | 0.622 | 0.387 |
| bird_drop | 3 | 30 | 1.000 | 0.457 | 0.609 | 0.274 |
| cracked | 596 | 1370 | 0.609 | 0.589 | 0.539 | 0.271 |
| dusty | 45 | 178 | 0.502 | 0.331 | 0.425 | 0.304 |
| panel | 690 | 950 | 0.902 | 0.886 | 0.916 | 0.699 |

### Comparison with Experiment 3 YOLOv8s at 640 on the held-out test set
| Metric | Experiment 3 YOLOv8s 640 | Experiment 4 YOLOv8s 832 | Delta |
|---|---:|---:|---:|
| Precision | 0.737 | 0.753 | +0.016 |
| Recall | 0.576 | 0.566 | -0.010 |
| mAP50 | 0.626 | 0.622 | -0.004 |
| mAP50-95 | 0.401 | 0.387 | -0.014 |
| cracked mAP50 | 0.543 | 0.539 | -0.004 |
| dusty mAP50 | 0.452 | 0.425 | -0.027 |
| panel mAP50 | 0.914 | 0.916 | +0.002 |
| bird_drop mAP50 | 0.596 | 0.609 | +0.013 |

### Experiment 4 observations
- Increasing the input resolution from 640 to 832 did not improve the held-out test mAP50 or mAP50-95 for the YOLOv8s model.
- Overall test mAP50 decreased slightly from 0.626 to 0.622, and mAP50-95 decreased from 0.401 to 0.387.
- Recall decreased from 0.576 to 0.566, although precision increased from 0.737 to 0.753.
- `cracked` changed very little (mAP50 0.543 to 0.539), while `dusty` decreased from 0.452 to 0.425.
- `panel` remained essentially unchanged and continued to be the strongest class, with mAP50 = 0.916.
- `bird_drop` mAP50 increased from 0.596 to 0.609, but the test set contains only 3 images for this class, so this difference is not strong evidence of a general improvement.
- The higher-resolution model required substantially more training time: 4.322 hours versus 2.411 hours for Experiment 3.
- Conclusion: higher input resolution to 832 is not retained as an improvement strategy for the current dataset. The YOLOv8s 640 configuration remains the stronger baseline because it provides slightly better overall test performance at lower computational cost.

### Next step
Return to the YOLOv8s 640 baseline and investigate a single data- or loss-level change targeted at `dusty` and `cracked`. Do not combine multiple changes in the next experiment.

## Experiment 5 — Local Crop Augmentation

### Configuration

* Model: `yolov8s.pt` pretrained weights
* Task: object detection
* Image size: 640
* Epochs: 100
* Batch size: 8
* Device: CUDA:0, NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB)
* Workers: 2
* Cache: disabled (`cache=False`)
* Optimizer: AdamW selected automatically by `optimizer=auto`
* Initial learning rate selected automatically: 0.00125
* AMP: enabled
* Seed: 0
* Ultralytics: 8.4.131
* PyTorch: 2.5.1+cu121
* Dataset: `dataset/processed/v2_local_crop_aug/data.yaml`
* Base dataset: `dataset/processed/v1_clean`
* Purpose: test whether local-crop training samples for small `cracked` targets improve the YOLOv8s@640 reference configuration.
* Run directory: `runs/detect/runs/yolov8s_exp5_local_crop-2`

### Experiment 5 dataset

* Candidate training images containing small `cracked` targets (`area < 0.01`): 1125
* Selected candidates: 338 (30%, seed 42)
* Generated local crops: 338; skipped: 0
* Original train images: 4500
* Final train images: 4838
* Valid images: 950
* Test images: 921
* Validation and test splits were copied unchanged from `v1_clean`.
* Strict annotation audit: 0 invalid annotations.
* Hash audit: 0 duplicate image pairs.
* v2 training instances: `bird_drop` 33, `cracked` 7540, `dusty` 868, `panel` 4696

### Training result

* Training reached epoch 90 before a Windows DataLoader worker failure interrupted the run.
* The environment was repaired and training was resumed from `weights/last.pt` for epochs 91–100.
* The final run completed 100 epochs and produced the final `best.pt` checkpoint.
* Best checkpoint: `runs/detect/runs/yolov8s_exp5_local_crop-2/weights/best.pt`

### Best checkpoint validation metrics

| Class     | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
| --------- | -----: | --------: | --------: | -----: | ----: | -------: |
| all       |    950 |      2556 |     0.774 |  0.688 | 0.719 |    0.453 |
| bird_drop |      3 |        30 |     0.697 |  0.667 | 0.684 |    0.335 |
| cracked   |    553 |      1457 |     0.709 |  0.706 | 0.719 |    0.345 |
| dusty     |     49 |       177 |     0.807 |  0.475 | 0.531 |    0.368 |
| panel     |    783 |       892 |     0.881 |  0.906 | 0.940 |    0.764 |

### Held-out test evaluation

* Test split: `test` (921 images)
* Command: `yolo detect val` with `split=test`, `imgsz=640`, `batch=8`, `device=0`, `workers=2`, `plots=True`
* Results directory: `runs/detect/runs/yolov8s_exp5_local_crop_test`

| Class     | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
| --------- | -----: | --------: | --------: | -----: | ----: | -------: |
| all       |    921 |      2528 |     0.651 |  0.604 | 0.625 |    0.394 |
| bird_drop |      3 |        30 |     0.665 |  0.595 | 0.656 |    0.331 |
| cracked   |    596 |      1370 |     0.599 |  0.613 | 0.538 |    0.271 |
| dusty     |     45 |       178 |     0.445 |  0.337 | 0.394 |    0.277 |
| panel     |    690 |       950 |     0.896 |  0.873 | 0.913 |    0.696 |

### Comparison with Experiment 3 YOLOv8s@640

| Metric           | Experiment 3 | Experiment 5 |  Delta |
| ---------------- | -----------: | -----------: | -----: |
| Precision        |        0.737 |        0.651 | -0.086 |
| Recall           |        0.576 |        0.604 | +0.028 |
| mAP50            |        0.626 |        0.625 | -0.001 |
| mAP50-95         |        0.401 |        0.394 | -0.007 |
| cracked mAP50    |        0.543 |        0.538 | -0.005 |
| cracked mAP50-95 |        0.280 |        0.271 | -0.009 |
| dusty mAP50      |        0.452 |        0.394 | -0.058 |
| panel mAP50      |        0.914 |        0.913 | -0.001 |

### Experiment 5 observations

* Local-crop augmentation did not improve the overall held-out test mAP50 or mAP50-95.
* Overall recall increased from 0.576 to 0.604, but precision decreased substantially from 0.737 to 0.651.
* `cracked` recall increased from 0.552 to 0.613, but `cracked` mAP50 slightly decreased from 0.543 to 0.538 and mAP50-95 decreased from 0.280 to 0.271.
* `dusty` degraded notably, with test mAP50 decreasing from 0.452 to 0.394.
* `panel` remained essentially unchanged, with mAP50 changing from 0.914 to 0.913.
* The earlier tiled diagnostic remained useful evidence that local target scale affects detection difficulty, but generic local-crop augmentation was insufficient as an end-to-end solution.
* Conclusion: this specific local-crop augmentation is not retained as an overall improvement strategy.

### Next step

Keep YOLOv8s@640 on `v1_clean` as the main reference. Do not stack another augmentation onto Experiment 5. The next experiment should isolate a different mechanism tied to the remaining `cracked` and `dusty` error analysis.
