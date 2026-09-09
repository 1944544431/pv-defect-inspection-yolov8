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

### Next step
Perform class-wise error analysis using the baseline predictions and saved plots, with particular attention to `cracked`, `dusty`, and the low-recall `bird_drop` class. Do not modify the dataset or training configuration until the main failure patterns are documented.
