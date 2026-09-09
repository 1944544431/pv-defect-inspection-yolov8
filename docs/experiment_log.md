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

### Baseline observations
- The baseline completed without runtime or CUDA errors.
- `panel` is the strongest class on validation, with mAP50 = 0.931 and mAP50-95 = 0.754.
- `bird_drop` has very high precision but low recall (0.155), indicating many missed bird-dropping instances.
- `dusty` is weaker than `panel`, with mAP50 = 0.511.
- Overall validation mAP50 = 0.692 and mAP50-95 = 0.448.

### Next step
Evaluate the best baseline checkpoint on the held-out `test` split, then perform class-wise error analysis before changing the dataset, augmentation strategy, model size, or training hyperparameters.
