# Project Progress

## Current Milestone

**YOLOv8n baseline and Experiment 2 completed — Gaussian blur showed limited benefit; ready for targeted next experiment.**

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

### Current conclusion
Gaussian blur is not a broad improvement strategy for this dataset. It produced a very small overall mAP50 gain and a modest mAP50-95 gain, improved `cracked` somewhat, but degraded `dusty` and reduced overall precision. `bird_drop` results remain unstable because the test set contains only 3 images.

### Next step
Design a new single-factor experiment based on the observed class-wise failure modes. Prioritize the weak `dusty` class and avoid stacking multiple changes into one experiment.
