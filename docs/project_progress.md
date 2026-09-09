# Project Progress

## Current Milestone

**YOLOv8n baseline + Gaussian blur Experiment 2 + YOLOv8s capacity Experiment 3 completed — YOLOv8s is the stronger baseline; next step is targeted single-factor improvement.**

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

### Current conclusion
Across the first three experiments, YOLOv8s is the strongest baseline on the held-out test set. It improves recall and overall mAP compared with YOLOv8n without a meaningful precision penalty, and it improves the test mAP50 of both `cracked` and `dusty`. Gaussian blur is not retained as a broad improvement strategy because its overall gain was small and it degraded `dusty` and precision.

### Next step
Use YOLOv8s as the starting point for the next single-factor experiment. Prioritize targeted improvement of `dusty` and `cracked`, while keeping the model and other training settings fixed so the effect of the next change can be attributed clearly.
