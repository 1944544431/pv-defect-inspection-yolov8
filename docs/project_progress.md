# Project Progress

## Current Milestone

**YOLOv8n baseline completed — ready for held-out test evaluation and error analysis.**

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
- Best checkpoint: `runs/detect/runs/baseline_yolov8n_v1-2/weights/best.pt`
- Validation Precision: 0.773
- Validation Recall: 0.582
- Validation mAP50: 0.692
- Validation mAP50-95: 0.448
- Strongest class: `panel` (mAP50 0.931)
- Main weakness: `bird_drop` recall 0.155; `dusty` mAP50 0.511

### Next step
Evaluate `best.pt` on the held-out `test` split and perform class-wise error analysis. Do not change the dataset, augmentation strategy, model size, or hyperparameters until the baseline test result and failure cases are documented.
