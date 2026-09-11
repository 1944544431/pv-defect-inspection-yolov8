# Experiment 5 — Local Crop Augmentation

## Objective
Test whether adding local-crop training samples for small `cracked` targets improves the YOLOv8s@640 reference configuration.

## Dataset
- Base dataset: `dataset/processed/v1_clean`
- Experiment dataset: `dataset/processed/v2_local_crop_aug`
- Original train images: 4500
- Added local-crop train images: 338
- Final train images: 4838
- Valid images: 950
- Test images: 921
- Candidate images containing small `cracked` targets (`area < 0.01`): 1125
- Selected candidates: 338 (30%, seed 42)
- Generated crops: 338; skipped: 0
- Validation/test splits were unchanged copies of `v1_clean`.
- Strict annotation audit: 0 invalid annotations.
- Hash audit: 0 duplicate image pairs in the generated v2 dataset.

## Training configuration
- Model: `yolov8s.pt`
- Image size: 640
- Epochs: 100
- Batch size: 8
- Device: CUDA:0, NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB)
- Workers: 2
- Cache: disabled (`cache=False`)
- Optimizer: AdamW selected automatically by `optimizer=auto`
- Initial learning rate: 0.00125
- AMP: enabled
- Seed: 0
- Ultralytics: 8.4.131
- PyTorch: 2.5.1+cu121
- Run directory: `runs/detect/runs/yolov8s_exp5_local_crop-2`

## Training interruption and recovery
The first training attempt reached epoch 90 before a Windows DataLoader worker failed with `ModuleNotFoundError: No module named 'ultralytics'` during the mosaic-closing stage. The environment was subsequently repaired and the run was resumed from `weights/last.pt`. The resumed run completed epochs 91–100 and produced the final `best.pt` checkpoint. Because the run was resumed after an environment-level interruption, this recovery event is recorded explicitly rather than treated as a perfectly uninterrupted run.

## Validation result
Best-checkpoint validation metrics:

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| all | 0.774 | 0.688 | 0.719 | 0.453 |
| bird_drop | 0.697 | 0.667 | 0.684 | 0.335 |
| cracked | 0.709 | 0.706 | 0.719 | 0.345 |
| dusty | 0.807 | 0.475 | 0.531 | 0.368 |
| panel | 0.881 | 0.906 | 0.940 | 0.764 |

## Held-out test result
Command used `split=test`, `imgsz=640`, `batch=8`, `device=0`, `workers=2`, `plots=True`.

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| all | 921 | 2528 | 0.651 | 0.604 | 0.625 | 0.394 |
| bird_drop | 3 | 30 | 0.665 | 0.595 | 0.656 | 0.331 |
| cracked | 596 | 1370 | 0.599 | 0.613 | 0.538 | 0.271 |
| dusty | 45 | 178 | 0.445 | 0.337 | 0.394 | 0.277 |
| panel | 690 | 950 | 0.896 | 0.873 | 0.913 | 0.696 |

## Comparison with Experiment 3
Reference: YOLOv8s@640 trained on unchanged `v1_clean`.

| Metric | Experiment 3 | Experiment 5 | Delta |
|---|---:|---:|---:|
| Precision | 0.737 | 0.651 | -0.086 |
| Recall | 0.576 | 0.604 | +0.028 |
| mAP50 | 0.626 | 0.625 | -0.001 |
| mAP50-95 | 0.401 | 0.394 | -0.007 |
| cracked mAP50 | 0.543 | 0.538 | -0.005 |
| cracked mAP50-95 | 0.280 | 0.271 | -0.009 |
| dusty mAP50 | 0.452 | 0.394 | -0.058 |
| panel mAP50 | 0.914 | 0.913 | -0.001 |

## Interpretation
- Local-crop augmentation did **not** improve the overall held-out test mAP50 or mAP50-95.
- `cracked` recall increased from 0.552 to 0.613, but `cracked` mAP50 slightly decreased from 0.543 to 0.538 and mAP50-95 decreased from 0.280 to 0.271.
- The overall recall increase (+0.028) came with a substantial precision decrease (-0.086).
- `dusty` degraded notably, with test mAP50 falling from 0.452 to 0.394.
- `panel` remained essentially unchanged (0.914 -> 0.913 mAP50).
- Therefore, this specific local-crop intervention is **not retained as an overall improvement strategy**.
- The result does not invalidate the earlier tiled diagnostic: local enlargement helped recover predictions on 27/36 complete zero-prediction images, but that diagnostic was image-level and did not measure full detection quality after training.
- The gap between the positive diagnostic and the flat/negative end-to-end result suggests that simply adding generic local crops was insufficient and may have shifted the precision/recall balance or the training distribution.

## Next direction
Keep YOLOv8s@640 on `v1_clean` as the main reference. Do not stack another augmentation onto Experiment 5. The next experiment should isolate a different mechanism, preferably one tied to the remaining error analysis rather than adding more generic local crops.