# Final Model: Reproducible Inference Guide — 2026-09-17

## 1. Final baseline model

Current project baseline:

- Experiment: **Exp3**
- Model: **YOLOv8s**
- Input: **640×640**
- Weights:
  `runs/detect/runs/yolov8s_exp3_capacity-2/weights/best.pt`
- Dataset YAML:
  `dataset/processed/v1_clean/data.yaml`
- Test set: 921 images

Standard Ultralytics Test metrics previously recorded:

| Metric | Exp3 |
|---|---:|
| Precision | 0.737 |
| Recall | 0.576 |
| mAP50 | 0.626 |
| mAP50-95 | 0.401 |
| Cracked Recall | 0.552 |
| Cracked mAP50 | 0.543 |
| Cracked mAP50-95 | 0.280 |

## 2. Standard validation command

```cmd
yolo detect val ^
model="D:\Other\pv-defect-inspection-yolov8\runs\detect\runs\yolov8s_exp3_capacity-2\weights\best.pt" ^
data="D:\Other\pv-defect-inspection-yolov8\dataset\processed\v1_clean\data.yaml" ^
split=test ^
imgsz=640 ^
batch=8 ^
device=0 ^
workers=4 ^
project="runs" ^
name="exp3_test_final_recheck"
```

The standard Test metrics from this command are the project reference metrics. Custom TP/FP/FN scripts used for operating-point studies must not be mixed numerically with the Ultralytics mAP/Precision/Recall reporting.

## 3. Standard inference command

For ordinary single-image or folder inference using the final model:

```cmd
yolo detect predict ^
model="D:\Other\pv-defect-inspection-yolov8\runs\detect\runs\yolov8s_exp3_capacity-2\weights\best.pt" ^
source="PATH_TO_INPUT" ^
imgsz=640 ^
conf=0.25 ^
device=0 ^
save=True ^
project="runs" ^
name="final_inference"
```

`conf=0.25` is the ordinary inference setting documented here for reproducible use. It should not be described as a newly optimized class-specific deployment threshold, because the class-specific threshold sweep was a custom post-processing study.

## 4. Post-processing studies

A direct TP/FP/FN confidence sweep on the Exp3 Test predictions found:

- CONF=0.001: cracked Recall 76.28%, but cracked Precision 4.13% with 24,251 cracked FP.
- CONF=0.20: cracked Precision 58.78%, Recall 61.09%.
- CONF=0.30: cracked Precision 66.00%, Recall 57.81%, F1 0.6163 in the scanned operating points.

Conclusion: confidence threshold changes alone trade Precision against Recall; they do not provide a stable solution for missed cracked targets.

Selective Tile v1 was also tested. It triggered on 359/921 Test images (38.98%), generated 3,231 tiles, and after using the correct Exp3 best.pt produced 0 additional cracked TP while adding 436 cracked FP relative to the Full-only baseline used by that custom evaluator. The route was therefore stopped.

## 5. Reproducibility notes

- Keep the Test set unchanged.
- Keep `v1_clean` unchanged for baseline evaluation.
- Keep Exp3 weights unchanged once final reporting begins.
- Record Ultralytics version and CUDA/PyTorch environment with each final rerun.
- Do not compare custom TP/FP/FN values directly against Ultralytics mAP metrics as if they were the same metric definition.

## 6. Current project decision

The project is in convergence mode. Exp3 YOLOv8s 640 full-image inference is the current reference model. The following routes are retained as research records but are not being expanded: generic local crop training, 1280 training, full-image tiling, Small-Crack-Aware Training, standalone confidence-threshold tuning, and Selective Tile v1.
