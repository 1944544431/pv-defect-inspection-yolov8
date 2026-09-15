# PV Defect Inspection with YOLOv8

基于 YOLOv8 的光伏组件缺陷智能巡检项目。

## Project Goal

面向新能源电力场景，实现光伏组件缺陷的自动检测与定位，为智能巡检提供视觉基础。

## Planned Defect Classes

- panel
- bird_drop
- cracked
- dusty

## Current Experiment Status

项目已完成 YOLOv8 baseline、输入分辨率实验、局部切片实验以及 Full + Tile 混合推理实验。

当前重点结论：

- Exp3: YOLOv8s full-image 640×640，cracked GT-level Recall = 86.48%
- Exp6: YOLOv8s full-image 1280×1280，= 89.22%
- Exp7: 320×320 tiled inference → 640×640，= 65.82%；对极小目标有明显帮助，但大目标定位明显退化
- Exp8: full-image 640×640 + 320×320 tiled inference，= **90.25%**，为当前最高数值

Exp8 相比 Exp3 提升 3.77 percentage points，exact McNemar p = 4.69e-7；相比 Exp6 提升 1.03 percentage points，但差异未达到统计显著性（p = 0.293）。

详细结果与方法说明见：

- `analysis/exp3_exp6_exp7_exp8_results.md`

## Key Analysis Scripts

- `scripts/exp7_tiled_predict.py`
- `scripts/exp8_hybrid_predict.py`
- `scripts/mcnemar_exp8.py`
- `scripts/analyze_exp8_mechanism.py`

## Environment

- Python 3.11
- PyTorch 2.5.1+cu121
- CUDA 12.1
- Ultralytics 8.4.131
- NVIDIA GeForce RTX 3060 Laptop GPU
