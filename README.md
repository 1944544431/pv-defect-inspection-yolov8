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

项目已完成 YOLOv8 baseline、输入分辨率实验、局部切片实验、Full + Tile 混合推理实验，并完成独立 Test 集最终验证。

### Validation set: Exp3–Exp8

- Exp3: YOLOv8s full-image 640×640，cracked GT-level Recall = 86.48%
- Exp6: YOLOv8s full-image 1280×1280，= 89.22%
- Exp7: 320×320 tiled inference → 640×640，= 65.82%；对极小目标有帮助，但大目标定位明显退化
- Exp8: full-image 640×640 + 320×320 tiled inference，= **90.25%**，验证集最高数值

Exp8 相比 Exp3 提升 3.77 percentage points，exact McNemar p = 4.69e-7；相比 Exp6 提升 1.03 percentage points，但差异未达到统计显著性（p = 0.293）。

### Independent Test set: final comparison

测试集共 921 张图片，其中 596 张包含 cracked，共 1,370 个 cracked ground truths。

| Method | Cracked GT Recall |
|---|---:|
| Exp3 — 640 full image | 74.01% |
| Exp6 — 1280 full image | 77.37% |
| **Exp8 — full + tiled hybrid** | **78.83%** |

Exp8 相比 Exp3 提升 **4.82 percentage points**，Exp3 vs Exp8 的 exact two-sided McNemar test 为 **p = 4.45e-08**。因此，在独立 Test 集上，Exp8 相对于 Exp3 的配对命中差异具有统计显著性。

Exp8 相比 Exp6 提升 **1.46 percentage points**，但 exact McNemar test 为 **p = 0.248**，差异未达到统计显著性。

Test 集按裂纹尺寸分层后，Exp8 相比 Exp3 的主要收益出现在：

- `<0.1%`: 42.78% → 61.11%（+18.33 pp, p = 3.61e-08）
- `2%-5%`: 63.83% → 75.53%（+11.70 pp, p = 0.00342）

其他尺寸组的 Exp3 vs Exp8 配对差异未达到统计显著性。

Test 集最终分析文件与方法说明见：

- `analysis/final_test_results.md`
- `evaluate_final_test.py`
- `final_test_significance.py`

详细 Exp3–Exp8 验证集实验见：

- `analysis/exp3_exp6_exp7_exp8_results.md`

## Key Analysis Scripts

- `scripts/exp7_tiled_predict.py`
- `scripts/exp8_hybrid_predict.py`
- `scripts/mcnemar_exp8.py`
- `scripts/analyze_exp8_mechanism.py`
- `evaluate_final_test.py`
- `final_test_significance.py`

## Environment

- Python 3.11
- PyTorch 2.5.1+cu121
- CUDA 12.1
- Ultralytics 8.4.131
- NVIDIA GeForce RTX 3060 Laptop GPU
