# PV Defect Inspection with YOLOv8

基于 YOLOv8 的光伏组件缺陷智能巡检项目。

## Project Goal

面向新能源电力场景，实现光伏组件缺陷的自动检测与定位，为智能巡检提供视觉基础。

## Defect Classes

- panel
- bird_drop
- cracked
- dusty

## Current Status — 2026-09-17

项目已完成 YOLOv8 基线、输入分辨率、通用局部裁剪、Full + Tile、Small-Crack-Aware Training，以及多种推理后处理实验，并完成独立 Test 集验证。

当前以 **Exp3 — YOLOv8s + 640×640 full-image inference** 作为主基准模型。后续不再继续扩展已经验证无明显收益的训练增强与 Tile 后处理路线。

### Exp3 baseline — independent Test set

Test 集：921 张图片，2,528 个 GT，其中 cracked GT = 1,370。

Ultralytics 标准 Test 指标：

| Metric | Exp3 |
|---|---:|
| Precision | 0.737 |
| Recall | 0.576 |
| mAP50 | 0.626 |
| mAP50-95 | 0.401 |
| Cracked Recall | 0.552 |
| Cracked mAP50 | 0.543 |
| Cracked mAP50-95 | 0.280 |

Exp3 保留为当前主基准，是后续实验比较的统一参考。

## Experiment Convergence

### Exp5 — generic local crop

640×640，训练阶段加入通用 local-crop 增强。Test 上 Recall 有提升，但 Precision 与综合 mAP 没有形成稳定改善，因此停止继续扩展该路线。

### Exp6 — 1280×1280

Test 标准指标：overall P=0.729、R=0.637、mAP50=0.684、mAP50-95=0.389；cracked P=0.649、R=0.688、mAP50=0.656、mAP50-95=0.253。

逐图比较显示 Exp6 虽然恢复了一部分 Exp3 漏检，但同时丢失了不少 Exp3 已检测样本，因此没有替代 Exp3 作为主模型。

### Exp8 — Full + Tile hybrid

Full 640 + 320 Tile 混合推理曾在独立 Test 的 cracked GT-level recall 分析中显示出小目标召回潜力，但原始 Hybrid predictions 产生极大量候选框和误报；后续诊断显示 Tile 占最终预测的大多数，却没有带来与其候选数量相称的 TP。

因此停止全图 Tile 路线，不再继续调 Tile overlap、CONF 或 NMS。

### Exp9 — Small-Crack-Aware Training

训练集保持原始 4,500 张图片，同时加入 1,451 张针对 `<0.5%` cracked GT 的局部 crop，形成 5,951 张训练图片。训练配置为 YOLOv8s、640×640、batch=8、100 epochs；实际训练耗时约 3.11 小时。

Valid 上指标明显提升，但独立 Test 上 overall mAP50 从 Exp3 的 0.626 降至 0.560；cracked Recall 从 0.552 提升至 0.588，但 cracked mAP50 从 0.543 降至 0.529、cracked mAP50-95 从 0.280 降至 0.271。因此暂不继续 Small-Crack-Aware Training 路线。

### Confidence operating-point sweep

基于 Exp3 Test 原始预测框进行实际 TP/FP/FN 重算：

- CONF=0.001：cracked Recall=76.28%，但 FP=24,251，Precision=4.13%。
- CONF=0.20：cracked Precision=58.78%，Recall=61.09%。
- CONF=0.30：cracked Precision=66.00%，Recall=57.81%，cracked F1=0.6163，为扫描范围内最高 F1。

结论：单纯降低 CONF 只能交换 Precision 与 Recall，无法稳定恢复漏检裂纹。

Class-specific CONF sweep 也没有产生额外收益。

### Selective Tile v1

采用 Full 640 首检，仅对无 cracked 预测或最高 cracked confidence < 0.20 的图片触发 320×320 Tile。Test 上触发 359/921 张图片（38.98%），共生成 3,231 个 Tile。

正确使用 Exp3 best.pt 进行 Tile 推理后，结果为：

| Metric | Full only | Selective Tile |
|---|---:|---:|
| Cracked Precision | 0.6637 | 0.4895 |
| Cracked Recall | 0.5934 | 0.5934 |
| Cracked F1 | 0.6266 | 0.5365 |
| Cracked TP | 813 | 813 |
| Cracked FP | 412 | 848 |
| Cracked FN | 557 | 557 |

Selective Tile 新增 **0 个 cracked TP**，却增加 **436 个 cracked FP**，因此停止该路线。

早期一次 Tile 运行误用了原始 `yolov8s.pt`（COCO 80 类）而非 Exp3 `best.pt`；该运行明确标记为无效，不纳入实验结论。

## Final Experimental Decision

当前阶段正式收敛：

**主模型：Exp3 — YOLOv8s + 640×640 full-image inference。**

停止继续扩展：

- generic local crop training
- 1280 full-image training
- full-image global tiling
- Small-Crack-Aware Training
- global/class-specific confidence threshold tuning as a standalone solution
- Selective Tiling v1

这些实验仍保留为研究记录，用于说明不同路线的效果及停止原因，而不是删除实验历史。

## Key Analysis Files

- `analysis/final_test_results.md`
- `analysis/experiment_convergence_2026-09-17.md`
- `analysis/tooling_2026-09-17.md`
- `analysis/exp3_exp6_exp7_exp8_results.md`

## Key Scripts

- `evaluate_final_test.py`
- `final_test_significance.py`
- `scripts/exp7_tiled_predict.py`
- `scripts/exp8_hybrid_predict.py`
- `scripts/mcnemar_exp8.py`
- `scripts/analyze_exp8_mechanism.py`

Additional local convergence-analysis scripts generated during the 2026-09-17 experiments are recorded in `analysis/tooling_2026-09-17.md`.

## Environment

- Python 3.11
- PyTorch 2.5.1+cu121
- CUDA 12.1
- Ultralytics 8.4.131
- NVIDIA GeForce RTX 3060 Laptop GPU
