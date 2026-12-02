# 基于 YOLOv8 的光伏组件缺陷检测

**语言 / Language：** **中文** | [English](README_EN.md)

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-ee4c2c.svg)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-111F68.svg)](https://github.com/ultralytics/ultralytics)
[![GPU](https://img.shields.io/badge/GPU-RTX%203060%20Laptop-76B900.svg)](https://developer.nvidia.com/cuda-zone)

> 这是一个基于 YOLOv8 的计算机视觉项目，用于自动检测光伏（PV）组件缺陷，重点研究难以检测的裂纹样本以及困难样本挖掘。

## 项目亮点

- **4 类缺陷检测：** `bird_drop`（鸟粪）、`cracked`（裂纹）、`dusty`（积灰）、`panel`（面板异常）
- **独立测试集：** 921 张图片 / 2,528 个真实标注框（GT）/ 1,370 个裂纹实例
- **核心思路：** 通过错误分析识别困难样本，再使用针对性选取的困难样本子集重新训练
- **最终候选模型：** YOLOv8s + 640×640 + 5% 困难样本过采样

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

> 如需使用支持 CUDA 的 PyTorch，请先安装：
> `pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121`

### 2. 获取模型权重

从 [v1.0-exp10 Release](https://github.com/1944544431/pv-defect-inspection-yolov8/releases/tag/v1.0-exp10) 下载 `best.pt`，放在以下路径：

```
runs/detect/runs/yolov8s_exp10_hard5/weights/best.pt
```

### 3. 对演示图片执行推理

```bash
python predict.py --model runs/detect/runs/yolov8s_exp10_hard5/weights/best.pt --source demo_images --output prediction_results --mode full --device 0 --conf 0.25
```

如果没有 NVIDIA GPU，可使用 `--device cpu`。

输出结果：在 `prediction_results/` 目录中生成带有检测标注的图片和 `predictions.csv`。

> **注意：** 快速开始仅用于演示推理。本文报告的测试集指标（mAP、Recall）是通过实验记录中说明的 Ultralytics 验证流程获得的，而不是通过运行 `predict.py` 得到的。

## 可视化结果

以下为 **Exp10（YOLOv8s，640×640，整图模式，conf=0.25）** 对同一批演示图片的推理展示。左侧是输入原图，右侧是模型输出的真实预测框（类别和置信度）。预测图由 `predict.py` 生成，**不是人工标注**，也不代表独立测试集的定量指标。

| 输入原图 | Exp10 检测结果 |
|:---:|:---:|
| <img src="demo_images/demo_01.webp" width="100%" alt="原始图片 1"> | <img src="demo_images/predictions/demo_01.webp" width="100%" alt="Exp10 检测结果 1"> |
| <img src="demo_images/demo_02.webp" width="100%" alt="原始图片 2"> | <img src="demo_images/predictions/demo_02.webp" width="100%" alt="Exp10 检测结果 2"> |
| <img src="demo_images/demo_03.webp" width="100%" alt="原始图片 3"> | <img src="demo_images/predictions/demo_03.webp" width="100%" alt="Exp10 检测结果 3"> |
| <img src="demo_images/demo_04.webp" width="100%" alt="原始图片 4"> | <img src="demo_images/predictions/demo_04.webp" width="100%" alt="Exp10 检测结果 4"> |
| <img src="demo_images/demo_05.webp" width="100%" alt="原始图片 5"> | <img src="demo_images/predictions/demo_05.webp" width="100%" alt="Exp10 检测结果 5"> |
| <img src="demo_images/demo_06.webp" width="100%" alt="原始图片 6"> | <img src="demo_images/predictions/demo_06.webp" width="100%" alt="Exp10 检测结果 6"> |

困难样本可视化：

- [13 个由 Exp10 恢复检出的案例](results/analysis_exp10_final_visualization/recovered_13/)
- [9 个仍然难以检出的案例](results/analysis_exp10_final_visualization/persistent_9/)

这些定性展示图片仅用于错误分析和结果展示，不属于额外的测试集量化指标。

## 独立测试集结果

以下主要指标均是在**未改变的独立测试集划分上计算的 Ultralytics 标准测试指标**。

| 实验 | 核心方案 | 整体 mAP50 | 整体 mAP50-95 | 裂纹 Recall | 裂纹 mAP50 | 裂纹 mAP50-95 |
|---|---|---:|---:|---:|---:|---:|
| **Exp3** | YOLOv8s + 640 基线 | 0.626 | **0.401** | 0.552 | 0.543 | 0.280 |
| Exp9 | 面向小裂纹的针对性训练 | 0.560 | 0.354 | 0.588 | 0.529 | 0.271 |
| **Exp10** | **5% 困难样本过采样** | 0.649 | 0.399 | 0.604 | 0.553 | **0.282** |

> **口径说明：** Exp6（1280 输入）**没有独立测试集上的标准 mAP 记录**。此前本表列出的 0.684 / 0.389 / 0.688 / 0.656 / 0.253 是**验证集**指标，已从本表移出。Exp6 在测试集上只有自定义 GT 级诊断结果（裂纹召回 77.37%，见 `analysis/final_test_results.md`），与上表协议不同，不能并列比较。

### Exp3 → Exp10

| 指标 | Exp3 | Exp10 | 变化 |
|---|---:|---:|---:|
| 整体 Precision（精确率） | 0.737 | 0.686 | -5.1 pp |
| 整体 Recall（召回率） | 0.576 | 0.645 | +6.9 pp |
| 整体 mAP50 | 0.626 | 0.649 | +2.3 pp |
| 整体 mAP50-95 | 0.401 | 0.399 | -0.2 pp |
| 裂纹 Recall | 0.552 | 0.604 | +5.2 pp |
| 裂纹 mAP50 | 0.543 | 0.553 | +1.0 pp |
| 裂纹 mAP50-95 | 0.280 | 0.282 | +0.2 pp |

Exp10 **并不能无条件替代** Exp3。独立测试结果表明，Exp10 提高了裂纹检测能力，但同时在整体四类别检测表现上存在取舍，尤其是 `dusty`（积灰）类别。

### Exp10 各类别测试指标

| 类别 | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| bird_drop（鸟粪） | 0.751 | 0.833 | 0.785 | 0.374 |
| **cracked（裂纹）** | **0.678** | **0.604** | **0.553** | **0.282** |
| dusty（积灰） | 0.399 | 0.303 | 0.362 | 0.257 |
| panel（面板异常） | 0.917 | 0.840 | 0.895 | 0.683 |

## 研究方法

### 1. 建立基线

**Exp3 — YOLOv8s，640×640 整图推理**

在测试不同输入分辨率、数据增强方法和推理策略之前，先建立固定的基线模型。

### 2. 探索通用改进方案

| 改进方向 | 测试内容 | 主要发现 |
|---|---|---|
| 分辨率 | Exp6，1280×1280 | 裂纹召回率更高，但不能直接替代基线模型 |
| 切片推理 | Exp7 / Exp8，320×320 切片 | 可以恢复部分小目标，但带来较大的误检（FP）和定位精度方面的代价 |
| 针对性裁剪 | Exp9，面向小裂纹的训练 | 裂纹 Recall 提高，但测试集 mAP 下降 |

保留这些实验，是为了说明项目为什么从全局性的参数及策略调整，转向针对性的错误分析。

### 3. 挖掘困难样本

对包含 4,500 张训练图片的基线训练集进行分析，识别出：

- **6,486** 个裂纹真实标注（GT）
- **241** 个未检出的裂纹 GT
- **1,094** 个低置信度的裂纹 GT
- **109** 张筛选出的困难样本图片

困难样本构成：

| 样本组别 | 图片数量 | 占比 |
|---|---:|---:|
| 仅包含裂纹 | 11 | 10.1% |
| 裂纹 + 面板异常 | 90 | 82.6% |
| 裂纹 + 积灰 | 8 | 7.3% |

### 4. 针对性重新训练

**Exp10 — YOLOv8s + 640×640 + 5% 困难样本过采样**

- 原始训练集：4,500 张图片
- 额外加入的困难样本副本：225 张
- 最终训练集：4,725 张图片
- 训练轮数（Epochs）：100
- 批次大小（Batch size）：8
- 优化器：Ultralytics `auto` → AdamW
- 随机种子（Seed）：0
- 确定性训练（Deterministic）：True

最佳模型权重：

`runs/detect/runs/yolov8s_exp10_hard5/weights/best.pt`

由于文件体积较大，模型权重被有意排除在 Git 版本管理之外。

## 困难样本分析

针对训练集中筛选出的 109 张困难样本进行比较，结果如下：

| 困难样本组别 | Exp3 Recall | Exp10 Recall | 变化 |
|---|---:|---:|---:|
| 仅包含裂纹 | 18.00% | **48.00%** | +30.00 pp |
| 裂纹 + 面板异常 | 69.98% | **82.32%** | +12.35 pp |
| 裂纹 + 积灰 | 21.25% | **49.17%** | +27.92 pp |

按照严格标准挑选的定性展示案例包括：

- **13 个恢复检出的案例**
- **9 个持续存在的困难案例**

该子集用于诊断模型的失败模式，不能替代独立测试集评估。

### Exp3 与 Exp10 的配对测试分析

使用独立的 GT 级别一对一匹配协议，匹配阈值为 IoU ≥ 0.50：

- 两个模型均检出：**989**
- Exp10 恢复检出：**110**
- Exp10 相比 Exp3 丢失的检出：**56**
- 两个模型均未检出：**215**
- 精确 McNemar 检验的 p 值：**3.36e-05**

配对分析显示，提升主要集中在面积小于**整张图片面积 0.5%** 的裂纹目标上。

详细内容参见[配对分析报告](analysis/exp10_paired_test_analysis_2026-09-20.md)。

## 未取得预期效果的尝试

| 实验 | 策略 | 停止继续尝试的原因 |
|---|---|---|
| Exp5 | 通用的局部裁剪数据增强 | 整体性能没有稳定提升 |
| Exp6 | 1280 分辨率整图训练 | Recall 提高，但逐图分析仍发现取舍 |
| Exp7 / Exp8 | 全局切片推理 | 小目标检测有所受益，但定位误差和误检代价较大 |
| Exp9 | 面向小裂纹的训练 | 裂纹 Recall 提高，但测试集 mAP 降低 |
| 置信度阈值扫描 | 全局或按类别设置阈值 | 存在 Precision–Recall 取舍，未能可靠地恢复漏检裂纹 |
| 选择性切片 v1 | 仅对困难图片进行切片 | 裂纹 TP 增加 0 个，裂纹 FP 增加 436 个 |

保留这些实验是为了展示决策过程，而不是只展示最终结果。

## 评估方法

本项目有意区分两种评估层级。

### Ultralytics 标准指标

用于正式的独立测试集比较：

- Precision（精确率）
- Recall（召回率）
- mAP50
- mAP50-95

### 自定义 GT 级别诊断指标

用于研究失败案例和不同推理工作点：

- IoU ≥ 0.50 的 GT 与预测框一对一匹配
- 单一置信度阈值下的 TP / FP / FN
- 裂纹 GT 级别 Recall
- 逐图配对恢复检出分析
- 精确 McNemar 检验

**自定义诊断指标不用于替代 Ultralytics 标准 mAP。**

## 复现说明

### 运行环境

- Python 3.11
- PyTorch 2.5.1（支持 CUDA 的安装版本）
- Ultralytics 8.4.131
- NVIDIA GeForce RTX 3060 Laptop GPU

安装依赖：

```bash
pip install -r requirements.txt
```

数据集和训练后的权重文件被有意排除在仓库之外。请将处理后的数据集放在本地 `data.yaml` 所引用的路径下。

### 训练 640 基线模型

```bash
yolo detect train model=yolov8s.pt data=dataset/processed/v1_clean/data.yaml imgsz=640 epochs=100 batch=8 device=0 workers=4 project=runs name=exp3_baseline
```

### 在独立测试集上评估

```bash
yolo detect val model=runs/detect/<run_name>/weights/best.pt data=dataset/processed/v1_clean/data.yaml split=test imgsz=640 batch=8 device=0 workers=4 project=runs name=test_results plots=True
```

如需了解 Exp10 的精确训练流程与测试协议，请参阅 [Exp10 训练记录](analysis/exp10_training_result_2026-09-20.md)和 [Exp10 测试记录](analysis/exp10_test_result_2026-09-20.md)。

## 技术文档

- [实验路线图](docs/experiment-map.md)
- [实验收敛总结](analysis/experiment_convergence_2026-09-17.md)
- [Exp10 训练结果](analysis/exp10_training_result_2026-09-20.md)
- [Exp10 独立测试结果](analysis/exp10_test_result_2026-09-20.md)
- [Exp3 与 Exp10 配对分析](analysis/exp10_paired_test_analysis_2026-09-20.md)
- [最终测试集评估协议](analysis/final_test_results.md)
- [最终模型推理指南](analysis/final_model_inference_2026-09-17.md)

## 仓库结构

```text
pv-defect-inspection-yolov8/
├── README.md
├── LICENSE
├── requirements.txt
├── predict.py                 # 主要推理入口
├── evaluate_final_test.py     # 自定义 GT 级别诊断（不是标准 mAP 评估）
├── demo_images/               # 缺陷演示图片
├── docs/                      # 实验路线图和进度记录
├── analysis/                  # 实验日志（Markdown）
├── results/                   # 分析输出（CSV、JSON、可视化图片）
├── scripts/                   # 数据集构建、审核和分析工具
├── experiments/               # 历史一次性实验脚本
└── .gitignore
```

**主要目录说明：**

- `scripts/` — 用于数据集构建、审核和评估的可复用工具。用于早期数据处理流程，运行已训练模型时不需要这些脚本。
- `experiments/` — 一次性实验脚本（Exp5–Exp10、置信度阈值扫描、切片实验、McNemar 检验等）。为支持实验复现及错误分析证据而保留。
- `analysis/` — 记录各项实验设计决策的 Markdown 日志。
- `analysis_*/` — 分析脚本生成的 CSV 和可视化输出。

生成的中间文件、训练输出、数据集和模型权重通过 `.gitignore` 排除。模型权重可以从 [v1.0-exp10 Release](https://github.com/1944544431/pv-defect-inspection-yolov8/releases/tag/v1.0-exp10) 获取。

## 主要结论

1. 对于难以检测的裂纹，**针对性的错误分析**比无止境地进行全局超参数调整更有效。
2. 提高输入分辨率和采用切片推理揭示了有价值的改进机制，但两者均带来部署或定位方面的性能取舍。
3. 困难样本过采样在保持相同 YOLOv8s + 640 整图推理设置的条件下，提高了未改变的独立测试集上的裂纹检测表现。
4. 本项目将**实验设计、失败案例分析和可复现性**视为计算机视觉工作流程中的核心组成部分。

## 项目状态

**实验阶段：已收敛。**

目前重点是可复现的推理、定性结果展示、文档整理和求职作品集准备，而不是在没有新的失败模式假设时继续增加实验。

## 许可证

**源代码：** 采用 [MIT License](LICENSE) 许可。

**数据集、演示图片和样本数据：** 不属于 MIT License 的许可范围，其权利仍归原始数据提供者所有。仓库中的相关内容仅出于学术研究和作品集展示目的进行再分发。如计划重复使用数据集或演示图片，请先核实原始数据来源的许可证。

如果本仓库中的任何内容无意中侵犯了版权，请联系作者移除。