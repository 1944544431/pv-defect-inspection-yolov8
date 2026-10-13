
# -*- coding: utf-8 -*-

"""
Exp8 Hybrid Test - Precision Recall Curve Analysis

功能：
1. 直接读取已有 predictions.json
2. 不重新推理
3. 对多个 CONF 阈值重新进行 GT matching
4. 计算 Precision / Recall / F1 / TP / FP / FN
5. 绘制 Cracked P-R 曲线
6. 保存 Cracked P-R CSV
7. 保存所有类别 Recall/Precision CSV
8. 自动寻找几个具有代表性的工作点

输入：
    <project_root>\
    runs\detect\runs\final_standard_metrics\
    exp8_test\predictions.json

输出：
    同目录下：
    pr_curve_cracked.csv
    pr_curve_cracked.png
    pr_curve_all_classes.csv
    representative_points_cracked.csv
"""

from pathlib import Path
import os
import csv
import json
import math

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. 路径
# ============================================================

PRED_JSON = (
    str(Path(__file__).resolve().parent.parent) +
    r"\runs\detect\runs\final_standard_metrics"
    r"\exp8_test\predictions.json"
)

OUTPUT_DIR = os.path.dirname(PRED_JSON)

CRACKED_CSV = os.path.join(
    OUTPUT_DIR,
    "pr_curve_cracked.csv"
)

CRACKED_PNG = os.path.join(
    OUTPUT_DIR,
    "pr_curve_cracked.png"
)

ALL_CLASSES_CSV = os.path.join(
    OUTPUT_DIR,
    "pr_curve_all_classes.csv"
)

REPRESENTATIVE_CSV = os.path.join(
    OUTPUT_DIR,
    "representative_points_cracked.csv"
)


# ============================================================
# 2. 类别
# ============================================================

CLASS_NAMES = {
    0: "bird_drop",
    1: "cracked",
    2: "dusty",
    3: "panel",
}


# ============================================================
# 3. Confidence 扫描范围
# ============================================================

# 针对当前 Exp8 的 confidence 分布，
# 在低 CONF 区间加密采样。
CONF_THRESHOLDS = np.array(
    [
        0.0010,
        0.0015,
        0.0020,
        0.0025,
        0.0030,
        0.0035,
        0.0040,
        0.0050,
        0.0060,
        0.0075,
        0.0100,
        0.0125,
        0.0150,
        0.0200,
        0.0250,
        0.0300,
        0.0400,
        0.0500,
        0.0750,
        0.1000,
        0.1500,
        0.2000,
        0.2500,
        0.3000,
        0.4000,
        0.5000,
        0.6000,
        0.7000,
        0.8000,
        0.9000,
    ],
    dtype=np.float64
)


# ============================================================
# 4. 最终匹配 IoU
# ============================================================

IOU_THRESHOLD = 0.50


# ============================================================
# 5. Box IoU
# ============================================================

def box_iou(box1, box2):
    """
    box:
        [x1, y1, x2, y2]
    """

    x1 = max(
        float(box1[0]),
        float(box2[0])
    )

    y1 = max(
        float(box1[1]),
        float(box2[1])
    )

    x2 = min(
        float(box1[2]),
        float(box2[2])
    )

    y2 = min(
        float(box1[3]),
        float(box2[3])
    )

    inter_w = max(
        0.0,
        x2 - x1
    )

    inter_h = max(
        0.0,
        y2 - y1
    )

    inter_area = inter_w * inter_h

    area1 = max(
        0.0,
        float(box1[2]) - float(box1[0])
    ) * max(
        0.0,
        float(box1[3]) - float(box1[1])
    )

    area2 = max(
        0.0,
        float(box2[2]) - float(box2[0])
    ) * max(
        0.0,
        float(box2[3]) - float(box2[1])
    )

    union = area1 + area2 - inter_area

    if union <= 0:
        return 0.0

    return inter_area / union


# ============================================================
# 6. 计算 F1
# ============================================================

def calculate_f1(
    precision,
    recall
):
    if (
        precision <= 0
        and recall <= 0
    ):
        return 0.0

    denominator = precision + recall

    if denominator <= 0:
        return 0.0

    return (
        2.0
        * precision
        * recall
        / denominator
    )


# ============================================================
# 7. 单类别评估
# ============================================================

def evaluate_class(
    all_predictions,
    class_id,
    conf_threshold,
    iou_threshold=0.50
):
    """
    对整个 Test 数据集、指定类别进行：
        TP / FP / FN
        Precision / Recall / F1

    注意：
    这里使用 predictions.json 中已经经过
    Full + Tile + Global NMS 的最终预测框。

    不进行重新推理。
    """

    total_gt = 0
    total_tp = 0
    total_fp = 0

    for item in all_predictions:

        # ----------------------------------------------------
        # 当前图片的预测
        # ----------------------------------------------------

        preds = []

        for p in item["predictions"]:

            if int(p["class_id"]) != class_id:
                continue

            confidence = float(
                p["confidence"]
            )

            if confidence < conf_threshold:
                continue

            preds.append(p)

        # 高置信度优先
        preds.sort(
            key=lambda x: float(
                x["confidence"]
            ),
            reverse=True
        )

        # ----------------------------------------------------
        # 当前图片 GT
        # ----------------------------------------------------

        gts = []

        for g in item["ground_truths"]:

            if int(g["class_id"]) != class_id:
                continue

            gts.append(g)

        total_gt += len(gts)

        # ----------------------------------------------------
        # GT 匹配
        # ----------------------------------------------------

        matched_gt = set()

        for pred in preds:

            pred_box = pred["bbox"]

            best_iou = 0.0
            best_gt_idx = -1

            for gt_idx, gt in enumerate(gts):

                if gt_idx in matched_gt:
                    continue

                gt_box = gt["bbox"]

                current_iou = box_iou(
                    pred_box,
                    gt_box
                )

                if current_iou > best_iou:

                    best_iou = current_iou
                    best_gt_idx = gt_idx

            # ------------------------------------------------
            # TP
            # ------------------------------------------------

            if (
                best_gt_idx >= 0
                and best_iou >= iou_threshold
            ):

                matched_gt.add(
                    best_gt_idx
                )

                total_tp += 1

            # ------------------------------------------------
            # FP
            # ------------------------------------------------

            else:

                total_fp += 1

    total_fn = (
        total_gt - total_tp
    )

    # --------------------------------------------------------
    # Precision
    # --------------------------------------------------------

    if total_tp + total_fp > 0:

        precision = (
            total_tp
            /
            (total_tp + total_fp)
        )

    else:

        precision = 0.0

    # --------------------------------------------------------
    # Recall
    # --------------------------------------------------------

    if total_gt > 0:

        recall = (
            total_tp
            /
            total_gt
        )

    else:

        recall = 0.0

    # --------------------------------------------------------
    # F1
    # --------------------------------------------------------

    f1 = calculate_f1(
        precision,
        recall
    )

    return {
        "conf": float(conf_threshold),
        "tp": int(total_tp),
        "fp": int(total_fp),
        "fn": int(total_fn),
        "gt": int(total_gt),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


# ============================================================
# 8. 读取 predictions.json
# ============================================================

def load_predictions():

    if not os.path.exists(
        PRED_JSON
    ):

        raise FileNotFoundError(
            "\n找不到 predictions.json：\n"
            f"{PRED_JSON}\n"
        )

    with open(
        PRED_JSON,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    if not isinstance(
        data,
        list
    ):

        raise ValueError(
            "predictions.json 顶层不是 list。"
        )

    return data


# ============================================================
# 9. 写 CSV
# ============================================================

def save_cracked_csv(
    results
):

    with open(
        CRACKED_CSV,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            [
                "conf",
                "tp",
                "fp",
                "fn",
                "gt",
                "precision",
                "recall",
                "f1"
            ]
        )

        for r in results:

            writer.writerow(
                [
                    r["conf"],
                    r["tp"],
                    r["fp"],
                    r["fn"],
                    r["gt"],
                    r["precision"],
                    r["recall"],
                    r["f1"]
                ]
            )


# ============================================================
# 10. 保存所有类别 CSV
# ============================================================

def save_all_classes_csv(
    all_class_results
):

    with open(
        ALL_CLASSES_CSV,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            [
                "class_id",
                "class_name",
                "conf",
                "tp",
                "fp",
                "fn",
                "gt",
                "precision",
                "recall",
                "f1"
            ]
        )

        for class_id in range(4):

            class_name = CLASS_NAMES[
                class_id
            ]

            for r in all_class_results[
                class_id
            ]:

                writer.writerow(
                    [
                        class_id,
                        class_name,
                        r["conf"],
                        r["tp"],
                        r["fp"],
                        r["fn"],
                        r["gt"],
                        r["precision"],
                        r["recall"],
                        r["f1"]
                    ]
                )


# ============================================================
# 11. 找“最近的工作点”
# ============================================================

def nearest_result(
    results,
    target_recall
):
    """
    找 Recall 最接近 target_recall 的点。
    """

    if len(results) == 0:
        return None

    return min(
        results,
        key=lambda r: abs(
            r["recall"] - target_recall
        )
    )


# ============================================================
# 12. 找代表性工作点
# ============================================================

def find_representative_points(
    results
):

    points = []

    if len(results) == 0:
        return points

    # --------------------------------------------------------
    # A. 当前最低 CONF
    # --------------------------------------------------------

    lowest_conf = min(
        results,
        key=lambda r: r["conf"]
    )

    points.append(
        {
            "type": "lowest_conf_available",
            "description": (
                "当前 predictions.json 中最低扫描 CONF"
            ),
            **lowest_conf
        }
    )

    # --------------------------------------------------------
    # B. F1 最大
    # --------------------------------------------------------

    max_f1 = max(
        results,
        key=lambda r: r["f1"]
    )

    points.append(
        {
            "type": "max_f1",
            "description": (
                "F1 最大工作点"
            ),
            **max_f1
        }
    )

    # --------------------------------------------------------
    # C. Precision >= 5%
    #     在满足条件的点里，让 Recall 最大
    # --------------------------------------------------------

    for target_precision in [
        0.05,
        0.08,
        0.10,
    ]:

        candidates = [
            r
            for r in results
            if r["precision"]
            >= target_precision
        ]

        if len(candidates) > 0:

            best = max(
                candidates,
                key=lambda r: (
                    r["recall"],
                    r["precision"]
                )
            )

            points.append(
                {
                    "type": (
                        f"max_recall_at_precision_"
                        f"{int(target_precision * 100)}pct"
                    ),
                    "description": (
                        "在 Precision >= "
                        f"{target_precision * 100:.0f}% "
                        "的条件下 Recall 最大"
                    ),
                    **best
                }
            )

        else:

            points.append(
                {
                    "type": (
                        f"max_recall_at_precision_"
                        f"{int(target_precision * 100)}pct"
                    ),
                    "description": (
                        "不存在满足该 Precision "
                        "约束的扫描点"
                    ),
                    "conf": math.nan,
                    "tp": 0,
                    "fp": 0,
                    "fn": 0,
                    "gt": 0,
                    "precision": math.nan,
                    "recall": math.nan,
                    "f1": math.nan,
                }
            )

    # --------------------------------------------------------
    # D. Recall >= 70%
    #     在满足条件的点里 Precision 最大
    # --------------------------------------------------------

    for target_recall in [
        0.70,
        0.60,
        0.50,
    ]:

        candidates = [
            r
            for r in results
            if r["recall"]
            >= target_recall
        ]

        if len(candidates) > 0:

            best = max(
                candidates,
                key=lambda r: (
                    r["precision"],
                    r["recall"]
                )
            )

            points.append(
                {
                    "type": (
                        f"max_precision_at_recall_"
                        f"{int(target_recall * 100)}pct"
                    ),
                    "description": (
                        "在 Recall >= "
                        f"{target_recall * 100:.0f}% "
                        "的条件下 Precision 最大"
                    ),
                    **best
                }
            )

        else:

            points.append(
                {
                    "type": (
                        f"max_precision_at_recall_"
                        f"{int(target_recall * 100)}pct"
                    ),
                    "description": (
                        "不存在满足该 Recall "
                        "约束的扫描点"
                    ),
                    "conf": math.nan,
                    "tp": 0,
                    "fp": 0,
                    "fn": 0,
                    "gt": 0,
                    "precision": math.nan,
                    "recall": math.nan,
                    "f1": math.nan,
                }
            )

    # --------------------------------------------------------
    # E. Recall 接近 50%
    # --------------------------------------------------------

    for target_recall in [
        0.80,
        0.70,
        0.60,
        0.50,
    ]:

        nearest = nearest_result(
            results,
            target_recall
        )

        if nearest is not None:

            points.append(
                {
                    "type": (
                        f"nearest_recall_"
                        f"{int(target_recall * 100)}pct"
                    ),
                    "description": (
                        "Recall 最接近 "
                        f"{target_recall * 100:.0f}%"
                    ),
                    **nearest
                }
            )

    return points


# ============================================================
# 13. 保存代表性工作点
# ============================================================

def save_representative_points(
    points
):

    with open(
        REPRESENTATIVE_CSV,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            [
                "type",
                "description",
                "conf",
                "tp",
                "fp",
                "fn",
                "gt",
                "precision",
                "recall",
                "f1"
            ]
        )

        for p in points:

            writer.writerow(
                [
                    p["type"],
                    p["description"],
                    p["conf"],
                    p["tp"],
                    p["fp"],
                    p["fn"],
                    p["gt"],
                    p["precision"],
                    p["recall"],
                    p["f1"]
                ]
            )


# ============================================================
# 14. 绘制 P-R 曲线
# ============================================================

def plot_cracked_pr(
    results,
    representative_points
):

    recall = np.array(
        [
            r["recall"]
            for r in results
        ],
        dtype=np.float64
    )

    precision = np.array(
        [
            r["precision"]
            for r in results
        ],
        dtype=np.float64
    )

    conf = np.array(
        [
            r["conf"]
            for r in results
        ],
        dtype=np.float64
    )

    plt.figure(
        figsize=(10, 7)
    )

    plt.plot(
        recall,
        precision,
        marker="o",
        markersize=4,
        linewidth=1.5,
        label="Exp8 Cracked"
    )

    # --------------------------------------------------------
    # 标记最大 F1 点
    # --------------------------------------------------------

    max_f1_point = max(
        results,
        key=lambda r: r["f1"]
    )

    plt.scatter(
        max_f1_point["recall"],
        max_f1_point["precision"],
        s=80,
        marker="*",
        label=(
            "Max F1 "
            f"(CONF={max_f1_point['conf']:.4f})"
        )
    )

    # --------------------------------------------------------
    # 在主要 CONF 点上标注
    # --------------------------------------------------------

    label_confs = {
        0.001,
        0.003,
        0.005,
        0.010,
        0.020,
        0.050,
        0.100,
        0.250,
        0.500,
    }

    for r in results:

        if any(
            abs(
                r["conf"] - c
            ) < 1e-8
            for c in label_confs
        ):

            plt.annotate(
                f"{r['conf']:.3f}",
                (
                    r["recall"],
                    r["precision"]
                ),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8
            )

    plt.xlabel(
        "Recall"
    )

    plt.ylabel(
        "Precision"
    )

    plt.title(
        "Exp8 Hybrid Test - Cracked Precision-Recall Curve"
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.xlim(
        0,
        max(
            1.0,
            float(np.max(recall)) + 0.05
        )
    )

    plt.ylim(
        0,
        min(
            1.0,
            max(
                0.10,
                float(np.max(precision)) + 0.05
            )
        )
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        CRACKED_PNG,
        dpi=200
    )

    plt.close()


# ============================================================
# 15. 打印代表性工作点
# ============================================================

def print_representative_points(
    points
):

    print()
    print("=" * 120)
    print("Cracked 代表性工作点")
    print("=" * 120)

    print()

    for p in points:

        if not math.isfinite(
            float(p["conf"])
        ):

            print(
                f"[{p['type']}]"
            )

            print(
                f"  {p['description']}"
            )

            print(
                "  无满足条件的扫描点"
            )

            print()

            continue

        print(
            f"[{p['type']}]"
        )

        print(
            f"  {p['description']}"
        )

        print(
            f"  CONF      = {p['conf']:.6f}"
        )

        print(
            f"  TP        = {p['tp']}"
        )

        print(
            f"  FP        = {p['fp']}"
        )

        print(
            f"  FN        = {p['fn']}"
        )

        print(
            f"  GT        = {p['gt']}"
        )

        print(
            f"  Precision = {p['precision']:.6f}"
            f"  ({p['precision'] * 100:.2f}%)"
        )

        print(
            f"  Recall    = {p['recall']:.6f}"
            f"  ({p['recall'] * 100:.2f}%)"
        )

        print(
            f"  F1        = {p['f1']:.6f}"
        )

        print()


# ============================================================
# 16. 打印完整扫描表
# ============================================================

def print_results_table(
    results
):

    print()
    print("=" * 120)
    print("Cracked CONF 扫描结果")
    print("=" * 120)

    print()

    print(
        f"{'CONF':>10}"
        f"{'TP':>10}"
        f"{'FP':>12}"
        f"{'FN':>10}"
        f"{'Precision':>14}"
        f"{'Recall':>12}"
        f"{'F1':>12}"
    )

    print(
        "-" * 90
    )

    for r in results:

        print(
            f"{r['conf']:>10.4f}"
            f"{r['tp']:>10}"
            f"{r['fp']:>12}"
            f"{r['fn']:>10}"
            f"{r['precision']:>14.6f}"
            f"{r['recall']:>12.6f}"
            f"{r['f1']:>12.6f}"
        )


# ============================================================
# 17. 主程序
# ============================================================

def main():

    print()
    print("=" * 100)
    print("plot_exp8_pr_curve.py")
    print("=" * 100)

    print()
    print("读取 predictions.json：")
    print(PRED_JSON)

    # --------------------------------------------------------
    # 读取
    # --------------------------------------------------------

    all_predictions = load_predictions()

    print()
    print(
        f"Test 图片数量 = "
        f"{len(all_predictions)}"
    )

    # --------------------------------------------------------
    # 统计 cracked GT
    # --------------------------------------------------------

    cracked_gt = sum(
        1
        for item in all_predictions
        for gt in item["ground_truths"]
        if int(gt["class_id"]) == 1
    )

    print(
        f"Cracked GT = "
        f"{cracked_gt}"
    )

    # --------------------------------------------------------
    # Cracked
    # --------------------------------------------------------

    print()
    print(
        "开始扫描 Cracked CONF..."
    )

    cracked_results = []

    for conf in CONF_THRESHOLDS:

        result = evaluate_class(
            all_predictions,
            class_id=1,
            conf_threshold=float(conf),
            iou_threshold=IOU_THRESHOLD
        )

        cracked_results.append(
            result
        )

    # --------------------------------------------------------
    # 所有类别
    # --------------------------------------------------------

    print(
        "开始扫描所有类别..."
    )

    all_class_results = {}

    for class_id in range(4):

        class_results = []

        for conf in CONF_THRESHOLDS:

            result = evaluate_class(
                all_predictions,
                class_id=class_id,
                conf_threshold=float(conf),
                iou_threshold=IOU_THRESHOLD
            )

            class_results.append(
                result
            )

        all_class_results[
            class_id
        ] = class_results

    # --------------------------------------------------------
    # 保存 CSV
    # --------------------------------------------------------

    save_cracked_csv(
        cracked_results
    )

    save_all_classes_csv(
        all_class_results
    )

    # --------------------------------------------------------
    # 代表性工作点
    # --------------------------------------------------------

    representative_points = (
        find_representative_points(
            cracked_results
        )
    )

    save_representative_points(
        representative_points
    )

    # --------------------------------------------------------
    # 绘图
    # --------------------------------------------------------

    plot_cracked_pr(
        cracked_results,
        representative_points
    )

    # --------------------------------------------------------
    # 打印
    # --------------------------------------------------------

    print_results_table(
        cracked_results
    )

    print_representative_points(
        representative_points
    )

    # --------------------------------------------------------
    # 输出文件
    # --------------------------------------------------------

    print()
    print("=" * 100)
    print("输出文件")
    print("=" * 100)

    print()
    print(
        "Cracked CSV:"
    )

    print(
        CRACKED_CSV
    )

    print()
    print(
        "Cracked P-R 曲线:"
    )

    print(
        CRACKED_PNG
    )

    print()
    print(
        "所有类别 CSV:"
    )

    print(
        ALL_CLASSES_CSV
    )

    print()
    print(
        "代表性工作点 CSV:"
    )

    print(
        REPRESENTATIVE_CSV
    )

    print()
    print("=" * 100)
    print("分析完成")
    print("=" * 100)


if __name__ == "__main__":
    main()
