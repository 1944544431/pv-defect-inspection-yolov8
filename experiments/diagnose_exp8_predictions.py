# -*- coding: utf-8 -*-

from pathlib import Path
import os
import json
import math
from collections import Counter, defaultdict

import numpy as np


# ============================================================
# 路径
# ============================================================

PRED_JSON = (
    str(Path(__file__).resolve().parent.parent) +
    r"\runs\detect\runs\final_standard_metrics"
    r"\exp8_test\predictions.json"
)


# ============================================================
# 类别
# ============================================================

CLASS_NAMES = {
    0: "bird_drop",
    1: "cracked",
    2: "dusty",
    3: "panel",
}


# ============================================================
# 分析阈值
# ============================================================

THRESHOLDS = [
    0.001,
    0.005,
    0.010,
    0.020,
    0.050,
    0.100,
    0.200,
    0.250,
    0.300,
    0.500,
]


IOU_THRESHOLD = 0.50


# ============================================================
# IoU
# ============================================================

def box_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)

    inter = inter_w * inter_h

    area1 = max(0.0, box1[2] - box1[0]) * max(
        0.0, box1[3] - box1[1]
    )

    area2 = max(0.0, box2[2] - box2[0]) * max(
        0.0, box2[3] - box2[1]
    )

    union = area1 + area2 - inter

    if union <= 0:
        return 0.0

    return inter / union


# ============================================================
# 单类别匹配
# ============================================================

def evaluate_class(
    all_predictions,
    class_id,
    conf_threshold,
    iou_threshold=0.50,
):
    total_gt = 0
    total_tp = 0
    total_fp = 0

    for item in all_predictions:

        image_predictions = [
            p
            for p in item["predictions"]
            if (
                int(p["class_id"]) == class_id
                and float(p["confidence"]) >= conf_threshold
            )
        ]

        image_predictions.sort(
            key=lambda x: float(x["confidence"]),
            reverse=True
        )

        image_ground_truths = [
            g
            for g in item["ground_truths"]
            if int(g["class_id"]) == class_id
        ]

        total_gt += len(image_ground_truths)

        matched_gt = set()

        for pred in image_predictions:

            pred_box = pred["bbox"]

            best_iou = 0.0
            best_gt_idx = -1

            for gt_idx, gt in enumerate(image_ground_truths):

                if gt_idx in matched_gt:
                    continue

                gt_box = gt["bbox"]

                iou = box_iou(
                    pred_box,
                    gt_box
                )

                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if (
                best_gt_idx >= 0
                and best_iou >= iou_threshold
            ):
                matched_gt.add(best_gt_idx)
                total_tp += 1
            else:
                total_fp += 1

    total_fn = total_gt - total_tp

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0
        else 0.0
    )

    recall = (
        total_tp / total_gt
        if total_gt > 0
        else 0.0
    )

    return {
        "gt": total_gt,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": precision,
        "recall": recall,
    }


# ============================================================
# 主程序
# ============================================================

def main():

    print()
    print("=" * 90)
    print("Exp8 predictions.json 诊断")
    print("=" * 90)

    if not os.path.exists(PRED_JSON):
        raise FileNotFoundError(
            f"找不到 predictions.json:\n{PRED_JSON}"
        )

    with open(
        PRED_JSON,
        "r",
        encoding="utf-8"
    ) as f:
        all_predictions = json.load(f)

    print()
    print("JSON:")
    print(PRED_JSON)

    print()
    print("图片数量:", len(all_predictions))

    # ========================================================
    # 1. 基本统计
    # ========================================================

    total_predictions = 0

    prediction_counts = []
    gt_counts = []

    source_counter = Counter()
    class_counter = Counter()
    class_source_counter = Counter()

    confidence_values = []

    invalid_box_count = 0
    out_of_image_count = 0

    image_widths = []
    image_heights = []

    max_prediction_image = None
    max_prediction_count = -1

    for item in all_predictions:

        image = item["image"]

        width = float(item["width"])
        height = float(item["height"])

        image_widths.append(width)
        image_heights.append(height)

        preds = item["predictions"]
        gts = item["ground_truths"]

        prediction_counts.append(len(preds))
        gt_counts.append(len(gts))

        if len(preds) > max_prediction_count:
            max_prediction_count = len(preds)
            max_prediction_image = image

        total_predictions += len(preds)

        for p in preds:

            cls_id = int(p["class_id"])
            conf = float(p["confidence"])
            bbox = p["bbox"]
            source = p.get("source", "unknown")

            class_counter[cls_id] += 1
            source_counter[source] += 1
            class_source_counter[
                (cls_id, source)
            ] += 1

            confidence_values.append(conf)

            x1, y1, x2, y2 = map(
                float,
                bbox
            )

            bw = x2 - x1
            bh = y2 - y1

            if bw <= 0 or bh <= 0:
                invalid_box_count += 1

            if (
                x1 < 0
                or y1 < 0
                or x2 > width
                or y2 > height
            ):
                out_of_image_count += 1

    confidence_values = np.asarray(
        confidence_values,
        dtype=np.float64
    )

    prediction_counts_np = np.asarray(
        prediction_counts,
        dtype=np.float64
    )

    gt_counts_np = np.asarray(
        gt_counts,
        dtype=np.float64
    )

    print()
    print("-" * 90)
    print("一、总体预测规模")
    print("-" * 90)

    print(
        f"总图片数              = {len(all_predictions)}"
    )

    print(
        f"总预测框数            = {total_predictions}"
    )

    print(
        f"平均每图预测框        = "
        f"{prediction_counts_np.mean():.2f}"
    )

    print(
        f"中位数每图预测框      = "
        f"{np.median(prediction_counts_np):.2f}"
    )

    print(
        f"最大单图预测框        = "
        f"{max_prediction_count}"
    )

    print(
        f"最大预测图片          = "
        f"{max_prediction_image}"
    )

    print(
        f"平均每图 GT            = "
        f"{gt_counts_np.mean():.2f}"
    )

    # ========================================================
    # 2. Source
    # ========================================================

    print()
    print("-" * 90)
    print("二、预测来源")
    print("-" * 90)

    for source, count in sorted(
        source_counter.items(),
        key=lambda x: x[1],
        reverse=True
    ):
        ratio = (
            count / total_predictions
            if total_predictions > 0
            else 0
        )

        print(
            f"{source:<12}"
            f"{count:>12}"
            f"  ({ratio * 100:>7.2f}%)"
        )

    # ========================================================
    # 3. 类别
    # ========================================================

    print()
    print("-" * 90)
    print("三、预测类别分布")
    print("-" * 90)

    for cls_id in range(4):

        name = CLASS_NAMES[cls_id]
        count = class_counter[cls_id]

        print(
            f"{name:<12}"
            f"{count:>12}"
        )

    # ========================================================
    # 4. Class + Source
    # ========================================================

    print()
    print("-" * 90)
    print("四、类别 × 来源")
    print("-" * 90)

    for cls_id in range(4):

        name = CLASS_NAMES[cls_id]

        full_count = class_source_counter[
            (cls_id, "full")
        ]

        tile_count = class_source_counter[
            (cls_id, "tile")
        ]

        print(
            f"{name:<12}"
            f"full={full_count:<10}"
            f"tile={tile_count:<10}"
            f"total={full_count + tile_count}"
        )

    # ========================================================
    # 5. 坐标检查
    # ========================================================

    print()
    print("-" * 90)
    print("五、坐标合法性")
    print("-" * 90)

    print(
        f"负面积/零面积框       = "
        f"{invalid_box_count}"
    )

    print(
        f"越出原图边界框        = "
        f"{out_of_image_count}"
    )

    if total_predictions > 0:

        print(
            f"非法面积比例          = "
            f"{invalid_box_count / total_predictions * 100:.4f}%"
        )

        print(
            f"越界框比例            = "
            f"{out_of_image_count / total_predictions * 100:.4f}%"
        )

    # ========================================================
    # 6. Confidence 分布
    # ========================================================

    print()
    print("-" * 90)
    print("六、Confidence 分布")
    print("-" * 90)

    if len(confidence_values) > 0:

        quantiles = [
            0.00,
            0.10,
            0.25,
            0.50,
            0.75,
            0.90,
            0.95,
            0.99,
            1.00,
        ]

        print()

        for q in quantiles:

            value = np.quantile(
                confidence_values,
                q
            )

            print(
                f"Q{q * 100:>6.1f}%"
                f" = {value:.6f}"
            )

    # ========================================================
    # 7. Confidence 区间
    # ========================================================

    print()
    print("-" * 90)
    print("七、Confidence 区间")
    print("-" * 90)

    bins = [
        (0.001, 0.005),
        (0.005, 0.010),
        (0.010, 0.020),
        (0.020, 0.050),
        (0.050, 0.100),
        (0.100, 0.200),
        (0.200, 0.300),
        (0.300, 0.500),
        (0.500, 1.001),
    ]

    for low, high in bins:

        count = int(
            np.sum(
                (
                    confidence_values >= low
                )
                &
                (
                    confidence_values < high
                )
            )
        )

        print(
            f"{low:>6.3f} ~ {high:>6.3f}"
            f" : {count:>10}"
        )

    # ========================================================
    # 8. 不重新推理，直接扫描 CONF
    # ========================================================

    print()
    print("=" * 110)
    print("八、直接使用现有 predictions.json 扫描 CONF")
    print("=" * 110)

    header = (
        f"{'CONF':>8}"
        f"{'TP':>10}"
        f"{'FP':>12}"
        f"{'FN':>10}"
        f"{'Precision':>14}"
        f"{'Recall':>12}"
        f"{'GT Recall':>14}"
    )

    print()
    print(header)
    print("-" * 110)

    for conf_threshold in THRESHOLDS:

        cracked = evaluate_class(
            all_predictions,
            class_id=1,
            conf_threshold=conf_threshold,
            iou_threshold=IOU_THRESHOLD
        )

        print(
            f"{conf_threshold:>8.3f}"
            f"{cracked['tp']:>10}"
            f"{cracked['fp']:>12}"
            f"{cracked['fn']:>10}"
            f"{cracked['precision']:>14.6f}"
            f"{cracked['recall']:>12.6f}"
            f"{cracked['recall']:>14.6f}"
        )

    # ========================================================
    # 9. 四类别扫描
    # ========================================================

    print()
    print("=" * 110)
    print("九、不同 CONF 下四类别 Recall")
    print("=" * 110)

    print()

    print(
        f"{'CONF':>8}"
        f"{'bird_drop':>14}"
        f"{'cracked':>14}"
        f"{'dusty':>14}"
        f"{'panel':>14}"
    )

    print("-" * 70)

    for conf_threshold in THRESHOLDS:

        values = []

        for cls_id in range(4):

            result = evaluate_class(
                all_predictions,
                class_id=cls_id,
                conf_threshold=conf_threshold,
                iou_threshold=IOU_THRESHOLD
            )

            values.append(result["recall"])

        print(
            f"{conf_threshold:>8.3f}"
            f"{values[0]:>14.6f}"
            f"{values[1]:>14.6f}"
            f"{values[2]:>14.6f}"
            f"{values[3]:>14.6f}"
        )

    # ========================================================
    # 10. cracked source 统计
    # ========================================================

    print()
    print("=" * 90)
    print("十、Cracked 预测来源 × Confidence")
    print("=" * 90)

    for source in ["full", "tile"]:

        values = [
            float(p["confidence"])
            for item in all_predictions
            for p in item["predictions"]
            if (
                int(p["class_id"]) == 1
                and p.get("source", "unknown") == source
            )
        ]

        if len(values) == 0:
            print(
                f"{source:<10} 无预测"
            )
            continue

        arr = np.asarray(
            values,
            dtype=np.float64
        )

        print()
        print(
            f"{source}: "
            f"数量={len(arr)} "
            f"mean={arr.mean():.6f} "
            f"median={np.median(arr):.6f} "
            f"p90={np.quantile(arr, 0.90):.6f} "
            f"p99={np.quantile(arr, 0.99):.6f}"
        )

    print()
    print("=" * 90)
    print("诊断完成")
    print("=" * 90)


if __name__ == "__main__":
    main()