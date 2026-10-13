# -*- coding: utf-8 -*-

"""
Exp8 Test：按 cracked GT 面积分层分析

直接读取已有 predictions.json
不重新推理。

分析内容：
1. 读取 Test 中所有 cracked GT
2. 计算 GT bbox 面积 / 整图面积
3. 按目标面积分桶
4. 在不同 CONF 下进行 IoU=0.50 匹配
5. 输出每个尺寸区间：
   GT数量
   TP
   FN
   Recall
   TP来源：full / tile
   平均 GT 面积比例

输出：
    exp8_test/
        exp8_size_analysis.csv
        exp8_size_analysis_by_conf.csv
"""

from pathlib import Path
import os
import csv
import json

import numpy as np


# ============================================================
# 1. 输入文件
# ============================================================

PRED_JSON = (
    str(Path(__file__).resolve().parent.parent) +
    r"\runs\detect\runs\final_standard_metrics"
    r"\exp8_test\predictions.json"
)

OUTPUT_DIR = os.path.dirname(PRED_JSON)

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "exp8_size_analysis.csv"
)

OUTPUT_CONF_CSV = os.path.join(
    OUTPUT_DIR,
    "exp8_size_analysis_by_conf.csv"
)


# ============================================================
# 2. 类别
# ============================================================

CRACKED_ID = 1


# ============================================================
# 3. 尺寸分桶
#
# area_frac =
# bbox_area / image_area
# ============================================================

SIZE_BINS = [
    ("<0.1%", 0.0, 0.001),
    ("0.1-0.5%", 0.001, 0.005),
    ("0.5-2%", 0.005, 0.02),
    ("2-5%", 0.02, 0.05),
    (">=5%", 0.05, 1.0),
]


# ============================================================
# 4. CONF
# ============================================================

CONF_THRESHOLDS = [
    0.001,
    0.002,
    0.005,
    0.010,
    0.020,
    0.050,
    0.100,
]


IOU_THRESHOLD = 0.50


# ============================================================
# 5. IoU
# ============================================================

def box_iou(box1, box2):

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

    inter = (
        inter_w
        * inter_h
    )

    area1 = (
        max(
            0.0,
            float(box1[2]) - float(box1[0])
        )
        *
        max(
            0.0,
            float(box1[3]) - float(box1[1])
        )
    )

    area2 = (
        max(
            0.0,
            float(box2[2]) - float(box2[0])
        )
        *
        max(
            0.0,
            float(box2[3]) - float(box2[1])
        )
    )

    union = (
        area1
        + area2
        - inter
    )

    if union <= 0:
        return 0.0

    return inter / union


# ============================================================
# 6. Size bin
# ============================================================

def get_size_bin(
    area_frac
):

    for name, low, high in SIZE_BINS:

        if (
            area_frac >= low
            and area_frac < high
        ):
            return name

    return ">=5%"


# ============================================================
# 7. 读取 JSON
# ============================================================

def load_predictions():

    if not os.path.exists(
        PRED_JSON
    ):
        raise FileNotFoundError(
            "找不到 predictions.json:\n"
            + PRED_JSON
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
            "predictions.json 顶层不是 list"
        )

    return data


# ============================================================
# 8. 建立 GT 列表
# ============================================================

def build_gt_records(
    all_predictions
):

    records = []

    for item in all_predictions:

        image_name = item["image"]

        image_w = float(
            item["width"]
        )

        image_h = float(
            item["height"]
        )

        image_area = (
            image_w
            * image_h
        )

        for gt_index, gt in enumerate(
            item["ground_truths"]
        ):

            if int(
                gt["class_id"]
            ) != CRACKED_ID:
                continue

            box = gt["bbox"]

            x1 = float(box[0])
            y1 = float(box[1])
            x2 = float(box[2])
            y2 = float(box[3])

            box_w = max(
                0.0,
                x2 - x1
            )

            box_h = max(
                0.0,
                y2 - y1
            )

            area_px = (
                box_w
                * box_h
            )

            area_frac = (
                area_px
                / image_area
                if image_area > 0
                else 0.0
            )

            width_frac = (
                box_w
                / image_w
                if image_w > 0
                else 0.0
            )

            height_frac = (
                box_h
                / image_h
                if image_h > 0
                else 0.0
            )

            records.append(
                {
                    "image": image_name,
                    "gt_index": gt_index,
                    "bbox": [
                        x1,
                        y1,
                        x2,
                        y2
                    ],
                    "area_px": area_px,
                    "area_frac": area_frac,
                    "width_frac": width_frac,
                    "height_frac": height_frac,
                    "size_bin": get_size_bin(
                        area_frac
                    ),
                }
            )

    return records


# ============================================================
# 9. 对每一个 GT 进行匹配
#
# 这里不是“按预测框先匹配”。
# 而是针对每个 GT 找最佳预测。
#
# 同一个 prediction 不能匹配多个 GT。
# 所以最终仍然需要做 greedy matching。
# ============================================================

def match_image(
    predictions,
    ground_truths,
    conf_threshold
):

    # --------------------------------------------------------
    # 过滤预测
    # --------------------------------------------------------

    preds = []

    for p in predictions:

        if int(
            p["class_id"]
        ) != CRACKED_ID:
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

    # --------------------------------------------------------
    # Greedy matching
    # --------------------------------------------------------

    matched_gt = set()

    matched = []

    for pred in preds:

        pred_box = pred["bbox"]

        best_iou = 0.0
        best_gt_idx = -1

        for gt_idx, gt in enumerate(
            ground_truths
        ):

            if gt_idx in matched_gt:
                continue

            current_iou = box_iou(
                pred_box,
                gt["bbox"]
            )

            if current_iou > best_iou:

                best_iou = current_iou
                best_gt_idx = gt_idx

        if (
            best_gt_idx >= 0
            and best_iou >= IOU_THRESHOLD
        ):

            matched_gt.add(
                best_gt_idx
            )

            matched.append(
                {
                    "gt_index": best_gt_idx,
                    "pred_conf": float(
                        pred["confidence"]
                    ),
                    "pred_source": pred.get(
                        "source",
                        "unknown"
                    ),
                    "iou": float(
                        best_iou
                    ),
                }
            )

    return matched


# ============================================================
# 10. 单 CONF 分析
# ============================================================

def analyze_one_conf(
    all_predictions,
    gt_records,
    conf_threshold
):

    # --------------------------------------------------------
    # image -> GT records
    # --------------------------------------------------------

    gt_by_image = {}

    for gt in gt_records:

        gt_by_image.setdefault(
            gt["image"],
            []
        ).append(gt)

    # --------------------------------------------------------
    # image -> predictions
    # --------------------------------------------------------

    pred_by_image = {}

    for item in all_predictions:

        pred_by_image[
            item["image"]
        ] = item["predictions"]

    # --------------------------------------------------------
    # 每个 GT 状态
    # --------------------------------------------------------

    result_rows = []

    for image_name, gts in (
        gt_by_image.items()
    ):

        preds = pred_by_image.get(
            image_name,
            []
        )

        matched = match_image(
            preds,
            gts,
            conf_threshold
        )

        matched_by_gt = {
            m["gt_index"]: m
            for m in matched
        }

        for local_gt_idx, gt in enumerate(
            gts
        ):

            match = matched_by_gt.get(
                local_gt_idx
            )

            if match is None:

                result_rows.append(
                    {
                        **gt,
                        "conf": conf_threshold,
                        "matched": 0,
                        "pred_conf": "",
                        "pred_source": "",
                        "iou": "",
                    }
                )

            else:

                result_rows.append(
                    {
                        **gt,
                        "conf": conf_threshold,
                        "matched": 1,
                        "pred_conf": match[
                            "pred_conf"
                        ],
                        "pred_source": match[
                            "pred_source"
                        ],
                        "iou": match[
                            "iou"
                        ],
                    }
                )

    return result_rows


# ============================================================
# 11. 汇总某个 CONF
# ============================================================

def summarize_results(
    rows
):

    summary = []

    for size_name, _, _ in SIZE_BINS:

        group = [
            r
            for r in rows
            if r["size_bin"] == size_name
        ]

        gt_count = len(group)

        tp = sum(
            int(r["matched"])
            for r in group
        )

        fn = (
            gt_count
            - tp
        )

        recall = (
            tp / gt_count
            if gt_count > 0
            else 0.0
        )

        # -----------------------------------------------
        # matched prediction source
        # -----------------------------------------------

        full_tp = sum(
            1
            for r in group
            if (
                int(r["matched"]) == 1
                and r["pred_source"] == "full"
            )
        )

        tile_tp = sum(
            1
            for r in group
            if (
                int(r["matched"]) == 1
                and r["pred_source"] == "tile"
            )
        )

        # -----------------------------------------------
        # area
        # -----------------------------------------------

        if gt_count > 0:

            mean_area_frac = float(
                np.mean(
                    [
                        r["area_frac"]
                        for r in group
                    ]
                )
            )

            median_area_frac = float(
                np.median(
                    [
                        r["area_frac"]
                        for r in group
                    ]
                )
            )

            mean_width_frac = float(
                np.mean(
                    [
                        r["width_frac"]
                        for r in group
                    ]
                )
            )

            mean_height_frac = float(
                np.mean(
                    [
                        r["height_frac"]
                        for r in group
                    ]
                )
            )

        else:

            mean_area_frac = 0.0
            median_area_frac = 0.0
            mean_width_frac = 0.0
            mean_height_frac = 0.0

        # -----------------------------------------------
        # matched confidence / IoU
        # -----------------------------------------------

        matched_rows = [
            r
            for r in group
            if int(r["matched"]) == 1
        ]

        if matched_rows:

            matched_conf_mean = float(
                np.mean(
                    [
                        float(r["pred_conf"])
                        for r in matched_rows
                    ]
                )
            )

            matched_conf_median = float(
                np.median(
                    [
                        float(r["pred_conf"])
                        for r in matched_rows
                    ]
                )
            )

            matched_iou_mean = float(
                np.mean(
                    [
                        float(r["iou"])
                        for r in matched_rows
                    ]
                )
            )

            matched_iou_median = float(
                np.median(
                    [
                        float(r["iou"])
                        for r in matched_rows
                    ]
                )
            )

        else:

            matched_conf_mean = 0.0
            matched_conf_median = 0.0
            matched_iou_mean = 0.0
            matched_iou_median = 0.0

        summary.append(
            {
                "size_bin": size_name,
                "gt": gt_count,
                "tp": tp,
                "fn": fn,
                "recall": recall,
                "full_tp": full_tp,
                "tile_tp": tile_tp,
                "mean_area_frac": mean_area_frac,
                "median_area_frac": median_area_frac,
                "mean_width_frac": mean_width_frac,
                "mean_height_frac": mean_height_frac,
                "matched_conf_mean": matched_conf_mean,
                "matched_conf_median": matched_conf_median,
                "matched_iou_mean": matched_iou_mean,
                "matched_iou_median": matched_iou_median,
            }
        )

    return summary


# ============================================================
# 12. 保存 CSV
# ============================================================

def save_csv(
    path,
    rows
):

    if not rows:
        return

    fieldnames = list(
        rows[0].keys()
    )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


# ============================================================
# 13. 打印某个 CONF
# ============================================================

def print_summary(
    summary,
    conf
):

    print()
    print("=" * 125)
    print(
        f"CONF = {conf:.4f}"
    )
    print("=" * 125)

    print(
        f"{'Size Bin':<12}"
        f"{'GT':>8}"
        f"{'TP':>8}"
        f"{'FN':>8}"
        f"{'Recall':>12}"
        f"{'Full TP':>10}"
        f"{'Tile TP':>10}"
        f"{'Mean Area%':>14}"
        f"{'Median Area%':>16}"
        f"{'MatchConf':>14}"
    )

    print(
        "-" * 125
    )

    for r in summary:

        print(
            f"{r['size_bin']:<12}"
            f"{r['gt']:>8}"
            f"{r['tp']:>8}"
            f"{r['fn']:>8}"
            f"{r['recall']:>12.4f}"
            f"{r['full_tp']:>10}"
            f"{r['tile_tp']:>10}"
            f"{r['mean_area_frac'] * 100:>13.4f}%"
            f"{r['median_area_frac'] * 100:>15.4f}%"
            f"{r['matched_conf_median']:>14.6f}"
        )


# ============================================================
# 14. 主程序
# ============================================================

def main():

    print()
    print("=" * 100)
    print("Exp8 Test - Cracked GT 尺寸分层分析")
    print("=" * 100)

    print()
    print(
        "读取："
    )

    print(
        PRED_JSON
    )

    all_predictions = load_predictions()

    print()
    print(
        f"Test 图片 = "
        f"{len(all_predictions)}"
    )

    # --------------------------------------------------------
    # GT
    # --------------------------------------------------------

    gt_records = build_gt_records(
        all_predictions
    )

    print(
        f"Cracked GT = "
        f"{len(gt_records)}"
    )

    # --------------------------------------------------------
    # SIZE distribution
    # --------------------------------------------------------

    print()
    print("-" * 100)
    print("一、Cracked GT 尺寸分布")
    print("-" * 100)

    for size_name, _, _ in SIZE_BINS:

        group = [
            g
            for g in gt_records
            if g["size_bin"] == size_name
        ]

        if group:

            mean_area = np.mean(
                [
                    g["area_frac"]
                    for g in group
                ]
            )

            median_area = np.median(
                [
                    g["area_frac"]
                    for g in group
                ]
            )

        else:

            mean_area = 0.0
            median_area = 0.0

        print(
            f"{size_name:<12}"
            f"GT={len(group):>6}"
            f"mean_area={mean_area * 100:>10.4f}%"
            f"median_area={median_area * 100:>10.4f}%"
        )

    # --------------------------------------------------------
    # 所有 CONF
    # --------------------------------------------------------

    all_summary_rows = []
    all_gt_detail_rows = []

    for conf in CONF_THRESHOLDS:

        gt_detail = analyze_one_conf(
            all_predictions,
            gt_records,
            conf
        )

        summary = summarize_results(
            gt_detail
        )

        for row in summary:

            all_summary_rows.append(
                {
                    "conf": conf,
                    **row
                }
            )

        # 每个 CONF 的 GT 级数据
        for row in gt_detail:

            all_gt_detail_rows.append(
                {
                    **row
                }
            )

        print_summary(
            summary,
            conf
        )

    # --------------------------------------------------------
    # 保存 summary CSV
    # --------------------------------------------------------

    save_csv(
        OUTPUT_CSV,
        all_summary_rows
    )

    # --------------------------------------------------------
    # 保存 GT detail
    #
    # 覆盖在同一个 CSV 里不够方便，所以另外保存
    # --------------------------------------------------------

    detail_csv = os.path.join(
        OUTPUT_DIR,
        "exp8_gt_object_detail_by_conf.csv"
    )

    save_csv(
        detail_csv,
        all_gt_detail_rows
    )

    # --------------------------------------------------------
    # 保存一个“每尺寸最佳 Recall”表
    # --------------------------------------------------------

    best_rows = []

    for size_name, _, _ in SIZE_BINS:

        group = [
            r
            for r in all_summary_rows
            if r["size_bin"] == size_name
        ]

        if not group:
            continue

        best = max(
            group,
            key=lambda x: (
                x["recall"],
                -x["conf"]
            )
        )

        best_rows.append(
            {
                "size_bin": size_name,
                "best_conf": best["conf"],
                "gt": best["gt"],
                "tp": best["tp"],
                "fn": best["fn"],
                "recall": best["recall"],
                "full_tp": best["full_tp"],
                "tile_tp": best["tile_tp"],
                "mean_area_frac": best[
                    "mean_area_frac"
                ],
                "median_area_frac": best[
                    "median_area_frac"
                ],
                "matched_conf_median": best[
                    "matched_conf_median"
                ],
            }
        )

    best_csv = os.path.join(
        OUTPUT_DIR,
        "exp8_best_recall_by_size.csv"
    )

    save_csv(
        best_csv,
        best_rows
    )

    # --------------------------------------------------------
    # 输出
    # --------------------------------------------------------

    print()
    print("=" * 100)
    print("输出文件")
    print("=" * 100)

    print()
    print(
        "尺寸 × CONF 汇总："
    )

    print(
        OUTPUT_CSV
    )

    print()
    print(
        "GT 级详细结果："
    )

    print(
        detail_csv
    )

    print()
    print(
        "每尺寸最佳 Recall："
    )

    print(
        best_csv
    )

    print()
    print("=" * 100)
    print("分析完成")
    print("=" * 100)


if __name__ == "__main__":
    main()