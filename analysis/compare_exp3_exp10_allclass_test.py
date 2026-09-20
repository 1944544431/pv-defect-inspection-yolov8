# -*- coding: utf-8 -*-
"""
Exp3 vs Exp10 Test 全类别 FP/FN 与跨类别混淆分析

目的：
1. 在同一独立 Test 集上比较 Exp3 / Exp10
2. conf=0.25，做部署式单阈值诊断
3. 对四个类别分别计算 TP / FP / FN / Precision / Recall
4. 统计 FP/FN 的增减
5. 检查跨类别混淆：
      cracked -> dusty
      dusty   -> panel
      panel   -> dusty
      等
6. 输出 CSV，便于后续决定是否继续 Exp10

注意：
- 本脚本是诊断工具，不替代 Ultralytics 官方 mAP 指标
- Test 集保持 v1_clean/test 不变
"""

from pathlib import Path
from collections import Counter, defaultdict

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


ROOT = Path(r"D:\Other\pv-defect-inspection-yolov8")

TEST_IMAGES = ROOT / r"dataset\processed\v1_clean\test\images"
TEST_LABELS = ROOT / r"dataset\processed\v1_clean\test\labels"

EXP3_MODEL = (
    ROOT
    / r"runs\detect\runs\yolov8s_exp3_capacity-2"
    / "weights"
    / "best.pt"
)

EXP10_MODEL = (
    ROOT
    / r"runs\detect\runs\yolov8s_exp10_hard5"
    / "weights"
    / "best.pt"
)

OUT_DIR = ROOT / "analysis_exp3_exp10_allclass_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 部署式诊断阈值
CONF = 0.25

# GT / prediction 匹配阈值
IOU = 0.50

# 与之前推理保持一致
IMGSZ = 640
DEVICE = 0
NMS_IOU = 0.70
MAX_DET = 300

CLASS_NAMES = {
    0: "bird_drop",
    1: "cracked",
    2: "dusty",
    3: "panel",
}

VALID_EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


def box_iou(a, b):
    """
    xyxy -> IoU
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)

    inter = iw * ih

    area_a = (
        max(0.0, ax2 - ax1)
        * max(0.0, ay2 - ay1)
    )

    area_b = (
        max(0.0, bx2 - bx1)
        * max(0.0, by2 - by1)
    )

    union = area_a + area_b - inter

    if union <= 0:
        return 0.0

    return inter / union


def read_gt(image_path):
    """
    读取该图片全部 GT。

    返回：
    [
        {
            "cls": int,
            "box": [x1,y1,x2,y2]
        }
    ]
    """
    img = cv2.imread(str(image_path))

    if img is None:
        raise RuntimeError(
            f"无法读取图片：{image_path}"
        )

    h, w = img.shape[:2]

    label_path = (
        TEST_LABELS
        / f"{image_path.stem}.txt"
    )

    gts = []

    if not label_path.exists():
        return gts

    with label_path.open(
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:
            p = line.strip().split()

            if len(p) < 5:
                continue

            cls = int(float(p[0]))

            cx, cy, bw, bh = map(
                float,
                p[1:5]
            )

            x1 = (cx - bw / 2.0) * w
            y1 = (cy - bh / 2.0) * h
            x2 = (cx + bw / 2.0) * w
            y2 = (cy + bh / 2.0) * h

            gts.append(
                {
                    "cls": cls,
                    "box": [
                        x1,
                        y1,
                        x2,
                        y2,
                    ],
                }
            )

    return gts


def predict_all(model, image_path):
    """
    对单张图片进行全部类别预测。
    """
    result = model.predict(
        source=str(image_path),
        imgsz=IMGSZ,
        conf=CONF,
        iou=NMS_IOU,
        device=DEVICE,
        max_det=MAX_DET,
        verbose=False,
        save=False,
    )[0]

    preds = []

    if (
        result.boxes is None
        or len(result.boxes) == 0
    ):
        return preds

    boxes = (
        result.boxes.xyxy
        .detach()
        .cpu()
        .numpy()
    )

    confs = (
        result.boxes.conf
        .detach()
        .cpu()
        .numpy()
    )

    classes = (
        result.boxes.cls
        .detach()
        .cpu()
        .numpy()
        .astype(int)
    )

    for box, conf, cls in zip(
        boxes,
        confs,
        classes,
    ):

        if cls not in CLASS_NAMES:
            continue

        preds.append(
            {
                "cls": int(cls),
                "box": [
                    float(v)
                    for v in box
                ],
                "conf": float(conf),
            }
        )

    return preds


def greedy_class_aware_match(
    gts,
    preds,
):
    """
    先按类别做一对一贪心匹配。

    只有：
        prediction class == GT class
        且 IoU >= IOU
    才算 TP。

    返回：
        matched_gt
        matched_pred
        gt_matches
        pred_matches
    """

    candidate_pairs = []

    for gi, gt in enumerate(gts):

        for pi, pred in enumerate(preds):

            if gt["cls"] != pred["cls"]:
                continue

            iou = box_iou(
                gt["box"],
                pred["box"]
            )

            if iou >= IOU:
                candidate_pairs.append(
                    (
                        iou,
                        gi,
                        pi,
                    )
                )

    candidate_pairs.sort(
        key=lambda x: x[0],
        reverse=True,
    )

    matched_gt = set()
    matched_pred = set()

    gt_matches = {}
    pred_matches = {}

    for iou, gi, pi in candidate_pairs:

        if gi in matched_gt:
            continue

        if pi in matched_pred:
            continue

        matched_gt.add(gi)
        matched_pred.add(pi)

        gt_matches[gi] = {
            "pred_index": pi,
            "iou": float(iou),
        }

        pred_matches[pi] = {
            "gt_index": gi,
            "iou": float(iou),
        }

    return (
        matched_gt,
        matched_pred,
        gt_matches,
        pred_matches,
    )


def best_any_class_match(
    target_box,
    candidates,
):
    """
    在所有类别候选中找最高 IoU。
    """
    best_iou = 0.0
    best_index = None

    for i, item in enumerate(
        candidates
    ):

        iou = box_iou(
            target_box,
            item["box"]
        )

        if iou > best_iou:
            best_iou = iou
            best_index = i

    return best_index, best_iou


def main():

    print("=" * 80)
    print("Exp3 vs Exp10 Test：全类别 FP/FN + 跨类别混淆分析")
    print("=" * 80)

    print(
        f"CONF={CONF}, IoU={IOU}, imgsz={IMGSZ}"
    )

    for p in [
        TEST_IMAGES,
        TEST_LABELS,
        EXP3_MODEL,
        EXP10_MODEL,
    ]:

        if not p.exists():
            raise FileNotFoundError(
                f"找不到：{p}"
            )

    image_files = sorted(
        p
        for p in TEST_IMAGES.iterdir()
        if (
            p.is_file()
            and p.suffix.lower()
            in VALID_EXTS
        )
    )

    print(
        f"Test 图片数量：{len(image_files)}"
    )

    print("加载模型...")
    exp3 = YOLO(str(EXP3_MODEL))
    exp10 = YOLO(str(EXP10_MODEL))
    print("模型加载完成。")
    print()

    model_map = {
        "Exp3": exp3,
        "Exp10": exp10,
    }

    rows = []
    confusion_rows = []

    # 每个模型的 TP / FP / FN
    stats = {
        model_name: {
            cls_id: {
                "tp": 0,
                "fp": 0,
                "fn": 0,
            }
            for cls_id in CLASS_NAMES
        }
        for model_name in model_map
    }

    # prediction 总数
    total_predictions = {
        name: 0
        for name in model_map
    }

    # 图片级错误计数
    image_error_counts = {
        name: {
            "images_with_fp": 0,
            "images_with_fn": 0,
            "images_with_cross_class_confusion": 0,
        }
        for name in model_map
    }

    for image_idx, image_path in enumerate(
        image_files,
        start=1,
    ):

        gts = read_gt(image_path)

        predictions_by_model = {}

        for model_name, model in model_map.items():

            predictions = predict_all(
                model,
                image_path,
            )

            predictions_by_model[
                model_name
            ] = predictions

            total_predictions[
                model_name
            ] += len(predictions)

        for model_name, predictions in (
            predictions_by_model.items()
        ):

            (
                matched_gt,
                matched_pred,
                gt_matches,
                pred_matches,
            ) = greedy_class_aware_match(
                gts,
                predictions,
            )

            image_has_fp = False
            image_has_fn = False
            image_has_confusion = False

            # ------------------------------------------------
            # GT -> FN / TP
            # ------------------------------------------------

            for gi, gt in enumerate(gts):

                cls_id = gt["cls"]

                if gi in matched_gt:

                    stats[
                        model_name
                    ][cls_id]["tp"] += 1

                    match = gt_matches[gi]

                    rows.append(
                        {
                            "model": model_name,
                            "image": image_path.name,
                            "gt_index": gi,
                            "gt_class": CLASS_NAMES[
                                cls_id
                            ],
                            "status": "TP",
                            "prediction_class": CLASS_NAMES[
                                predictions[
                                    match["pred_index"]
                                ]["cls"]
                            ],
                            "prediction_conf": predictions[
                                match["pred_index"]
                            ]["conf"],
                            "iou": match["iou"],
                        }
                    )

                    continue

                # 未匹配 GT = FN
                stats[
                    model_name
                ][cls_id]["fn"] += 1

                image_has_fn = True

                best_index, best_iou = (
                    best_any_class_match(
                        gt["box"],
                        predictions,
                    )
                )

                best_wrong_class = None
                best_wrong_conf = 0.0

                if (
                    best_index is not None
                    and best_iou >= IOU
                ):

                    best_pred = predictions[
                        best_index
                    ]

                    if (
                        best_pred["cls"]
                        != cls_id
                    ):

                        best_wrong_class = (
                            best_pred["cls"]
                        )

                        best_wrong_conf = (
                            best_pred["conf"]
                        )

                        image_has_confusion = True

                        confusion_rows.append(
                            {
                                "model": model_name,
                                "image": image_path.name,
                                "direction": "GT_missed_by_wrong_class",
                                "gt_class": CLASS_NAMES[
                                    cls_id
                                ],
                                "predicted_class": CLASS_NAMES[
                                    best_pred["cls"]
                                ],
                                "iou": best_iou,
                                "conf": best_wrong_conf,
                            }
                        )

                rows.append(
                    {
                        "model": model_name,
                        "image": image_path.name,
                        "gt_index": gi,
                        "gt_class": CLASS_NAMES[
                            cls_id
                        ],
                        "status": "FN",
                        "prediction_class": (
                            CLASS_NAMES[
                                best_wrong_class
                            ]
                            if best_wrong_class is not None
                            else ""
                        ),
                        "prediction_conf": (
                            best_wrong_conf
                            if best_wrong_class is not None
                            else 0.0
                        ),
                        "iou": best_iou,
                    }
                )

            # ------------------------------------------------
            # Prediction -> TP / FP
            # ------------------------------------------------

            for pi, pred in enumerate(
                predictions
            ):

                if pi in matched_pred:
                    continue

                cls_id = pred["cls"]

                stats[
                    model_name
                ][cls_id]["fp"] += 1

                image_has_fp = True

                best_gt_index, best_iou = (
                    best_any_class_match(
                        pred["box"],
                        gts,
                    )
                )

                wrong_gt_class = None

                if (
                    best_gt_index is not None
                    and best_iou >= IOU
                ):

                    wrong_gt_class_id = (
                        gts[
                            best_gt_index
                        ]["cls"]
                    )

                    if (
                        wrong_gt_class_id
                        != cls_id
                    ):

                        wrong_gt_class = (
                            wrong_gt_class_id
                        )

                        image_has_confusion = True

                        confusion_rows.append(
                            {
                                "model": model_name,
                                "image": image_path.name,
                                "direction": "FP_over_wrong_GT",
                                "gt_class": CLASS_NAMES[
                                    wrong_gt_class_id
                                ],
                                "predicted_class": CLASS_NAMES[
                                    cls_id
                                ],
                                "iou": best_iou,
                                "conf": pred["conf"],
                            }
                        )

                rows.append(
                    {
                        "model": model_name,
                        "image": image_path.name,
                        "gt_index": (
                            best_gt_index
                            if best_gt_index is not None
                            else -1
                        ),
                        "gt_class": (
                            CLASS_NAMES[
                                wrong_gt_class
                            ]
                            if wrong_gt_class is not None
                            else ""
                        ),
                        "status": "FP",
                        "prediction_class": CLASS_NAMES[
                            cls_id
                        ],
                        "prediction_conf": pred[
                            "conf"
                        ],
                        "iou": best_iou,
                    }
                )

            if image_has_fp:
                image_error_counts[
                    model_name
                ]["images_with_fp"] += 1

            if image_has_fn:
                image_error_counts[
                    model_name
                ]["images_with_fn"] += 1

            if image_has_confusion:
                image_error_counts[
                    model_name
                ][
                    "images_with_cross_class_confusion"
                ] += 1

        if (
            image_idx % 50 == 0
            or image_idx == len(image_files)
        ):

            print(
                f"[{image_idx}/{len(image_files)}]"
            )

    # ========================================================
    # 每类统计
    # ========================================================

    stat_rows = []

    for model_name in model_map:

        for cls_id, cls_name in CLASS_NAMES.items():

            s = stats[
                model_name
            ][cls_id]

            tp = s["tp"]
            fp = s["fp"]
            fn = s["fn"]

            precision = (
                tp / (tp + fp)
                if tp + fp > 0
                else 0.0
            )

            recall = (
                tp / (tp + fn)
                if tp + fn > 0
                else 0.0
            )

            f1 = (
                2 * precision * recall
                / (precision + recall)
                if precision + recall > 0
                else 0.0
            )

            stat_rows.append(
                {
                    "model": model_name,
                    "class_id": cls_id,
                    "class": cls_name,
                    "TP": tp,
                    "FP": fp,
                    "FN": fn,
                    "Precision": precision,
                    "Recall": recall,
                    "F1": f1,
                }
            )

    stats_df = pd.DataFrame(
        stat_rows
    )

    # ========================================================
    # Exp3 vs Exp10 差值
    # ========================================================

    delta_rows = []

    for cls_name in CLASS_NAMES.values():

        a = stats_df[
            (
                stats_df["model"]
                == "Exp3"
            )
            &
            (
                stats_df["class"]
                == cls_name
            )
        ].iloc[0]

        b = stats_df[
            (
                stats_df["model"]
                == "Exp10"
            )
            &
            (
                stats_df["class"]
                == cls_name
            )
        ].iloc[0]

        delta_rows.append(
            {
                "class": cls_name,

                "Exp3_TP": int(a["TP"]),
                "Exp10_TP": int(b["TP"]),
                "delta_TP": int(
                    b["TP"] - a["TP"]
                ),

                "Exp3_FP": int(a["FP"]),
                "Exp10_FP": int(b["FP"]),
                "delta_FP": int(
                    b["FP"] - a["FP"]
                ),

                "Exp3_FN": int(a["FN"]),
                "Exp10_FN": int(b["FN"]),
                "delta_FN": int(
                    b["FN"] - a["FN"]
                ),

                "Exp3_Precision": float(
                    a["Precision"]
                ),
                "Exp10_Precision": float(
                    b["Precision"]
                ),
                "delta_Precision": float(
                    b["Precision"]
                    - a["Precision"]
                ),

                "Exp3_Recall": float(
                    a["Recall"]
                ),
                "Exp10_Recall": float(
                    b["Recall"]
                ),
                "delta_Recall": float(
                    b["Recall"]
                    - a["Recall"]
                ),

                "Exp3_F1": float(
                    a["F1"]
                ),
                "Exp10_F1": float(
                    b["F1"]
                ),
                "delta_F1": float(
                    b["F1"]
                    - a["F1"]
                ),
            }
        )

    delta_df = pd.DataFrame(
        delta_rows
    )

    # ========================================================
    # 跨类别混淆汇总
    # ========================================================

    confusion_df = pd.DataFrame(
        confusion_rows
    )

    if len(confusion_df) > 0:

        confusion_summary = (
            confusion_df
            .groupby(
                [
                    "model",
                    "direction",
                    "gt_class",
                    "predicted_class",
                ]
            )
            .agg(
                count=("image", "count"),
                mean_iou=("iou", "mean"),
                mean_conf=("conf", "mean"),
            )
            .reset_index()
            .sort_values(
                [
                    "model",
                    "count",
                ],
                ascending=[True, False],
            )
        )

    else:

        confusion_summary = pd.DataFrame(
            columns=[
                "model",
                "direction",
                "gt_class",
                "predicted_class",
                "count",
                "mean_iou",
                "mean_conf",
            ]
        )

    # ========================================================
    # 输出文件
    # ========================================================

    stats_path = (
        OUT_DIR / "allclass_stats.csv"
    )

    delta_path = (
        OUT_DIR / "exp3_vs_exp10_delta.csv"
    )

    errors_path = (
        OUT_DIR / "allclass_error_details.csv"
    )

    confusion_path = (
        OUT_DIR / "cross_class_confusions.csv"
    )

    stats_df.to_csv(
        stats_path,
        index=False,
        encoding="utf-8-sig",
    )

    delta_df.to_csv(
        delta_path,
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(rows).to_csv(
        errors_path,
        index=False,
        encoding="utf-8-sig",
    )

    confusion_summary.to_csv(
        confusion_path,
        index=False,
        encoding="utf-8-sig",
    )

    # ========================================================
    # 控制台
    # ========================================================

    print()
    print("=" * 80)
    print("各类别 TP / FP / FN")
    print("=" * 80)

    print(
        stats_df.to_string(
            index=False,
            formatters={
                "Precision": "{:.4f}".format,
                "Recall": "{:.4f}".format,
                "F1": "{:.4f}".format,
            },
        )
    )

    print()
    print("=" * 80)
    print("Exp3 -> Exp10 差值")
    print("=" * 80)

    print(
        delta_df.to_string(
            index=False,
            formatters={
                "Exp3_Precision":
                    "{:.4f}".format,
                "Exp10_Precision":
                    "{:.4f}".format,
                "delta_Precision":
                    "{:+.4f}".format,
                "Exp3_Recall":
                    "{:.4f}".format,
                "Exp10_Recall":
                    "{:.4f}".format,
                "delta_Recall":
                    "{:+.4f}".format,
                "Exp3_F1":
                    "{:.4f}".format,
                "Exp10_F1":
                    "{:.4f}".format,
                "delta_F1":
                    "{:+.4f}".format,
            },
        )
    )

    print()
    print("=" * 80)
    print("图片级错误数量")
    print("=" * 80)

    for model_name in model_map:

        print(
            model_name,
            image_error_counts[
                model_name
            ],
        )

        print(
            f"总预测框："
            f"{total_predictions[model_name]}"
        )

    print()
    print("=" * 80)
    print("跨类别混淆汇总")
    print("=" * 80)

    if len(confusion_summary) == 0:

        print("没有发现 IoU >= 0.50 的跨类别混淆。")

    else:

        print(
            confusion_summary.to_string(
                index=False
            )
        )

    print()
    print("=" * 80)
    print("输出")
    print("=" * 80)

    print(stats_path)
    print(delta_path)
    print(errors_path)
    print(confusion_path)

    print()
    print("注意：")
    print(
        "上述 Precision/Recall 是 conf=0.25 + "
        "IoU=0.50 自定义诊断指标，不等同于 Ultralytics 官方 mAP。"
    )

    print("=" * 80)


if __name__ == "__main__":
    main()
