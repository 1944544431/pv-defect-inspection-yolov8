# -*- coding: utf-8 -*-
from _errors import note_swallowed

from pathlib import Path
import gc

import pandas as pd
import numpy as np
from PIL import Image
import yaml
import torch
from ultralytics import YOLO


# ============================================================
# 1. 项目路径
# ============================================================

PROJECT = Path(
    str(Path(__file__).resolve().parent.parent)
)

CSV_PATH = (
    PROJECT
    / "analysis_exp3_vs_exp6"
    / "comparison.csv"
)

DATA_YAML = (
    PROJECT
    / "dataset"
    / "processed"
    / "v1_clean"
    / "data.yaml"
)

# ============================================================
# 你刚才已经确认过的两个模型
# ============================================================

EXP3_MODEL = (
    PROJECT
    / "runs"
    / "detect"
    / "runs"
    / "yolov8s_exp3_capacity"
    / "weights"
    / "best.pt"
)

EXP6_MODEL = (
    PROJECT
    / "runs"
    / "detect"
    / "runs"
    / "yolov8s_exp6_1280-2"
    / "weights"
    / "best.pt"
)

OUT_DIR = (
    PROJECT
    / "analysis_exp3_vs_exp6"
    / "gt_iou_analysis"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. 参数
# ============================================================

IOU_THRESHOLD = 0.50

# 为了研究“模型有没有产生候选预测”，保留低 conf。
# 最终是否命中只由 IoU >= 0.50 决定。
PRED_CONF = 0.001

# 为了尽量复现原来的模型输入尺度
EXP3_IMGSZ = 640
EXP6_IMGSZ = 1280

DEVICE = 0 if torch.cuda.is_available() else "cpu"


# ============================================================
# 3. 基本检查
# ============================================================

print("=" * 70)
print("Exp3 vs Exp6 GT-Level 一对一 IoU 分析")
print("=" * 70)

print()
print("Exp3 模型：")
print(EXP3_MODEL)

print()
print("Exp6 模型：")
print(EXP6_MODEL)

if not EXP3_MODEL.exists():
    raise FileNotFoundError(
        f"\n找不到 Exp3 模型：\n{EXP3_MODEL}"
    )

if not EXP6_MODEL.exists():
    raise FileNotFoundError(
        f"\n找不到 Exp6 模型：\n{EXP6_MODEL}"
    )

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"\n找不到 comparison.csv：\n{CSV_PATH}"
    )

if not DATA_YAML.exists():
    raise FileNotFoundError(
        f"\n找不到 data.yaml：\n{DATA_YAML}"
    )


# ============================================================
# 4. GPU
# ============================================================

print()
print("=" * 70)
print("GPU 信息")
print("=" * 70)

if torch.cuda.is_available():

    print(
        "GPU：",
        torch.cuda.get_device_name(0)
    )

    total_mem = (
        torch.cuda
        .get_device_properties(0)
        .total_memory
        / 1024**3
    )

    print(
        f"显存：{total_mem:.2f} GB"
    )

else:

    print(
        "CUDA 不可用，使用 CPU。"
    )


# ============================================================
# 5. 读取 data.yaml
# ============================================================

print()
print("=" * 70)
print("读取 data.yaml")
print("=" * 70)

with open(
    DATA_YAML,
    "r",
    encoding="utf-8"
) as f:

    data = yaml.safe_load(f)


names = data["names"]

print(
    "类别 names =",
    names
)


cracked_id = None


if isinstance(names, dict):

    for k, v in names.items():

        if (
            str(v)
            .strip()
            .lower()
            == "cracked"
        ):

            cracked_id = int(k)
            break

else:

    for i, v in enumerate(names):

        if (
            str(v)
            .strip()
            .lower()
            == "cracked"
        ):

            cracked_id = i
            break


if cracked_id is None:

    raise RuntimeError(
        "data.yaml 中没有找到 cracked 类别。"
    )


print(
    "cracked 类别 ID =",
    cracked_id
)


# ============================================================
# 6. comparison.csv
# ============================================================

print()
print("=" * 70)
print("读取 comparison.csv")
print("=" * 70)

df = pd.read_csv(
    CSV_PATH
)

print(
    "图片数量 =",
    len(df)
)

print()
print(
    df["category"]
    .value_counts()
)


IMAGE_PATHS = [
    str(Path(x))
    for x in df["image"]
]


# ============================================================
# 7. IoU
# ============================================================

def box_iou(
    box1,
    box2
):

    x1 = max(
        box1[0],
        box2[0]
    )

    y1 = max(
        box1[1],
        box2[1]
    )

    x2 = min(
        box1[2],
        box2[2]
    )

    y2 = min(
        box1[3],
        box2[3]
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
            box1[2] - box1[0]
        )
        *
        max(
            0.0,
            box1[3] - box1[1]
        )
    )

    area2 = (
        max(
            0.0,
            box2[2] - box2[0]
        )
        *
        max(
            0.0,
            box2[3] - box2[1]
        )
    )

    union = (
        area1
        +
        area2
        -
        inter
    )

    if union <= 0:

        return 0.0

    return inter / union


# ============================================================
# 8. GT label 路径
# ============================================================

def label_from_image(
    image_path
):

    s = str(image_path)

    if "\\images\\" in s:

        s = s.replace(
            "\\images\\",
            "\\labels\\"
        )

    elif "/images/" in s:

        s = s.replace(
            "/images/",
            "/labels/"
        )

    else:

        raise RuntimeError(
            f"无法从图片路径识别 labels：\n"
            f"{image_path}"
        )

    return Path(s).with_suffix(
        ".txt"
    )


# ============================================================
# 9. 读取 cracked GT
# ============================================================

def read_gt(
    label_path,
    img_w,
    img_h
):

    boxes = []

    if not label_path.exists():

        return boxes


    with open(
        label_path,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            parts = (
                line
                .strip()
                .split()
            )

            if len(parts) < 5:
                continue

            try:

                cls = int(
                    float(parts[0])
                )

                cx = float(parts[1])
                cy = float(parts[2])
                w = float(parts[3])
                h = float(parts[4])

            except ValueError as exc:
                note_swallowed("analyze_gt_iou.bad_annotation", exc)
                continue


            if cls != cracked_id:
                continue


            x1 = (
                cx - w / 2
            ) * img_w

            y1 = (
                cy - h / 2
            ) * img_h

            x2 = (
                cx + w / 2
            ) * img_w

            y2 = (
                cy + h / 2
            ) * img_h


            boxes.append([
                float(x1),
                float(y1),
                float(x2),
                float(y2)
            ])


    return boxes


# ============================================================
# 10. GT 尺寸区间
# ============================================================

SIZE_ORDER = [
    "<0.1%",
    "0.1%-0.5%",
    "0.5%-2%",
    "2%-5%",
    ">=5%"
]


def get_size_bin(
    area_frac
):

    if area_frac < 0.001:

        return "<0.1%"

    elif area_frac < 0.005:

        return "0.1%-0.5%"

    elif area_frac < 0.02:

        return "0.5%-2%"

    elif area_frac < 0.05:

        return "2%-5%"

    else:

        return ">=5%"


# ============================================================
# 11. 一对一匹配
#
# 关键：
# 一个 GT 只能匹配一个预测框
# 一个预测框只能匹配一个 GT
#
# 采用全局 IoU 从高到低贪心匹配。
# ============================================================

def one_to_one_match(
    gt_boxes,
    predictions,
    threshold=0.50
):

    num_gt = len(gt_boxes)

    num_pred = len(predictions)


    # 没有 GT
    if num_gt == 0:

        return []


    # 没有预测
    if num_pred == 0:

        return [
            {
                "matched": False,
                "best_iou": 0.0,
                "confidence": 0.0,
                "pred_index": -1
            }
            for _ in range(num_gt)
        ]


    # --------------------------------------------------------
    # IoU 矩阵
    # --------------------------------------------------------

    pairs = []


    for gi, gt in enumerate(
        gt_boxes
    ):

        for pi, pred in enumerate(
            predictions
        ):

            iou = box_iou(
                gt,
                pred["box"]
            )

            if iou > 0:

                pairs.append(
                    (
                        float(iou),
                        gi,
                        pi
                    )
                )


    # 没有任何重叠
    if len(pairs) == 0:

        return [
            {
                "matched": False,
                "best_iou": 0.0,
                "confidence": 0.0,
                "pred_index": -1
            }
            for _ in range(num_gt)
        ]


    # --------------------------------------------------------
    # IoU 从高到低
    # --------------------------------------------------------

    pairs.sort(
        key=lambda x: x[0],
        reverse=True
    )


    used_gt = set()
    used_pred = set()

    matches = [
        {
            "matched": False,
            "best_iou": 0.0,
            "confidence": 0.0,
            "pred_index": -1
        }
        for _ in range(num_gt)
    ]


    # --------------------------------------------------------
    # 全局贪心一对一匹配
    # --------------------------------------------------------

    for iou, gi, pi in pairs:

        # 这个 GT 已经匹配
        if gi in used_gt:
            continue

        # 这个预测框已经匹配
        if pi in used_pred:
            continue

        # IoU 达标才建立最终匹配
        if iou < threshold:
            continue


        used_gt.add(gi)
        used_pred.add(pi)


        matches[gi] = {

            "matched": True,

            "best_iou":
                float(iou),

            "confidence":
                float(
                    predictions[pi]["conf"]
                ),

            "pred_index":
                int(pi)

        }


    # --------------------------------------------------------
    # 对没有匹配上的 GT：
    # 额外记录它的“理论最高 IoU”
    #
    # 这个值用于区分：
    # 真正没有预测
    # VS
    # 有预测但 IoU 不够
    # --------------------------------------------------------

    for gi in range(num_gt):

        if matches[gi]["matched"]:
            continue


        best_iou = 0.0

        best_conf = 0.0

        best_index = -1


        for pi, pred in enumerate(
            predictions
        ):

            iou = box_iou(
                gt_boxes[gi],
                pred["box"]
            )


            if iou > best_iou:

                best_iou = iou

                best_conf = (
                    pred["conf"]
                )

                best_index = pi


        matches[gi]["best_iou"] = float(
            best_iou
        )

        matches[gi]["confidence"] = float(
            best_conf
        )

        matches[gi]["pred_index"] = int(
            best_index
        )


    return matches


# ============================================================
# 12. 单图片推理
#
# 注意：
# 不使用 half=True，所以不会再出现大量 half deprecated warning。
# batch=1，保证 6GB RTX 3060 能运行。
# ============================================================

def infer_one_image(
    model,
    image_path,
    imgsz
):

    results = model.predict(

        source=image_path,

        imgsz=imgsz,

        conf=PRED_CONF,

        iou=0.7,

        device=DEVICE,

        batch=1,

        verbose=False,

        save=False,

        max_det=100
    )


    result = results[0]

    predictions = []


    if (
        result.boxes is not None
        and len(result.boxes) > 0
    ):

        xyxy = (
            result.boxes.xyxy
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

        confidences = (
            result.boxes.conf
            .detach()
            .cpu()
            .numpy()
        )


        for box, cls, conf in zip(
            xyxy,
            classes,
            confidences
        ):

            if cls != cracked_id:
                continue


            predictions.append({

                "box": [
                    float(box[0]),
                    float(box[1]),
                    float(box[2]),
                    float(box[3])
                ],

                "conf":
                    float(conf)

            })


    # --------------------------------------------------------
    # 释放 Ultralytics Results
    # --------------------------------------------------------

    del result
    del results

    return predictions


# ============================================================
# 13. Exp3 推理
# ============================================================

print()
print("=" * 70)
print("加载 Exp3")
print("=" * 70)

model3 = YOLO(
    str(EXP3_MODEL)
)

print(
    "Exp3 names =",
    model3.names
)


print()
print("=" * 70)
print("开始 Exp3 推理：640")
print("=" * 70)


predictions3 = []


for i, image_path in enumerate(
    IMAGE_PATHS,
    start=1
):

    predictions3.append(
        infer_one_image(
            model3,
            image_path,
            EXP3_IMGSZ
        )
    )


    if (
        i % 25 == 0
        or i == len(IMAGE_PATHS)
    ):

        print(
            f"Exp3: "
            f"{i}/{len(IMAGE_PATHS)}"
        )


print()
print(
    "Exp3 推理完成"
)


# ============================================================
# 14. 释放 Exp3 GPU
# ============================================================

del model3

gc.collect()


if torch.cuda.is_available():

    torch.cuda.empty_cache()

    torch.cuda.ipc_collect()

    torch.cuda.synchronize()


print(
    "Exp3 显存已释放"
)


# ============================================================
# 15. Exp6 推理
# ============================================================

print()
print("=" * 70)
print("加载 Exp6")
print("=" * 70)

model6 = YOLO(
    str(EXP6_MODEL)
)

print(
    "Exp6 names =",
    model6.names
)


print()
print("=" * 70)
print("开始 Exp6 推理：1280")
print("=" * 70)


predictions6 = []


for i, image_path in enumerate(
    IMAGE_PATHS,
    start=1
):

    predictions6.append(
        infer_one_image(
            model6,
            image_path,
            EXP6_IMGSZ
        )
    )


    if (
        i % 25 == 0
        or i == len(IMAGE_PATHS)
    ):

        print(
            f"Exp6: "
            f"{i}/{len(IMAGE_PATHS)}"
        )


print()
print(
    "Exp6 推理完成"
)


# ============================================================
# 16. 释放 Exp6
# ============================================================

del model6

gc.collect()


if torch.cuda.is_available():

    torch.cuda.empty_cache()

    torch.cuda.ipc_collect()

    torch.cuda.synchronize()


print(
    "Exp6 显存已释放"
)


# ============================================================
# 17. 真正 GT-level 分析
# ============================================================

print()
print("=" * 70)
print("开始 GT-level 一对一匹配")
print("=" * 70)


rows = []


for image_index, (
    csv_row,
    preds3,
    preds6
) in enumerate(
    zip(
        df.itertuples(
            index=False
        ),
        predictions3,
        predictions6
    ),
    start=1
):

    image_path = Path(
        csv_row.image
    )


    if not image_path.exists():

        print(
            "图片不存在：",
            image_path
        )

        continue


    # --------------------------------------------------------
    # 图片尺寸
    # --------------------------------------------------------

    with Image.open(
        image_path
    ) as im:

        img_w, img_h = im.size


    # --------------------------------------------------------
    # GT
    # --------------------------------------------------------

    label_path = label_from_image(
        image_path
    )

    gt_boxes = read_gt(
        label_path,
        img_w,
        img_h
    )


    # --------------------------------------------------------
    # Exp3 一对一
    # --------------------------------------------------------

    matches3 = one_to_one_match(
        gt_boxes,
        preds3,
        threshold=IOU_THRESHOLD
    )


    # --------------------------------------------------------
    # Exp6 一对一
    # --------------------------------------------------------

    matches6 = one_to_one_match(
        gt_boxes,
        preds6,
        threshold=IOU_THRESHOLD
    )


    # --------------------------------------------------------
    # 每一个 GT
    # --------------------------------------------------------

    for gt_index, gt in enumerate(
        gt_boxes
    ):

        match3 = matches3[
            gt_index
        ]

        match6 = matches6[
            gt_index
        ]


        # GT 尺寸
        gt_w = (
            gt[2] - gt[0]
        )

        gt_h = (
            gt[3] - gt[1]
        )

        gt_area = (
            gt_w
            *
            gt_h
        )

        area_frac = (
            gt_area
            /
            (img_w * img_h)
        )


        size_bin = get_size_bin(
            area_frac
        )


        # ----------------------------------------------------
        # hit
        # ----------------------------------------------------

        hit3 = bool(
            match3["matched"]
        )

        hit6 = bool(
            match6["matched"]
        )


        # ----------------------------------------------------
        # GT-level 分类
        # ----------------------------------------------------

        if not hit3 and hit6:

            group = (
                "recovered_by_exp6"
            )

        elif hit3 and not hit6:

            group = (
                "lost_by_exp6"
            )

        elif hit3 and hit6:

            group = (
                "both_found"
            )

        else:

            group = (
                "missed_by_both"
            )


        # ----------------------------------------------------
        # 是否是真正“有预测但 IoU 不足”
        # ----------------------------------------------------

        exp3_has_candidate = (
            match3["pred_index"] >= 0
        )

        exp6_has_candidate = (
            match6["pred_index"] >= 0
        )


        rows.append({

            "image":
                str(image_path),

            "image_category":
                csv_row.category,

            "gt_index":
                gt_index,

            "gt_w_px":
                gt_w,

            "gt_h_px":
                gt_h,

            "gt_area_frac":
                area_frac,

            "size_bin":
                size_bin,

            "exp3_best_iou":
                match3["best_iou"],

            "exp6_best_iou":
                match6["best_iou"],

            "exp3_best_conf":
                match3["confidence"],

            "exp6_best_conf":
                match6["confidence"],

            "exp3_candidate":
                exp3_has_candidate,

            "exp6_candidate":
                exp6_has_candidate,

            "exp3_hit":
                hit3,

            "exp6_hit":
                hit6,

            "gt_group":
                group

        })


    if (
        image_index % 50 == 0
        or image_index == len(df)
    ):

        print(
            f"GT 分析："
            f"{image_index}/{len(df)}"
        )


# ============================================================
# 18. DataFrame
# ============================================================

result_df = pd.DataFrame(
    rows
)


if len(result_df) == 0:

    raise RuntimeError(
        "没有得到 GT-level 结果。"
    )


# ============================================================
# 19. 保存完整数据
# ============================================================

result_path = (
    OUT_DIR
    /
    "per_gt_one_to_one_exp3_exp6.csv"
)

result_df.to_csv(
    result_path,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 20. 总体 GT-level
# ============================================================

print()
print("=" * 70)
print("最终 GT-level 一对一结果")
print("=" * 70)


group_order = [
    "both_found",
    "recovered_by_exp6",
    "lost_by_exp6",
    "missed_by_both"
]


group_counts = (
    result_df["gt_group"]
    .value_counts()
    .reindex(
        group_order,
        fill_value=0
    )
)


total_gt = len(
    result_df
)


print()

for group in group_order:

    count = int(
        group_counts[group]
    )

    pct = (
        count
        /
        total_gt
        *
        100
    )

    print(
        f"{group:22s}"
        f"{count:5d}"
        f"  "
        f"{pct:7.2f}%"
    )


print()
print(
    "GT 总数：",
    total_gt
)


# ============================================================
# 21. 两个模型总体 Recall
# ============================================================

exp3_recall = (
    result_df["exp3_hit"]
    .mean()
)

exp6_recall = (
    result_df["exp6_hit"]
    .mean()
)


print()
print("=" * 70)
print("总体 GT-level Recall")
print("=" * 70)

print(
    f"Exp3 Recall = "
    f"{exp3_recall * 100:.2f}%"
)

print(
    f"Exp6 Recall = "
    f"{exp6_recall * 100:.2f}%"
)

print(
    f"Exp6 - Exp3 = "
    f"{(exp6_recall - exp3_recall) * 100:.2f}"
    " 个百分点"
)


# ============================================================
# 22. 按 GT 尺寸 Recall
# ============================================================

print()
print("=" * 70)
print("不同 GT 尺寸下 Exp3 / Exp6 Recall")
print("=" * 70)


size_rows = []


for size in SIZE_ORDER:

    sub = result_df[
        result_df["size_bin"]
        == size
    ]


    if len(sub) == 0:
        continue


    r3 = (
        sub["exp3_hit"]
        .mean()
    )

    r6 = (
        sub["exp6_hit"]
        .mean()
    )


    size_rows.append({

        "size_bin":
            size,

        "GT_count":
            len(sub),

        "Exp3_Recall":
            r3,

        "Exp6_Recall":
            r6,

        "Delta_Exp6_minus_Exp3":
            r6 - r3,

        "Exp3_Recall_percent":
            r3 * 100,

        "Exp6_Recall_percent":
            r6 * 100,

        "Delta_percentage_points":
            (r6 - r3) * 100

    })


size_df = pd.DataFrame(
    size_rows
)


print(
    size_df[
        [
            "size_bin",
            "GT_count",
            "Exp3_Recall_percent",
            "Exp6_Recall_percent",
            "Delta_percentage_points"
        ]
    ]
    .to_string(
        index=False
    )
)


size_df.to_csv(
    OUT_DIR
    /
    "recall_by_gt_size_one_to_one.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 23. 四组 × 尺寸
# ============================================================

print()
print("=" * 70)
print("GT-level 四组 × 尺寸")
print("=" * 70)


size_cross = pd.crosstab(
    result_df["gt_group"],
    result_df["size_bin"]
)


for size in SIZE_ORDER:

    if size not in size_cross.columns:

        size_cross[size] = 0


size_cross = size_cross[
    SIZE_ORDER
]


print(
    size_cross
)


size_cross.to_csv(
    OUT_DIR
    /
    "group_by_size_one_to_one.csv",
    encoding="utf-8-sig"
)


# ============================================================
# 24. 真正 recovered
# ============================================================

recovered = result_df[
    result_df["gt_group"]
    ==
    "recovered_by_exp6"
].copy()


print()
print("=" * 70)
print("真正 recovered_by_exp6")
print("=" * 70)


print(
    "数量：",
    len(recovered)
)


if len(recovered) > 0:

    print()

    print(
        recovered["size_bin"]
        .value_counts()
        .reindex(
            SIZE_ORDER,
            fill_value=0
        )
    )

    print()

    small_recovered = recovered[
        recovered["gt_area_frac"]
        < 0.005
    ]

    print(
        "<0.5% 数量：",
        len(small_recovered)
    )

    print(
        "<0.5% 比例：",
        f"{len(small_recovered) / len(recovered) * 100:.2f}%"
    )

    print()

    print(
        "平均面积比例：",
        f"{recovered['gt_area_frac'].mean():.6f}"
    )

    print(
        "中位面积比例：",
        f"{recovered['gt_area_frac'].median():.6f}"
    )


# ============================================================
# 25. 真正 lost
# ============================================================

lost = result_df[
    result_df["gt_group"]
    ==
    "lost_by_exp6"
].copy()


print()
print("=" * 70)
print("真正 lost_by_exp6")
print("=" * 70)


print(
    "数量：",
    len(lost)
)


if len(lost) > 0:

    print()

    print(
        lost["size_bin"]
        .value_counts()
        .reindex(
            SIZE_ORDER,
            fill_value=0
        )
    )

    print()

    small_lost = lost[
        lost["gt_area_frac"]
        < 0.005
    ]

    print(
        "<0.5% 数量：",
        len(small_lost)
    )

    print(
        "<0.5% 比例：",
        f"{len(small_lost) / len(lost) * 100:.2f}%"
    )


# ============================================================
# 26. missed_by_both
# ============================================================

missed = result_df[
    result_df["gt_group"]
    ==
    "missed_by_both"
].copy()


print()
print("=" * 70)
print("真正 missed_by_both")
print("=" * 70)


print(
    "数量：",
    len(missed)
)


if len(missed) > 0:

    print()

    print(
        missed["size_bin"]
        .value_counts()
        .reindex(
            SIZE_ORDER,
            fill_value=0
        )
    )


# ============================================================
# 27. Localization Failure
#
# 两个模型都有候选预测，
# 但是都没有达到 IoU 0.5
# ============================================================

localization_failure = result_df[
    (result_df["gt_group"] == "missed_by_both")
    &
    (result_df["exp3_candidate"] == True)
    &
    (result_df["exp6_candidate"] == True)
].copy()


print()
print("=" * 70)
print("Localization Failure")
print("=" * 70)


print(
    "两个模型都有候选预测，"
    "但都未达到 IoU >= 0.5：",
    len(localization_failure)
)


if len(missed) > 0:

    print(
        "占 missed_by_both：",
        f"{len(localization_failure) / len(missed) * 100:.2f}%"
    )


# ============================================================
# 28. 真正的“完全没有候选预测”
# ============================================================

no_candidate_both = result_df[
    (result_df["gt_group"] == "missed_by_both")
    &
    (result_df["exp3_candidate"] == False)
    &
    (result_df["exp6_candidate"] == False)
].copy()


print()
print("=" * 70)
print("真正没有候选预测")
print("=" * 70)


print(
    "Exp3 和 Exp6 都没有任何 cracked 候选框：",
    len(no_candidate_both)
)


if len(missed) > 0:

    print(
        "占 missed_by_both：",
        f"{len(no_candidate_both) / len(missed) * 100:.2f}%"
    )


# ============================================================
# 29. missed 的四种情况
# ============================================================

missed_types = {

    "两个模型都有候选":
        (
            (result_df["gt_group"] == "missed_by_both")
            &
            (result_df["exp3_candidate"] == True)
            &
            (result_df["exp6_candidate"] == True)
        ).sum(),

    "只有 Exp3 有候选":
        (
            (result_df["gt_group"] == "missed_by_both")
            &
            (result_df["exp3_candidate"] == True)
            &
            (result_df["exp6_candidate"] == False)
        ).sum(),

    "只有 Exp6 有候选":
        (
            (result_df["gt_group"] == "missed_by_both")
            &
            (result_df["exp3_candidate"] == False)
            &
            (result_df["exp6_candidate"] == True)
        ).sum(),

    "两个模型都无候选":
        (
            (result_df["gt_group"] == "missed_by_both")
            &
            (result_df["exp3_candidate"] == False)
            &
            (result_df["exp6_candidate"] == False)
        ).sum()

}


print()
print("=" * 70)
print("missed_by_both 内部结构")
print("=" * 70)


for k, v in missed_types.items():

    print(
        f"{k:25s}: {v}"
    )


# ============================================================
# 30. confidence 分布
# ============================================================

print()
print("=" * 70)
print("Recovered / Lost 的置信度")
print("=" * 70)


if len(recovered) > 0:

    print()

    print(
        "Recovered："
    )

    print(
        "Exp3 最佳候选平均 conf =",
        f"{recovered['exp3_best_conf'].mean():.4f}"
    )

    print(
        "Exp6 匹配框平均 conf =",
        f"{recovered['exp6_best_conf'].mean():.4f}"
    )


if len(lost) > 0:

    print()

    print(
        "Lost："
    )

    print(
        "Exp3 匹配框平均 conf =",
        f"{lost['exp3_best_conf'].mean():.4f}"
    )

    print(
        "Exp6 最佳候选平均 conf =",
        f"{lost['exp6_best_conf'].mean():.4f}"
    )


# ============================================================
# 31. IoU 差异
# ============================================================

print()
print("=" * 70)
print("IoU 差异")
print("=" * 70)


print()

print(
    "全体 GT："
)

print(
    "Exp3 平均最佳 IoU =",
    f"{result_df['exp3_best_iou'].mean():.4f}"
)

print(
    "Exp6 平均最佳 IoU =",
    f"{result_df['exp6_best_iou'].mean():.4f}"
)


if len(recovered) > 0:

    print()

    print(
        "Recovered GT："
    )

    print(
        "Exp3 平均最佳 IoU =",
        f"{recovered['exp3_best_iou'].mean():.4f}"
    )

    print(
        "Exp6 平均最佳 IoU =",
        f"{recovered['exp6_best_iou'].mean():.4f}"
    )


if len(lost) > 0:

    print()

    print(
        "Lost GT："
    )

    print(
        "Exp3 平均最佳 IoU =",
        f"{lost['exp3_best_iou'].mean():.4f}"
    )

    print(
        "Exp6 平均最佳 IoU =",
        f"{lost['exp6_best_iou'].mean():.4f}"
    )


# ============================================================
# 32. 输出 recovered / lost 明细
# ============================================================

if len(recovered) > 0:

    recovered.to_csv(
        OUT_DIR
        /
        "recovered_GT_one_to_one.csv",
        index=False,
        encoding="utf-8-sig"
    )


if len(lost) > 0:

    lost.to_csv(
        OUT_DIR
        /
        "lost_GT_one_to_one.csv",
        index=False,
        encoding="utf-8-sig"
    )


if len(missed) > 0:

    missed.to_csv(
        OUT_DIR
        /
        "missed_GT_one_to_one.csv",
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 33. 完成
# ============================================================

print()
print("=" * 70)
print("分析完成")
print("=" * 70)

print()

print(
    "完整 GT-level 数据："
)

print(
    result_path
)

print()

print(
    "尺寸 Recall："
)

print(
    OUT_DIR
    /
    "recall_by_gt_size_one_to_one.csv"
)

print()

print(
    "GT 组 × 尺寸："
)

print(
    OUT_DIR
    /
    "group_by_size_one_to_one.csv"
)

print()

print(
    "Recovered GT："
)

print(
    OUT_DIR
    /
    "recovered_GT_one_to_one.csv"
)

print()

print(
    "Lost GT："
)

print(
    OUT_DIR
    /
    "lost_GT_one_to_one.csv"
)

print()

print(
    "Missed GT："
)

print(
    OUT_DIR
    /
    "missed_GT_one_to_one.csv"
)

print()

print(
    "一对一匹配完成。"
)