# -*- coding: utf-8 -*-
from _errors import note_swallowed

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from ultralytics import YOLO


# ============================================================================
# 1. 基础配置
# ============================================================================

PROJECT_ROOT = Path(
    str(Path(__file__).resolve().parent.parent)
)

DATASET_ROOT = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "v1_clean"
)

SPLITS = [
    "test",
    "valid",
    "train",
]

IMAGE_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
]

HARDCASE_CSV = (
    PROJECT_ROOT
    / "analysis_exp10_hardcase_composition"
    / "hardcase_image_class_counts.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "analysis_exp10_hardcase_cooccurrence"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================================
# 2. 推理参数
# ============================================================================

CONF = 0.25
IOU = 0.50
IMGSZ = 640
DEVICE = 0


CLASS_NAMES = {
    0: "bird_drop",
    1: "cracked",
    2: "dusty",
    3: "panel",
}

CRACKED_ID = 1


# ============================================================================
# 3. 查找模型
# ============================================================================

def find_exp3_model():

    candidates = [
        PROJECT_ROOT
        / "runs"
        / "detect"
        / "runs"
        / "yolov8s_exp3_capacity-2"
        / "weights"
        / "best.pt",

        PROJECT_ROOT
        / "runs"
        / "detect"
        / "runs"
        / "yolov8s_exp3_capacity"
        / "weights"
        / "best.pt",
    ]

    for path in candidates:

        if path.exists():
            return path

    found = []

    for path in PROJECT_ROOT.rglob("best.pt"):

        if "exp3" in str(path).lower():
            found.append(path)

    if found:

        found.sort(
            key=lambda x: x.stat().st_mtime,
            reverse=True
        )

        return found[0]

    return None


def find_exp10_model():

    found = []

    for path in PROJECT_ROOT.rglob("best.pt"):

        if "exp10" in str(path).lower():
            found.append(path)

    if found:

        found.sort(
            key=lambda x: x.stat().st_mtime,
            reverse=True
        )

        return found[0]

    return None


EXP3_MODEL = find_exp3_model()
EXP10_MODEL = find_exp10_model()


# ============================================================================
# 4. 文件名处理
# ============================================================================

def normalize_image_name(value):

    if pd.isna(value):
        return ""

    value = str(value)
    value = value.strip()
    value = value.strip('"')
    value = value.strip("'")
    value = value.replace("/", "\\")

    return Path(value).name


def find_image_and_label(image_name):
    """
    在 test / valid / train 中寻找对应图片和 label。

    返回：
        image_path
        label_path
        split_name
    """

    image_name = normalize_image_name(
        image_name
    )

    if not image_name:
        return None, None, None

    stem = Path(image_name).stem

    # ------------------------------------------------------------------------
    # 标准 YOLO 目录
    # ------------------------------------------------------------------------

    for split in SPLITS:

        images_dir = (
            DATASET_ROOT
            / split
            / "images"
        )

        labels_dir = (
            DATASET_ROOT
            / split
            / "labels"
        )

        if not images_dir.exists():
            continue

        # 精确文件名
        direct = (
            images_dir
            / image_name
        )

        if direct.exists():

            label_path = (
                labels_dir
                / f"{direct.stem}.txt"
            )

            return (
                direct,
                label_path
                if label_path.exists()
                else None,
                split
            )

        # 扩展名兼容
        for ext in IMAGE_EXTENSIONS:

            candidate = (
                images_dir
                / f"{stem}{ext}"
            )

            if candidate.exists():

                label_path = (
                    labels_dir
                    / f"{candidate.stem}.txt"
                )

                return (
                    candidate,
                    label_path
                    if label_path.exists()
                    else None,
                    split
                )

        # 递归精确寻找
        try:

            matches = list(
                images_dir.rglob(
                    image_name
                )
            )

        except Exception as exc:
            note_swallowed("exp10_cooccurrence.no_match", exc)
            matches = []

        if matches:

            candidate = matches[0]

            label_path = (
                labels_dir
                / f"{candidate.stem}.txt"
            )

            return (
                candidate,
                label_path
                if label_path.exists()
                else None,
                split
            )

    # ------------------------------------------------------------------------
    # 整个数据集兜底搜索
    # ------------------------------------------------------------------------

    try:

        all_matches = []

        for ext in IMAGE_EXTENSIONS:

            all_matches.extend(
                DATASET_ROOT.rglob(
                    f"{stem}{ext}"
                )
            )

        exact_matches = [
            p
            for p in all_matches
            if p.name.lower()
            == image_name.lower()
        ]

        if exact_matches:

            image_path = exact_matches[0]

            split_name = None

            for split in SPLITS:

                parts = [
                    x.lower()
                    for x in image_path.parts
                ]

                if split.lower() in parts:

                    split_name = split
                    break

            label_path = None

            for parent in image_path.parents:

                if parent.name.lower() == "images":

                    possible_label = (
                        parent.parent
                        / "labels"
                        / f"{image_path.stem}.txt"
                    )

                    if possible_label.exists():
                        label_path = possible_label

                    break

            return (
                image_path,
                label_path,
                split_name
            )

    except Exception as exc:
        note_swallowed("exp10_cooccurrence.label_lookup", exc)
        pass

    return None, None, None


# ============================================================================
# 5. YOLO Label
# ============================================================================

def read_yolo_label(label_path):

    result = []

    if label_path is None:
        return result

    if not label_path.exists():
        return result

    with open(
        label_path,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            parts = line.strip().split()

            if len(parts) < 5:
                continue

            try:

                result.append({
                    "class_id":
                        int(float(parts[0])),

                    "xc":
                        float(parts[1]),

                    "yc":
                        float(parts[2]),

                    "w":
                        float(parts[3]),

                    "h":
                        float(parts[4]),
                })

            except ValueError as exc:
                note_swallowed("exp10_cooccurrence.bad_label_row", exc)
                continue

    return result


def yolo_to_xyxy(
    items,
    img_w,
    img_h
):

    boxes = []

    for item in items:

        xc = item["xc"] * img_w
        yc = item["yc"] * img_h
        w = item["w"] * img_w
        h = item["h"] * img_h

        boxes.append({

            "class_id":
                item["class_id"],

            "xyxy":
                np.array(
                    [
                        xc - w / 2,
                        yc - h / 2,
                        xc + w / 2,
                        yc + h / 2,
                    ],
                    dtype=np.float32
                ),
        })

    return boxes


# ============================================================================
# 6. IoU + 一对一匹配
# ============================================================================

def box_iou(box_a, box_b):

    x1 = max(
        float(box_a[0]),
        float(box_b[0])
    )

    y1 = max(
        float(box_a[1]),
        float(box_b[1])
    )

    x2 = min(
        float(box_a[2]),
        float(box_b[2])
    )

    y2 = min(
        float(box_a[3]),
        float(box_b[3])
    )

    width = max(
        0.0,
        x2 - x1
    )

    height = max(
        0.0,
        y2 - y1
    )

    intersection = (
        width * height
    )

    area_a = (
        max(
            0.0,
            float(box_a[2] - box_a[0])
        )
        *
        max(
            0.0,
            float(box_a[3] - box_a[1])
        )
    )

    area_b = (
        max(
            0.0,
            float(box_b[2] - box_b[0])
        )
        *
        max(
            0.0,
            float(box_b[3] - box_b[1])
        )
    )

    union = (
        area_a
        + area_b
        - intersection
    )

    if union <= 0:
        return 0.0

    return intersection / union


def match_predictions(
    gt_boxes,
    pred_boxes,
    iou_threshold
):

    pairs = []

    for gi, gt in enumerate(gt_boxes):

        for pi, pred in enumerate(pred_boxes):

            iou = box_iou(
                gt["xyxy"],
                pred["xyxy"]
            )

            if iou >= iou_threshold:

                pairs.append(
                    (
                        iou,
                        gi,
                        pi
                    )
                )

    pairs.sort(
        key=lambda x: x[0],
        reverse=True
    )

    used_gt = set()
    used_pred = set()

    matches = []

    for _ in gt_boxes:

        matches.append({
            "matched": False,
            "pred_class_id": None,
            "iou": 0.0,
        })

    for iou, gi, pi in pairs:

        if gi in used_gt:
            continue

        if pi in used_pred:
            continue

        used_gt.add(gi)
        used_pred.add(pi)

        matches[gi] = {

            "matched": True,

            "pred_class_id":
                pred_boxes[pi]["class_id"],

            "iou":
                float(iou),
        }

    unmatched_predictions = []

    for pi in range(
        len(pred_boxes)
    ):

        if pi not in used_pred:

            unmatched_predictions.append(
                pi
            )

    return (
        matches,
        unmatched_predictions
    )


# ============================================================================
# 7. 单图模型评估
# ============================================================================

def evaluate_image(
    model,
    image_path,
    label_path
):

    results = model.predict(
        source=str(image_path),
        conf=CONF,
        iou=IOU,
        imgsz=IMGSZ,
        device=DEVICE,
        verbose=False,
    )

    result = results[0]

    img_h, img_w = result.orig_shape

    gt_items = read_yolo_label(
        label_path
    )

    gt_boxes = yolo_to_xyxy(
        gt_items,
        img_w,
        img_h
    )

    pred_boxes = []

    if (
        result.boxes is not None
        and len(result.boxes) > 0
    ):

        xyxy = (
            result.boxes.xyxy
            .cpu()
            .numpy()
        )

        cls = (
            result.boxes.cls
            .cpu()
            .numpy()
            .astype(int)
        )

        confs = (
            result.boxes.conf
            .cpu()
            .numpy()
        )

        for i in range(
            len(cls)
        ):

            pred_boxes.append({

                "class_id":
                    int(cls[i]),

                "xyxy":
                    xyxy[i].astype(
                        np.float32
                    ),

                "conf":
                    float(confs[i]),
            })

    matches, unmatched = (
        match_predictions(
            gt_boxes,
            pred_boxes,
            IOU
        )
    )

    cracked_gt = 0
    cracked_correct = 0
    cracked_confusion = 0
    cracked_missed = 0

    confusion_classes = []

    all_correct = 0
    all_confusion = 0
    all_missed = 0

    for gt, match in zip(
        gt_boxes,
        matches
    ):

        gt_class = gt["class_id"]

        if gt_class == CRACKED_ID:

            cracked_gt += 1

        if not match["matched"]:

            all_missed += 1

            if gt_class == CRACKED_ID:

                cracked_missed += 1

            continue

        pred_class = (
            match["pred_class_id"]
        )

        if pred_class == gt_class:

            all_correct += 1

            if gt_class == CRACKED_ID:

                cracked_correct += 1

        else:

            all_confusion += 1

            if gt_class == CRACKED_ID:

                cracked_confusion += 1

                confusion_classes.append(
                    CLASS_NAMES.get(
                        pred_class,
                        str(pred_class)
                    )
                )

    fp_by_class = {
        "bird_drop": 0,
        "cracked": 0,
        "dusty": 0,
        "panel": 0,
    }

    cracked_fp = 0

    for pi in unmatched:

        pred_class = (
            pred_boxes[pi]["class_id"]
        )

        class_name = CLASS_NAMES.get(
            pred_class,
            str(pred_class)
        )

        if class_name in fp_by_class:

            fp_by_class[class_name] += 1

        if pred_class == CRACKED_ID:

            cracked_fp += 1

    return {

        "cracked_gt":
            cracked_gt,

        "cracked_correct":
            cracked_correct,

        "cracked_confusion":
            cracked_confusion,

        "cracked_missed":
            cracked_missed,

        "cracked_image_found":
            int(
                cracked_correct > 0
            ),

        "all_correct":
            all_correct,

        "all_confusion":
            all_confusion,

        "all_missed":
            all_missed,

        "all_gt_count":
            len(gt_boxes),

        "fp_count":
            len(unmatched),

        "cracked_fp":
            cracked_fp,

        "confusion_pred_classes":
            confusion_classes,

        "pred_bird_drop_fp":
            fp_by_class["bird_drop"],

        "pred_cracked_fp":
            fp_by_class["cracked"],

        "pred_dusty_fp":
            fp_by_class["dusty"],

        "pred_panel_fp":
            fp_by_class["panel"],
    }


# ============================================================================
# 8. 读取 Hard-case CSV
# ============================================================================

print("=" * 80)
print("Exp10 Hard-case 类别共现 + Exp3/Exp10 检测表现分析")
print("=" * 80)
print()

if not HARDCASE_CSV.exists():

    print("错误：找不到 Hard-case CSV：")
    print(HARDCASE_CSV)

    sys.exit(1)

df_hard = pd.read_csv(
    HARDCASE_CSV,
    encoding="utf-8-sig"
)

print("Hard-case CSV：")
print(HARDCASE_CSV)
print()

print(
    "CSV 行数：",
    len(df_hard)
)

print()

required = [
    "image",
    "bird_drop",
    "cracked",
    "dusty",
    "panel",
]

missing = [
    x
    for x in required
    if x not in df_hard.columns
]

if missing:

    print(
        "错误：CSV 缺少列：",
        missing
    )

    sys.exit(1)


# ============================================================================
# 9. 定位图片
# ============================================================================

records = []
not_found = []

for _, row in df_hard.iterrows():

    image_name = normalize_image_name(
        row["image"]
    )

    (
        image_path,
        label_path,
        split_name
    ) = find_image_and_label(
        image_name
    )

    if image_path is None:

        not_found.append(
            image_name
        )

        continue

    bird_drop = int(
        float(row["bird_drop"])
    )

    cracked = int(
        float(row["cracked"])
    )

    dusty = int(
        float(row["dusty"])
    )

    panel = int(
        float(row["panel"])
    )

    if (
        cracked > 0
        and dusty == 0
        and panel == 0
    ):

        group = "cracked_only"

    elif (
        cracked > 0
        and dusty == 0
        and panel > 0
    ):

        group = "cracked_panel"

    elif (
        cracked > 0
        and dusty > 0
        and panel == 0
    ):

        group = "cracked_dusty"

    elif (
        cracked > 0
        and dusty > 0
        and panel > 0
    ):

        group = "cracked_dusty_panel"

    else:

        group = "other"

    records.append({

        "image_name":
            image_path.name,

        "image_path":
            str(image_path),

        "label_path":
            str(label_path)
            if label_path is not None
            else "",

        "split":
            split_name,

        "bird_drop_gt":
            bird_drop,

        "cracked_gt":
            cracked,

        "dusty_gt":
            dusty,

        "panel_gt":
            panel,

        "group":
            group,
    })


df = pd.DataFrame(
    records
)

print(
    "成功找到图片：",
    len(df)
)

if not_found:

    print(
        "CSV 中找不到的图片：",
        len(not_found)
    )

    for name in not_found[:20]:

        print(
            "  ",
            name
        )

print()

if len(df) == 0:

    print(
        "错误：没有找到任何 Hard-case 图片。"
    )

    print(
        "当前数据集根目录："
    )

    print(DATASET_ROOT)

    sys.exit(1)

print("图片来源 split：")

split_counts = (
    df["split"]
    .fillna("unknown")
    .value_counts()
)

for split, count in split_counts.items():

    print(
        f"  {split}: {count}"
    )

print()

missing_labels = df[
    df["label_path"] == ""
]

if len(missing_labels) > 0:

    print(
        "错误：以下图片没有对应 label："
    )

    print(
        missing_labels[
            ["image_name", "split"]
        ].to_string(
            index=False
        )
    )

    sys.exit(1)


# ============================================================================
# 10. 类别组合
# ============================================================================

print("=" * 80)
print("一、Hard-case 类别共现结构")
print("=" * 80)
print()

group_order = [
    "cracked_only",
    "cracked_panel",
    "cracked_dusty",
    "cracked_dusty_panel",
    "other",
]

for group in group_order:

    count = int(
        (
            df["group"] == group
        ).sum()
    )

    percent = (
        count / len(df) * 100
    )

    print(
        f"{group:24s}: "
        f"{count:3d} / {len(df):3d} "
        f"({percent:6.2f}%)"
    )

print()


# ============================================================================
# 11. 模型加载
# ============================================================================

if EXP3_MODEL is None:

    print(
        "错误：找不到 Exp3 best.pt"
    )

    sys.exit(1)

if EXP10_MODEL is None:

    print(
        "错误：找不到 Exp10 best.pt"
    )

    sys.exit(1)

print("=" * 80)
print("二、模型")
print("=" * 80)
print()

print(
    "Exp3 ：",
    EXP3_MODEL
)

print(
    "Exp10：",
    EXP10_MODEL
)

print()

print(
    "加载 Exp3..."
)

model_exp3 = YOLO(
    str(EXP3_MODEL)
)

print(
    "加载 Exp10..."
)

model_exp10 = YOLO(
    str(EXP10_MODEL)
)

print(
    "模型加载完成。"
)

print()


# ============================================================================
# 12. 缓存
# ============================================================================

CACHE_FILE = (
    OUTPUT_DIR
    / "predictions_cache.json"
)

cache = None

expected_images = set(
    df["image_name"].tolist()
)

if CACHE_FILE.exists():

    try:

        with open(
            CACHE_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            candidate = json.load(f)

        cached_images = set(
            candidate
            .get("results", {})
            .keys()
        )

        valid_cache = (

            candidate.get("conf")
            == CONF

            and candidate.get("iou")
            == IOU

            and candidate.get("imgsz")
            == IMGSZ

            and candidate.get("exp3_model")
            == str(EXP3_MODEL)

            and candidate.get("exp10_model")
            == str(EXP10_MODEL)

            and expected_images.issubset(
                cached_images
            )
        )

        if valid_cache:

            cache = candidate

            print(
                "发现有效预测缓存，"
                "跳过重新推理。"
            )

        else:

            print(
                "已有缓存与当前参数/图片不一致，"
                "重新推理。"
            )

    except Exception as e:

        print(
            "缓存读取失败，重新推理：",
            e
        )


# ============================================================================
# 13. 推理
# ============================================================================

if cache is None:

    cache = {

        "conf":
            CONF,

        "iou":
            IOU,

        "imgsz":
            IMGSZ,

        "device":
            DEVICE,

        "exp3_model":
            str(EXP3_MODEL),

        "exp10_model":
            str(EXP10_MODEL),

        "results":
            {},
    }

    total = len(df)

    for index, row in df.iterrows():

        image_name = row[
            "image_name"
        ]

        image_path = Path(
            row["image_path"]
        )

        label_path = Path(
            row["label_path"]
        )

        print(
            f"[{index + 1}/{total}] "
            f"{image_name}"
        )

        exp3_result = evaluate_image(
            model_exp3,
            image_path,
            label_path
        )

        exp10_result = evaluate_image(
            model_exp10,
            image_path,
            label_path
        )

        cache["results"][
            image_name
        ] = {

            "exp3":
                exp3_result,

            "exp10":
                exp10_result,
        }

    with open(
        CACHE_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            cache,
            f,
            ensure_ascii=False,
            indent=2
        )

    print()

    print(
        "预测缓存已保存："
    )

    print(
        CACHE_FILE
    )

    print()


# ============================================================================
# 14. 逐图明细
# ============================================================================

detail_rows = []

for _, row in df.iterrows():

    image_name = row[
        "image_name"
    ]

    pair = cache[
        "results"
    ][image_name]

    exp3 = pair["exp3"]
    exp10 = pair["exp10"]

    exp3_found = bool(
        exp3[
            "cracked_image_found"
        ]
    )

    exp10_found = bool(
        exp10[
            "cracked_image_found"
        ]
    )

    if (
        exp3_found
        and exp10_found
    ):

        image_change = (
            "both_found"
        )

    elif (
        not exp3_found
        and not exp10_found
    ):

        image_change = (
            "missed_by_both"
        )

    elif (
        exp3_found
        and not exp10_found
    ):

        image_change = (
            "lost_by_exp10"
        )

    else:

        image_change = (
            "recovered_by_exp10"
        )

    cracked_gt = int(
        row["cracked_gt"]
    )

    if cracked_gt > 0:

        exp3_recall = (
            exp3[
                "cracked_correct"
            ]
            / cracked_gt
        )

        exp10_recall = (
            exp10[
                "cracked_correct"
            ]
            / cracked_gt
        )

    else:

        exp3_recall = np.nan
        exp10_recall = np.nan

    detail_rows.append({

        "image_name":
            image_name,

        "split":
            row["split"],

        "group":
            row["group"],

        "cracked_gt":
            cracked_gt,

        "dusty_gt":
            int(row["dusty_gt"]),

        "panel_gt":
            int(row["panel_gt"]),

        "exp3_cracked_correct":
            exp3[
                "cracked_correct"
            ],

        "exp3_cracked_confusion":
            exp3[
                "cracked_confusion"
            ],

        "exp3_cracked_missed":
            exp3[
                "cracked_missed"
            ],

        "exp3_cracked_found_image":
            exp3[
                "cracked_image_found"
            ],

        "exp3_cracked_recall":
            exp3_recall,

        "exp3_cracked_fp":
            exp3[
                "cracked_fp"
            ],

        "exp3_all_fp":
            exp3[
                "fp_count"
            ],

        "exp3_confusion_classes":
            "|".join(
                exp3[
                    "confusion_pred_classes"
                ]
            ),

        "exp10_cracked_correct":
            exp10[
                "cracked_correct"
            ],

        "exp10_cracked_confusion":
            exp10[
                "cracked_confusion"
            ],

        "exp10_cracked_missed":
            exp10[
                "cracked_missed"
            ],

        "exp10_cracked_found_image":
            exp10[
                "cracked_image_found"
            ],

        "exp10_cracked_recall":
            exp10_recall,

        "exp10_cracked_fp":
            exp10[
                "cracked_fp"
            ],

        "exp10_all_fp":
            exp10[
                "fp_count"
            ],

        "exp10_confusion_classes":
            "|".join(
                exp10[
                    "confusion_pred_classes"
                ]
            ),

        "image_change":
            image_change,

        "recovered_by_exp10":
            int(
                image_change
                == "recovered_by_exp10"
            ),

        "lost_by_exp10":
            int(
                image_change
                == "lost_by_exp10"
            ),

        "both_found":
            int(
                image_change
                == "both_found"
            ),

        "missed_by_both":
            int(
                image_change
                == "missed_by_both"
            ),
    })


df_detail = pd.DataFrame(
    detail_rows
)


# ============================================================================
# 15. 保存逐图结果
# ============================================================================

DETAIL_CSV = (
    OUTPUT_DIR
    / "per_image_detail.csv"
)

df_detail.to_csv(
    DETAIL_CSV,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================================
# 16. 组别统计
# ============================================================================

summary_rows = []

for group in group_order:

    sub = df_detail[
        df_detail["group"] == group
    ]

    if len(sub) == 0:
        continue

    image_count = len(sub)

    image_percent = (
        image_count
        / len(df_detail)
        * 100
    )

    cracked_gt = int(
        sub["cracked_gt"].sum()
    )

    mean_cracked_gt = float(
        sub["cracked_gt"].mean()
    )

    median_cracked_gt = float(
        sub["cracked_gt"].median()
    )

    exp3_found_images = int(
        sub[
            "exp3_cracked_found_image"
        ].sum()
    )

    exp10_found_images = int(
        sub[
            "exp10_cracked_found_image"
        ].sum()
    )

    exp3_found_rate = (
        exp3_found_images
        / image_count
        * 100
    )

    exp10_found_rate = (
        exp10_found_images
        / image_count
        * 100
    )

    exp3_correct = int(
        sub[
            "exp3_cracked_correct"
        ].sum()
    )

    exp10_correct = int(
        sub[
            "exp10_cracked_correct"
        ].sum()
    )

    exp3_confusion = int(
        sub[
            "exp3_cracked_confusion"
        ].sum()
    )

    exp10_confusion = int(
        sub[
            "exp10_cracked_confusion"
        ].sum()
    )

    exp3_missed = int(
        sub[
            "exp3_cracked_missed"
        ].sum()
    )

    exp10_missed = int(
        sub[
            "exp10_cracked_missed"
        ].sum()
    )

    exp3_fp = int(
        sub[
            "exp3_cracked_fp"
        ].sum()
    )

    exp10_fp = int(
        sub[
            "exp10_cracked_fp"
        ].sum()
    )

    if cracked_gt > 0:

        exp3_recall = (
            exp3_correct
            / cracked_gt
            * 100
        )

        exp10_recall = (
            exp10_correct
            / cracked_gt
            * 100
        )

    else:

        exp3_recall = np.nan
        exp10_recall = np.nan

    recovered = int(
        sub[
            "recovered_by_exp10"
        ].sum()
    )

    lost = int(
        sub[
            "lost_by_exp10"
        ].sum()
    )

    both_found = int(
        sub[
            "both_found"
        ].sum()
    )

    missed_both = int(
        sub[
            "missed_by_both"
        ].sum()
    )

    summary_rows.append({

        "group":
            group,

        "image_count":
            image_count,

        "image_percent":
            round(
                image_percent,
                4
            ),

        "cracked_gt":
            cracked_gt,

        "mean_cracked_gt":
            round(
                mean_cracked_gt,
                4
            ),

        "median_cracked_gt":
            median_cracked_gt,

        "exp3_cracked_found_images":
            exp3_found_images,

        "exp3_cracked_found_rate_percent":
            round(
                exp3_found_rate,
                4
            ),

        "exp3_cracked_box_recall_percent":
            round(
                exp3_recall,
                4
            ),

        "exp3_cracked_confusion":
            exp3_confusion,

        "exp3_cracked_missed_gt":
            exp3_missed,

        "exp3_cracked_fp":
            exp3_fp,

        "exp10_cracked_found_images":
            exp10_found_images,

        "exp10_cracked_found_rate_percent":
            round(
                exp10_found_rate,
                4
            ),

        "exp10_cracked_box_recall_percent":
            round(
                exp10_recall,
                4
            ),

        "exp10_cracked_confusion":
            exp10_confusion,

        "exp10_cracked_missed_gt":
            exp10_missed,

        "exp10_cracked_fp":
            exp10_fp,

        "recovered_by_exp10":
            recovered,

        "lost_by_exp10":
            lost,

        "both_found":
            both_found,

        "missed_by_both":
            missed_both,

        "net_image_change":
            recovered - lost,

        "recall_change_pp":
            round(
                exp10_recall
                - exp3_recall,
                4
            ),
    })


df_summary = pd.DataFrame(
    summary_rows
)


SUMMARY_CSV = (
    OUTPUT_DIR
    / "group_summary.csv"
)

df_summary.to_csv(
    SUMMARY_CSV,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================================
# 17. cracked 混淆类别统计
# ============================================================================

confusion_counts = {
    "Exp3": {},
    "Exp10": {},
}

for _, row in df_detail.iterrows():

    for exp_name, column in [

        (
            "Exp3",
            "exp3_confusion_classes"
        ),

        (
            "Exp10",
            "exp10_confusion_classes"
        ),
    ]:

        value = row[column]

        if not value:
            continue

        for class_name in value.split("|"):

            confusion_counts[
                exp_name
            ][class_name] = (
                confusion_counts[
                    exp_name
                ].get(
                    class_name,
                    0
                )
                + 1
            )


all_confusion_classes = sorted(
    set(
        confusion_counts["Exp3"]
    )
    |
    set(
        confusion_counts["Exp10"]
    )
)

confusion_rows = []

for class_name in all_confusion_classes:

    confusion_rows.append({

        "predicted_class_for_cracked_gt":
            class_name,

        "exp3_count":
            confusion_counts[
                "Exp3"
            ].get(
                class_name,
                0
            ),

        "exp10_count":
            confusion_counts[
                "Exp10"
            ].get(
                class_name,
                0
            ),
    })


CONFUSION_CSV = (
    OUTPUT_DIR
    / "confusion_summary.csv"
)

pd.DataFrame(
    confusion_rows
).to_csv(
    CONFUSION_CSV,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================================
# 18. 控制台汇总
# ============================================================================

print()
print("=" * 80)
print("三、类别组合 × Exp3 / Exp10")
print("=" * 80)
print()

show_columns = [

    "group",

    "image_count",

    "image_percent",

    "cracked_gt",

    "mean_cracked_gt",

    "median_cracked_gt",

    "exp3_cracked_found_rate_percent",

    "exp10_cracked_found_rate_percent",

    "exp3_cracked_box_recall_percent",

    "exp10_cracked_box_recall_percent",

    "recovered_by_exp10",

    "lost_by_exp10",

    "both_found",

    "missed_by_both",

    "recall_change_pp",
]

print(
    df_summary[
        show_columns
    ].to_string(
        index=False
    )
)


# ============================================================================
# 19. Lost / Recovered / Both Missed
# ============================================================================

print()
print("=" * 80)
print("四、Exp10 相比 Exp3 的图片级变化")
print("=" * 80)
print()

lost_df = df_detail[
    df_detail[
        "lost_by_exp10"
    ] == 1
]

recovered_df = df_detail[
    df_detail[
        "recovered_by_exp10"
    ] == 1
]

both_missed_df = df_detail[
    df_detail[
        "missed_by_both"
    ] == 1
]

print(
    "Exp10 相比 Exp3 丢失：",
    len(lost_df),
    "张"
)

if len(lost_df) > 0:

    print()

    print(
        lost_df[
            [
                "image_name",
                "group",
                "cracked_gt",
                "exp3_cracked_correct",
                "exp10_cracked_correct",
                "exp3_cracked_missed",
                "exp10_cracked_missed",
            ]
        ]
        .head(30)
        .to_string(
            index=False
        )
    )


print()

print(
    "Exp10 相比 Exp3 恢复：",
    len(recovered_df),
    "张"
)

if len(recovered_df) > 0:

    print()

    print(
        recovered_df[
            [
                "image_name",
                "group",
                "cracked_gt",
                "exp3_cracked_correct",
                "exp10_cracked_correct",
                "exp3_cracked_missed",
                "exp10_cracked_missed",
            ]
        ]
        .head(30)
        .to_string(
            index=False
        )
    )


print()

print(
    "Exp3 / Exp10 都漏：",
    len(both_missed_df),
    "张"
)

if len(both_missed_df) > 0:

    print()

    print(
        both_missed_df[
            [
                "image_name",
                "group",
                "cracked_gt",
                "exp3_cracked_missed",
                "exp10_cracked_missed",
                "exp10_cracked_fp",
            ]
        ]
        .head(30)
        .to_string(
            index=False
        )
    )


# ============================================================================
# 20. 输出文件
# ============================================================================

print()
print("=" * 80)
print("五、输出文件")
print("=" * 80)
print()

print(
    SUMMARY_CSV
)

print(
    DETAIL_CSV
)

print(
    CONFUSION_CSV
)

print(
    CACHE_FILE
)

print()

print(
    f"参数："
    f"CONF={CONF}, "
    f"IoU={IOU}, "
    f"imgsz={IMGSZ}, "
    f"device={DEVICE}"
)

print()

print(
    "原始数据未修改。"
)

print("=" * 80)