from pathlib import Path
from collections import defaultdict
import csv
import math

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from _imageio import imread_unicode


# ============================================================
# Exp3 真正的 Confidence Operating Point Sweep
#
# 逻辑：
# 1. Exp3 best.pt 在 Test 上只推理一次，conf=0.001
# 2. 保留全部候选预测
# 3. 在不同 CONF 下重新过滤
# 4. 用 GT 做 class-aware IoU=0.50 匹配
# 5. 真正计算 TP / FP / FN / Precision / Recall / F1
# ============================================================


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / r"runs\detect\runs\yolov8s_exp3_capacity-2\weights\best.pt"
)

DATA_YAML = (
    PROJECT_ROOT
    / r"dataset\processed\v1_clean\data.yaml"
)

OUTPUT_DIR = PROJECT_ROOT / "analysis_exp3_conf_operating_point"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PREDICTIONS_CSV = OUTPUT_DIR / "raw_predictions.csv"
RESULTS_CSV = OUTPUT_DIR / "conf_operating_points.csv"

IMG_SIZE = 640
BATCH = 8
DEVICE = 0
IOU_THRESHOLD = 0.50
BASE_CONF = 0.001
MAX_DET = 300

CONF_LIST = [
    0.001,
    0.002,
    0.003,
    0.005,
    0.008,
    0.010,
    0.015,
    0.020,
    0.030,
    0.050,
    0.080,
    0.100,
    0.150,
    0.200,
    0.300,
    0.500,
]

CRACKED_CLASS_ID = 1


# ============================================================
# Basic helpers
# ============================================================

def box_iou_xyxy(box1, box2):
    """
    box: [x1, y1, x2, y2]
    """
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))

    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih

    area1 = max(0.0, float(box1[2]) - float(box1[0])) * \
            max(0.0, float(box1[3]) - float(box1[1]))

    area2 = max(0.0, float(box2[2]) - float(box2[0])) * \
            max(0.0, float(box2[3]) - float(box2[1]))

    union = area1 + area2 - inter

    if union <= 0:
        return 0.0

    return inter / union


def load_data_yaml():
    with open(DATA_YAML, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    return data


def resolve_test_paths(data):
    """
    当前项目结构直接固定为 v1_clean/test。
    同时保留 data.yaml 解析能力。
    """

    test_entry = data.get("test")

    if test_entry:
        test_path = Path(test_entry)

        if not test_path.is_absolute():
            test_path = (DATA_YAML.parent / test_path).resolve()

        # 常见 YAML 写法是 test/images
        if test_path.exists():
            return test_path

    # 当前项目的确定路径
    return PROJECT_ROOT / r"dataset\processed\v1_clean\test\images"


def get_label_dir():
    return PROJECT_ROOT / r"dataset\processed\v1_clean\test\labels"


def load_gt_for_image(label_path, width, height):
    """
    YOLO label:
        class cx cy w h
    normalized -> xyxy pixel coordinates
    """

    gts = []

    if not label_path.exists():
        return gts

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) < 5:
                continue

            cls_id = int(float(parts[0]))

            cx = float(parts[1]) * width
            cy = float(parts[2]) * height
            bw = float(parts[3]) * width
            bh = float(parts[4]) * height

            x1 = cx - bw / 2
            y1 = cy - bh / 2
            x2 = cx + bw / 2
            y2 = cy + bh / 2

            gts.append({
                "class_id": cls_id,
                "box": [x1, y1, x2, y2],
            })

    return gts


# ============================================================
# Prediction collection
# ============================================================

def collect_predictions(model, image_paths):
    """
    一次性 conf=0.001 推理，保留所有候选预测。

    为避免 Windows + 当前 Ultralytics 环境下大 batch
    导致异常显存占用，这里强制 batch=1。

    使用 result.path 获取实际图片路径，而不是依赖
    输入列表与结果迭代器的位置对应关系。
    """

    all_predictions = {}

    print("\n" + "=" * 100)
    print("阶段 1：Exp3 Test 原始候选框推理")
    print("=" * 100)

    print(f"Model      : {MODEL_PATH}")
    print(f"Image size : {IMG_SIZE}")
    print(f"Base conf  : {BASE_CONF}")
    print(f"Images     : {len(image_paths)}")
    print("Batch      : 1")

    if not image_paths:
        return all_predictions

    # 直接使用图片路径列表，但 batch 强制为 1
    results = model.predict(
        source=[str(p) for p in image_paths],
        imgsz=IMG_SIZE,
        batch=1,
        device=DEVICE,
        conf=BASE_CONF,
        iou=0.7,
        max_det=MAX_DET,
        verbose=False,
        stream=True,
        save=False,
    )

    for idx, result in enumerate(results, 1):

        # 当前结果对应的真实图片路径
        result_path = getattr(result, "path", None)

        if result_path is None:
            print(f"WARNING: 第 {idx} 张结果没有 result.path")
            continue

        image_name = Path(result_path).name

        preds = []

        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)

            for box, conf, cls_id in zip(
                boxes,
                confs,
                classes
            ):
                preds.append({
                    "class_id": int(cls_id),
                    "conf": float(conf),
                    "box": [
                        float(box[0]),
                        float(box[1]),
                        float(box[2]),
                        float(box[3]),
                    ],
                })

        all_predictions[image_name] = preds

        if idx % 100 == 0 or idx == len(image_paths):
            current_total = sum(
                len(v) for v in all_predictions.values()
            )

            print(
                f"[{idx:4d}/{len(image_paths)}] "
                f"images_done={idx} "
                f"predictions_so_far={current_total}"
            )

    return all_predictions
# ============================================================
# Matching
# ============================================================

def evaluate_image(predictions, gts, conf_threshold):
    """
    单张图片：
    - 先按照 confidence 过滤预测
    - class-aware greedy matching
    - IoU >= 0.50 -> TP
    """

    filtered = [
        p for p in predictions
        if p["conf"] >= conf_threshold
    ]

    # 按置信度从高到低匹配
    filtered.sort(key=lambda x: x["conf"], reverse=True)

    matched_gt = set()

    tp = 0
    fp = 0

    tp_by_class = defaultdict(int)
    fp_by_class = defaultdict(int)

    for pred in filtered:

        pred_cls = pred["class_id"]

        best_iou = 0.0
        best_gt_idx = None

        for gt_idx, gt in enumerate(gts):

            if gt_idx in matched_gt:
                continue

            if gt["class_id"] != pred_cls:
                continue

            iou = box_iou_xyxy(
                pred["box"],
                gt["box"],
            )

            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_gt_idx is not None and best_iou >= IOU_THRESHOLD:
            tp += 1
            matched_gt.add(best_gt_idx)
            tp_by_class[pred_cls] += 1
        else:
            fp += 1
            fp_by_class[pred_cls] += 1

    fn = len(gts) - len(matched_gt)

    fn_by_class = defaultdict(int)

    for gt_idx, gt in enumerate(gts):
        if gt_idx not in matched_gt:
            fn_by_class[gt["class_id"]] += 1

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tp_by_class": dict(tp_by_class),
        "fp_by_class": dict(fp_by_class),
        "fn_by_class": dict(fn_by_class),
    }


# ============================================================
# Global evaluation
# ============================================================

def evaluate_threshold(
    all_predictions,
    all_gts,
    conf_threshold,
):
    total_tp = 0
    total_fp = 0
    total_fn = 0

    class_tp = defaultdict(int)
    class_fp = defaultdict(int)
    class_fn = defaultdict(int)

    for image_name, preds in all_predictions.items():

        gts = all_gts.get(image_name, [])

        result = evaluate_image(
            preds,
            gts,
            conf_threshold,
        )

        total_tp += result["tp"]
        total_fp += result["fp"]
        total_fn += result["fn"]

        for cls_id, value in result["tp_by_class"].items():
            class_tp[cls_id] += value

        for cls_id, value in result["fp_by_class"].items():
            class_fp[cls_id] += value

        for cls_id, value in result["fn_by_class"].items():
            class_fn[cls_id] += value

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0
        else 0.0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    ctp = class_tp[CRACKED_CLASS_ID]
    cfp = class_fp[CRACKED_CLASS_ID]
    cfn = class_fn[CRACKED_CLASS_ID]

    cracked_precision = (
        ctp / (ctp + cfp)
        if ctp + cfp > 0
        else 0.0
    )

    cracked_recall = (
        ctp / (ctp + cfn)
        if ctp + cfn > 0
        else 0.0
    )

    cracked_f1 = (
        2 * cracked_precision * cracked_recall
        / (cracked_precision + cracked_recall)
        if cracked_precision + cracked_recall > 0
        else 0.0
    )

    return {
        "conf": conf_threshold,

        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,

        "precision": precision,
        "recall": recall,
        "f1": f1,

        "cracked_tp": ctp,
        "cracked_fp": cfp,
        "cracked_fn": cfn,

        "cracked_precision": cracked_precision,
        "cracked_recall": cracked_recall,
        "cracked_f1": cracked_f1,
    }


# ============================================================
# Main
# ============================================================

def main():

    print("\n" + "=" * 100)
    print("Exp3 Test 真正 Confidence Operating Point Sweep")
    print("=" * 100)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"找不到模型:\n{MODEL_PATH}"
        )

    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"找不到 data.yaml:\n{DATA_YAML}"
        )

    data = load_data_yaml()

    image_dir = resolve_test_paths(data)
    label_dir = get_label_dir()

    image_paths = sorted(
        [
            p for p in image_dir.iterdir()
            if p.suffix.lower() in {
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".webp",
            }
        ]
    )

    print(f"\nTest images:")
    print(image_dir)

    print(f"\nTest labels:")
    print(label_dir)

    print(f"\nImage count = {len(image_paths)}")

    if len(image_paths) == 0:
        raise RuntimeError("Test 图片数量为 0。")

    # --------------------------------------------------------
    # Load GT
    # --------------------------------------------------------

    print("\n" + "=" * 100)
    print("阶段 0：加载 Test GT")
    print("=" * 100)

    all_gts = {}

    total_gt = 0
    cracked_gt = 0

    for idx, image_path in enumerate(image_paths, 1):

        image = imread_unicode(image_path)

        if image is None:
            print(f"WARNING: 无法读取 {image_path}")
            all_gts[image_path.name] = []
            continue

        h, w = image.shape[:2]

        label_path = label_dir / f"{image_path.stem}.txt"

        gts = load_gt_for_image(
            label_path,
            w,
            h,
        )

        all_gts[image_path.name] = gts

        total_gt += len(gts)

        cracked_gt += sum(
            1
            for gt in gts
            if gt["class_id"] == CRACKED_CLASS_ID
        )

    print(f"Total GT     = {total_gt}")
    print(f"Cracked GT   = {cracked_gt}")

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print("\n加载 Exp3...")
    model = YOLO(str(MODEL_PATH))

    # --------------------------------------------------------
    # Raw prediction
    # --------------------------------------------------------

    all_predictions = collect_predictions(
        model,
        image_paths,
    )

    total_predictions = sum(
        len(v)
        for v in all_predictions.values()
    )

    print("\nRaw predictions:")
    print(f"Total = {total_predictions}")

    # 保存原始预测
    print("\n保存 raw_predictions.csv ...")

    with PREDICTIONS_CSV.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "image",
            "class_id",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
        ])

        for image_name, preds in all_predictions.items():

            for p in preds:
                writer.writerow([
                    image_name,
                    p["class_id"],
                    p["conf"],
                    p["box"][0],
                    p["box"][1],
                    p["box"][2],
                    p["box"][3],
                ])

    # --------------------------------------------------------
    # Sweep
    # --------------------------------------------------------

    print("\n" + "=" * 100)
    print("阶段 2：真正的 CONF Sweep")
    print("=" * 100)

    rows = []

    for conf in CONF_LIST:

        result = evaluate_threshold(
            all_predictions,
            all_gts,
            conf,
        )

        rows.append(result)

        print(
            f"CONF={conf:>6.3f} | "
            f"Overall "
            f"P={result['precision']:.4f} "
            f"R={result['recall']:.4f} "
            f"F1={result['f1']:.4f} | "
            f"Cracked "
            f"P={result['cracked_precision']:.4f} "
            f"R={result['cracked_recall']:.4f} "
            f"F1={result['cracked_f1']:.4f} | "
            f"TP={result['cracked_tp']} "
            f"FP={result['cracked_fp']} "
            f"FN={result['cracked_fn']}"
        )

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    with RESULTS_CSV.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(row)

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n" + "=" * 120)
    print("最终结果")
    print("=" * 120)

    print(
        f"{'CONF':>8} "
        f"{'Crk P':>10} "
        f"{'Crk R':>10} "
        f"{'Crk F1':>10} "
        f"{'Crk TP':>8} "
        f"{'Crk FP':>8} "
        f"{'Crk FN':>8} "
        f"{'Overall P':>10} "
        f"{'Overall R':>10}"
    )

    print("-" * 120)

    for r in rows:
        print(
            f"{r['conf']:>8.3f} "
            f"{r['cracked_precision']:>10.4f} "
            f"{r['cracked_recall']:>10.4f} "
            f"{r['cracked_f1']:>10.4f} "
            f"{r['cracked_tp']:>8} "
            f"{r['cracked_fp']:>8} "
            f"{r['cracked_fn']:>8} "
            f"{r['precision']:>10.4f} "
            f"{r['recall']:>10.4f}"
        )

    # 最大 Cracked F1
    best_f1 = max(
        rows,
        key=lambda x: x["cracked_f1"],
    )

    # 最大 Cracked Recall
    best_recall = max(
        rows,
        key=lambda x: x["cracked_recall"],
    )

    # Precision >= 0.60
    p60 = [
        r for r in rows
        if r["cracked_precision"] >= 0.60
    ]

    print("\n" + "=" * 120)

    print("Cracked 最大 F1:")
    print(
        f"CONF={best_f1['conf']:.3f} | "
        f"P={best_f1['cracked_precision']:.4f} | "
        f"R={best_f1['cracked_recall']:.4f} | "
        f"F1={best_f1['cracked_f1']:.4f}"
    )

    print("\nCracked 最大 Recall:")
    print(
        f"CONF={best_recall['conf']:.3f} | "
        f"P={best_recall['cracked_precision']:.4f} | "
        f"R={best_recall['cracked_recall']:.4f} | "
        f"F1={best_recall['cracked_f1']:.4f}"
    )

    if p60:
        best_p60 = max(
            p60,
            key=lambda x: x["cracked_recall"],
        )

        print("\nCracked Precision >= 60% 时 Recall 最大:")
        print(
            f"CONF={best_p60['conf']:.3f} | "
            f"P={best_p60['cracked_precision']:.4f} | "
            f"R={best_p60['cracked_recall']:.4f} | "
            f"F1={best_p60['cracked_f1']:.4f}"
        )

    print("\n输出:")
    print(PREDICTIONS_CSV)
    print(RESULTS_CSV)

    print("\n完成。")


if __name__ == "__main__":
    main()