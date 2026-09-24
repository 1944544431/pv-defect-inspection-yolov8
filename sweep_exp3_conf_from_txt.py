from pathlib import Path
from collections import defaultdict
import csv

import cv2


# ============================================================
# Exp3 Test Confidence Sweep
# 从 Ultralytics save_txt + save_conf 的结果读取预测
# 完全在 CPU 上进行 CONF / TP / FP / FN 计算
# ============================================================

PROJECT_ROOT = Path(r"D:\Other\pv-defect-inspection-yolov8")

IMAGE_DIR = (
    PROJECT_ROOT
    / r"dataset\processed\v1_clean\test\images"
)

LABEL_DIR = (
    PROJECT_ROOT
    / r"dataset\processed\v1_clean\test\labels"
)

PRED_DIR = (
    PROJECT_ROOT
    / r"runs\detect\runs\exp3_test_raw_pred\labels"
)

OUTPUT_DIR = PROJECT_ROOT / "analysis_exp3_conf_operating_point"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "conf_operating_points_from_txt.csv"

IOU_THRESHOLD = 0.50
CRACKED_CLASS_ID = 1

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


# ============================================================
# IoU
# ============================================================

def box_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)

    inter = iw * ih

    area1 = max(0.0, box1[2] - box1[0]) * \
            max(0.0, box1[3] - box1[1])

    area2 = max(0.0, box2[2] - box2[0]) * \
            max(0.0, box2[3] - box2[1])

    union = area1 + area2 - inter

    if union <= 0:
        return 0.0

    return inter / union


# ============================================================
# YOLO normalized xywh -> xyxy normalized
# ============================================================

def xywh_to_xyxy(x, y, w, h):
    return [
        x - w / 2,
        y - h / 2,
        x + w / 2,
        y + h / 2,
    ]


# ============================================================
# GT
# ============================================================

def load_gt(label_path):
    gts = []

    if not label_path.exists():
        return gts

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) < 5:
                continue

            cls_id = int(float(parts[0]))

            x = float(parts[1])
            y = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])

            box = xywh_to_xyxy(
                x, y, w, h
            )

            gts.append({
                "class_id": cls_id,
                "box": box,
            })

    return gts


# ============================================================
# Prediction TXT
#
# save_txt + save_conf:
#
# class x y w h confidence
# ============================================================

def load_predictions(txt_path):

    preds = []

    if not txt_path.exists():
        return preds

    with open(txt_path, "r", encoding="utf-8") as f:

        for line in f:

            parts = line.strip().split()

            if len(parts) < 6:
                continue

            cls_id = int(float(parts[0]))

            x = float(parts[1])
            y = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])
            conf = float(parts[5])

            box = xywh_to_xyxy(
                x, y, w, h
            )

            preds.append({
                "class_id": cls_id,
                "conf": conf,
                "box": box,
            })

    return preds


# ============================================================
# 单图匹配
# ============================================================

def evaluate_image(preds, gts, conf_threshold):

    filtered = [
        p for p in preds
        if p["conf"] >= conf_threshold
    ]

    filtered.sort(
        key=lambda p: p["conf"],
        reverse=True
    )

    matched_gt = set()

    tp = 0
    fp = 0

    class_tp = defaultdict(int)
    class_fp = defaultdict(int)
    class_fn = defaultdict(int)

    for pred in filtered:

        pred_cls = pred["class_id"]

        best_iou = 0.0
        best_gt_idx = None

        for gt_idx, gt in enumerate(gts):

            if gt_idx in matched_gt:
                continue

            if gt["class_id"] != pred_cls:
                continue

            iou = box_iou(
                pred["box"],
                gt["box"]
            )

            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if (
            best_gt_idx is not None
            and best_iou >= IOU_THRESHOLD
        ):

            tp += 1
            matched_gt.add(best_gt_idx)

            class_tp[pred_cls] += 1

        else:

            fp += 1
            class_fp[pred_cls] += 1

    for gt_idx, gt in enumerate(gts):

        if gt_idx not in matched_gt:
            class_fn[gt["class_id"]] += 1

    fn = len(gts) - len(matched_gt)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,

        "class_tp": class_tp,
        "class_fp": class_fp,
        "class_fn": class_fn,
    }


# ============================================================
# Global evaluation
# ============================================================

def evaluate_threshold(
    all_predictions,
    all_gts,
    conf_threshold
):

    total_tp = 0
    total_fp = 0
    total_fn = 0

    class_tp = defaultdict(int)
    class_fp = defaultdict(int)
    class_fn = defaultdict(int)

    for image_name, preds in all_predictions.items():

        gts = all_gts.get(
            image_name,
            []
        )

        result = evaluate_image(
            preds,
            gts,
            conf_threshold
        )

        total_tp += result["tp"]
        total_fp += result["fp"]
        total_fn += result["fn"]

        for k, v in result["class_tp"].items():
            class_tp[k] += v

        for k, v in result["class_fp"].items():
            class_fp[k] += v

        for k, v in result["class_fn"].items():
            class_fn[k] += v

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
        2 * precision * recall /
        (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    cracked_tp = class_tp[CRACKED_CLASS_ID]
    cracked_fp = class_fp[CRACKED_CLASS_ID]
    cracked_fn = class_fn[CRACKED_CLASS_ID]

    cracked_precision = (
        cracked_tp /
        (cracked_tp + cracked_fp)
        if cracked_tp + cracked_fp > 0
        else 0.0
    )

    cracked_recall = (
        cracked_tp /
        (cracked_tp + cracked_fn)
        if cracked_tp + cracked_fn > 0
        else 0.0
    )

    cracked_f1 = (
        2 * cracked_precision * cracked_recall /
        (cracked_precision + cracked_recall)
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

        "cracked_tp": cracked_tp,
        "cracked_fp": cracked_fp,
        "cracked_fn": cracked_fn,

        "cracked_precision": cracked_precision,
        "cracked_recall": cracked_recall,
        "cracked_f1": cracked_f1,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 100)
    print("Exp3 Test Confidence Operating Point Sweep")
    print("=" * 100)

    print(f"\nImages:")
    print(IMAGE_DIR)

    print(f"\nGT labels:")
    print(LABEL_DIR)

    print(f"\nPrediction TXT:")
    print(PRED_DIR)

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"找不到图片目录:\n{IMAGE_DIR}"
        )

    if not LABEL_DIR.exists():
        raise FileNotFoundError(
            f"找不到 GT 目录:\n{LABEL_DIR}"
        )

    if not PRED_DIR.exists():
        raise FileNotFoundError(
            f"""
找不到预测 TXT 目录：

{PRED_DIR}

请先完成第一步：
yolo detect predict ...
"""
        )

    image_paths = sorted([
        p
        for p in IMAGE_DIR.iterdir()
        if p.suffix.lower()
        in {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp",
        }
    ])

    print(
        f"\nTest images = {len(image_paths)}"
    )

    # --------------------------------------------------------
    # Load GT + prediction
    # --------------------------------------------------------

    all_gts = {}
    all_predictions = {}

    total_gt = 0
    cracked_gt = 0
    total_predictions = 0

    print("\n加载 GT 与预测...")

    for idx, image_path in enumerate(
        image_paths,
        1
    ):

        image_name = image_path.name

        gt_path = (
            LABEL_DIR /
            f"{image_path.stem}.txt"
        )

        pred_path = (
            PRED_DIR /
            f"{image_path.stem}.txt"
        )

        gts = load_gt(gt_path)
        preds = load_predictions(
            pred_path
        )

        all_gts[image_name] = gts
        all_predictions[image_name] = preds

        total_gt += len(gts)

        cracked_gt += sum(
            1
            for gt in gts
            if gt["class_id"]
            == CRACKED_CLASS_ID
        )

        total_predictions += len(preds)

        if idx % 200 == 0 or idx == len(image_paths):
            print(
                f"[{idx:4d}/{len(image_paths)}] "
                f"predictions={total_predictions}"
            )

    print("\n数据统计:")
    print(f"Total GT       = {total_gt}")
    print(f"Cracked GT     = {cracked_gt}")
    print(
        f"Raw predictions = "
        f"{total_predictions}"
    )

    # --------------------------------------------------------
    # Sweep
    # --------------------------------------------------------

    print("\n" + "=" * 120)
    print("真正的 Confidence Sweep")
    print("=" * 120)

    rows = []

    for conf in CONF_LIST:

        result = evaluate_threshold(
            all_predictions,
            all_gts,
            conf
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

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()

        writer.writerows(rows)

    # --------------------------------------------------------
    # Best points
    # --------------------------------------------------------

    best_f1 = max(
        rows,
        key=lambda r: r["cracked_f1"]
    )

    best_recall = max(
        rows,
        key=lambda r: r["cracked_recall"]
    )

    p60 = [
        r
        for r in rows
        if r["cracked_precision"]
        >= 0.60
    ]

    p65 = [
        r
        for r in rows
        if r["cracked_precision"]
        >= 0.65
    ]

    print("\n" + "=" * 120)
    print("最终总结")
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

    print("\nCracked 最大 F1:")
    print(
        f"CONF={best_f1['conf']:.3f}, "
        f"P={best_f1['cracked_precision']:.4f}, "
        f"R={best_f1['cracked_recall']:.4f}, "
        f"F1={best_f1['cracked_f1']:.4f}"
    )

    print("\nCracked 最大 Recall:")
    print(
        f"CONF={best_recall['conf']:.3f}, "
        f"P={best_recall['cracked_precision']:.4f}, "
        f"R={best_recall['cracked_recall']:.4f}, "
        f"F1={best_recall['cracked_f1']:.4f}"
    )

    if p60:

        best = max(
            p60,
            key=lambda r: r["cracked_recall"]
        )

        print(
            "\nCracked Precision >= 60% "
            "时 Recall 最大:"
        )

        print(
            f"CONF={best['conf']:.3f}, "
            f"P={best['cracked_precision']:.4f}, "
            f"R={best['cracked_recall']:.4f}, "
            f"F1={best['cracked_f1']:.4f}"
        )

    if p65:

        best = max(
            p65,
            key=lambda r: r["cracked_recall"]
        )

        print(
            "\nCracked Precision >= 65% "
            "时 Recall 最大:"
        )

        print(
            f"CONF={best['conf']:.3f}, "
            f"P={best['cracked_precision']:.4f}, "
            f"R={best['cracked_recall']:.4f}, "
            f"F1={best['cracked_f1']:.4f}"
        )

    print("\nCSV:")
    print(CSV_PATH)

    print("\n完成。")


if __name__ == "__main__":
    main()