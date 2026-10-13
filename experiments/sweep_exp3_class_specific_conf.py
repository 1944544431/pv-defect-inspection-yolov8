from pathlib import Path
from collections import defaultdict
import csv


# ============================================================
# Exp3 Class-Specific Confidence Sweep
#
# 已经有 raw TXT 预测，所以：
# - 不再调用 GPU
# - 不重新推理
# - 直接读取 save_txt + save_conf 结果
#
# 固定：
#   非 cracked 类别 CONF = 0.30
#
# 扫描：
#   cracked CONF =
#   0.05 / 0.08 / 0.10 / 0.15 / 0.20
#   0.25 / 0.30 / 0.35 / 0.40 / 0.50
#
# 匹配：
#   class-aware
#   IoU >= 0.50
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

OUTPUT_DIR = (
    PROJECT_ROOT
    / "analysis_exp3_class_specific_conf"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = (
    OUTPUT_DIR
    / "class_specific_conf_sweep.csv"
)

IOU_THRESHOLD = 0.50

CRACKED_CLASS_ID = 1

# 非 cracked 固定阈值
OTHER_CONF = 0.30

# cracked 单独扫描
CRACKED_CONF_LIST = [
    0.05,
    0.08,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.50,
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

    area1 = max(
        0.0,
        box1[2] - box1[0]
    ) * max(
        0.0,
        box1[3] - box1[1]
    )

    area2 = max(
        0.0,
        box2[2] - box2[0]
    ) * max(
        0.0,
        box2[3] - box2[1]
    )

    union = area1 + area2 - inter

    if union <= 0:
        return 0.0

    return inter / union


# ============================================================
# YOLO xywh normalized -> xyxy normalized
# ============================================================

def xywh_to_xyxy(x, y, w, h):
    return [
        x - w / 2,
        y - h / 2,
        x + w / 2,
        y + h / 2,
    ]


# ============================================================
# Load GT
# ============================================================

def load_gt(label_path):

    gts = []

    if not label_path.exists():
        return gts

    with open(
        label_path,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            parts = line.strip().split()

            if len(parts) < 5:
                continue

            cls_id = int(float(parts[0]))

            x = float(parts[1])
            y = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])

            gts.append({
                "class_id": cls_id,
                "box": xywh_to_xyxy(
                    x, y, w, h
                ),
            })

    return gts


# ============================================================
# Load predictions
#
# class x y w h confidence
# ============================================================

def load_predictions(txt_path):

    preds = []

    if not txt_path.exists():
        return preds

    with open(
        txt_path,
        "r",
        encoding="utf-8"
    ) as f:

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

            preds.append({
                "class_id": cls_id,
                "conf": conf,
                "box": xywh_to_xyxy(
                    x, y, w, h
                ),
            })

    return preds


# ============================================================
# Class-specific filtering
# ============================================================

def filter_predictions(
    predictions,
    cracked_conf,
    other_conf
):
    result = []

    for pred in predictions:

        if pred["class_id"] == CRACKED_CLASS_ID:
            threshold = cracked_conf
        else:
            threshold = other_conf

        if pred["conf"] >= threshold:
            result.append(pred)

    return result


# ============================================================
# Single image evaluation
# ============================================================

def evaluate_image(
    predictions,
    gts
):

    # 高置信度优先匹配
    predictions = sorted(
        predictions,
        key=lambda x: x["conf"],
        reverse=True
    )

    matched_gt = set()

    class_tp = defaultdict(int)
    class_fp = defaultdict(int)
    class_fn = defaultdict(int)

    for pred in predictions:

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

            matched_gt.add(best_gt_idx)

            class_tp[pred_cls] += 1

        else:

            class_fp[pred_cls] += 1

    for gt_idx, gt in enumerate(gts):

        if gt_idx not in matched_gt:
            class_fn[gt["class_id"]] += 1

    return (
        class_tp,
        class_fp,
        class_fn
    )


# ============================================================
# Global evaluation
# ============================================================

def evaluate_all(
    all_predictions,
    all_gts,
    cracked_conf,
    other_conf
):

    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    for image_name, preds in all_predictions.items():

        gts = all_gts.get(
            image_name,
            []
        )

        filtered = filter_predictions(
            preds,
            cracked_conf,
            other_conf
        )

        image_tp, image_fp, image_fn = (
            evaluate_image(
                filtered,
                gts
            )
        )

        for cls_id, value in image_tp.items():
            tp[cls_id] += value

        for cls_id, value in image_fp.items():
            fp[cls_id] += value

        for cls_id, value in image_fn.items():
            fn[cls_id] += value

    # --------------------------------------------------------
    # Per-class metrics
    # --------------------------------------------------------

    classes = [
        0,  # bird_drop
        1,  # cracked
        2,  # dusty
        3,  # panel
    ]

    metrics = {}

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for cls_id in classes:

        cls_tp = tp[cls_id]
        cls_fp = fp[cls_id]
        cls_fn = fn[cls_id]

        precision = (
            cls_tp / (cls_tp + cls_fp)
            if cls_tp + cls_fp > 0
            else 0.0
        )

        recall = (
            cls_tp / (cls_tp + cls_fn)
            if cls_tp + cls_fn > 0
            else 0.0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        metrics[cls_id] = {
            "tp": cls_tp,
            "fp": cls_fp,
            "fn": cls_fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

        total_tp += cls_tp
        total_fp += cls_fp
        total_fn += cls_fn

    overall_precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0
        else 0.0
    )

    overall_recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0
        else 0.0
    )

    overall_f1 = (
        2 * overall_precision * overall_recall
        / (overall_precision + overall_recall)
        if overall_precision + overall_recall > 0
        else 0.0
    )

    return (
        metrics,
        {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": overall_precision,
            "recall": overall_recall,
            "f1": overall_f1,
        }
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 110)
    print("Exp3 Class-Specific Confidence Sweep")
    print("=" * 110)

    print("\nImages:")
    print(IMAGE_DIR)

    print("\nGT:")
    print(LABEL_DIR)

    print("\nRaw predictions:")
    print(PRED_DIR)

    print(
        f"\nOther classes CONF = {OTHER_CONF:.2f}"
    )

    print(
        "Cracked CONF sweep = "
        + ", ".join(
            f"{x:.2f}"
            for x in CRACKED_CONF_LIST
        )
    )

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"找不到:\n{IMAGE_DIR}"
        )

    if not LABEL_DIR.exists():
        raise FileNotFoundError(
            f"找不到:\n{LABEL_DIR}"
        )

    if not PRED_DIR.exists():
        raise FileNotFoundError(
            f"找不到:\n{PRED_DIR}"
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
    # Load all GT / predictions
    # --------------------------------------------------------

    all_gts = {}
    all_predictions = {}

    total_gt = 0
    total_pred = 0

    for idx, image_path in enumerate(
        image_paths,
        1
    ):

        image_name = image_path.name

        gt_path = (
            LABEL_DIR
            / f"{image_path.stem}.txt"
        )

        pred_path = (
            PRED_DIR
            / f"{image_path.stem}.txt"
        )

        gts = load_gt(gt_path)

        preds = load_predictions(
            pred_path
        )

        all_gts[image_name] = gts
        all_predictions[image_name] = preds

        total_gt += len(gts)
        total_pred += len(preds)

        if idx % 200 == 0 or idx == len(
            image_paths
        ):
            print(
                f"[{idx:4d}/{len(image_paths)}] "
                f"predictions={total_pred}"
            )

    print("\n加载完成:")
    print(f"Total GT         = {total_gt}")
    print(f"Raw predictions  = {total_pred}")

    # --------------------------------------------------------
    # Sweep
    # --------------------------------------------------------

    rows = []

    print("\n" + "=" * 110)
    print("开始 Class-Specific Sweep")
    print("=" * 110)

    for cracked_conf in CRACKED_CONF_LIST:

        class_metrics, overall = evaluate_all(
            all_predictions,
            all_gts,
            cracked_conf,
            OTHER_CONF
        )

        cracked = class_metrics[
            CRACKED_CLASS_ID
        ]

        bird = class_metrics[0]
        dusty = class_metrics[2]
        panel = class_metrics[3]

        row = {
            "other_conf": OTHER_CONF,
            "cracked_conf": cracked_conf,

            "overall_precision":
                overall["precision"],
            "overall_recall":
                overall["recall"],
            "overall_f1":
                overall["f1"],

            "cracked_tp":
                cracked["tp"],
            "cracked_fp":
                cracked["fp"],
            "cracked_fn":
                cracked["fn"],
            "cracked_precision":
                cracked["precision"],
            "cracked_recall":
                cracked["recall"],
            "cracked_f1":
                cracked["f1"],

            "bird_drop_precision":
                bird["precision"],
            "bird_drop_recall":
                bird["recall"],

            "dusty_precision":
                dusty["precision"],
            "dusty_recall":
                dusty["recall"],

            "panel_precision":
                panel["precision"],
            "panel_recall":
                panel["recall"],
        }

        rows.append(row)

        print(
            f"Cracked CONF={cracked_conf:>5.2f} | "
            f"Cracked "
            f"P={cracked['precision']:.4f} "
            f"R={cracked['recall']:.4f} "
            f"F1={cracked['f1']:.4f} | "
            f"TP={cracked['tp']} "
            f"FP={cracked['fp']} "
            f"FN={cracked['fn']} | "
            f"Overall "
            f"P={overall['precision']:.4f} "
            f"R={overall['recall']:.4f}"
        )

    # --------------------------------------------------------
    # Save CSV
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
    # Best cracked F1
    # --------------------------------------------------------

    best_f1 = max(
        rows,
        key=lambda r:
        r["cracked_f1"]
    )

    best_recall_p60 = [
        r
        for r in rows
        if r["cracked_precision"] >= 0.60
    ]

    print("\n" + "=" * 110)
    print("最终总结")
    print("=" * 110)

    print(
        f"{'CrkConf':>9} "
        f"{'CrkP':>9} "
        f"{'CrkR':>9} "
        f"{'CrkF1':>9} "
        f"{'CrkTP':>7} "
        f"{'CrkFP':>7} "
        f"{'CrkFN':>7} "
        f"{'OverallP':>10} "
        f"{'OverallR':>10}"
    )

    print("-" * 110)

    for r in rows:

        print(
            f"{r['cracked_conf']:>9.2f} "
            f"{r['cracked_precision']:>9.4f} "
            f"{r['cracked_recall']:>9.4f} "
            f"{r['cracked_f1']:>9.4f} "
            f"{r['cracked_tp']:>7} "
            f"{r['cracked_fp']:>7} "
            f"{r['cracked_fn']:>7} "
            f"{r['overall_precision']:>10.4f} "
            f"{r['overall_recall']:>10.4f}"
        )

    print("\nCracked 最大 F1:")
    print(
        f"Cracked CONF = "
        f"{best_f1['cracked_conf']:.2f}\n"
        f"Other CONF   = "
        f"{OTHER_CONF:.2f}\n"
        f"Precision    = "
        f"{best_f1['cracked_precision']:.4f}\n"
        f"Recall       = "
        f"{best_f1['cracked_recall']:.4f}\n"
        f"F1           = "
        f"{best_f1['cracked_f1']:.4f}"
    )

    if best_recall_p60:

        best = max(
            best_recall_p60,
            key=lambda r:
            r["cracked_recall"]
        )

        print(
            "\nCracked Precision >= 60% "
            "时 Recall 最大:"
        )

        print(
            f"Cracked CONF = "
            f"{best['cracked_conf']:.2f}\n"
            f"Precision    = "
            f"{best['cracked_precision']:.4f}\n"
            f"Recall       = "
            f"{best['cracked_recall']:.4f}\n"
            f"F1           = "
            f"{best['cracked_f1']:.4f}"
        )

    print("\nCSV:")
    print(CSV_PATH)

    print("\n完成。")


if __name__ == "__main__":
    main()