from pathlib import Path
import numpy as np

from _labels import warn_missing_label

ROOT = Path(__file__).resolve().parent.parent

GT_DIR = ROOT / "dataset" / "processed" / "v1_clean" / "test" / "labels"
PRED_DIR = ROOT / "runs" / "detect" / "fallback_tiled_predictions"

CLASS_NAMES = {
    0: "bird_drop",
    1: "cracked",
    2: "dusty",
    3: "panel",
}

IOU_THRESHOLDS = np.arange(0.50, 0.96, 0.05)


def load_gt(path):
    result = []

    if not path.exists():
        warn_missing_label(path)
        return result

    for line in path.read_text(encoding="utf-8").splitlines():

        parts = line.strip().split()

        if len(parts) < 5:
            continue

        cls = int(parts[0])

        if cls not in CLASS_NAMES:
            continue

        xc = float(parts[1])
        yc = float(parts[2])
        w = float(parts[3])
        h = float(parts[4])

        x1 = xc - w / 2
        y1 = yc - h / 2
        x2 = xc + w / 2
        y2 = yc + h / 2

        result.append(
            (
                cls,
                np.array(
                    [x1, y1, x2, y2],
                    dtype=np.float32,
                ),
            )
        )

    return result


def load_pred(path):
    result = []

    if not path.exists():
        return result

    for line in path.read_text(encoding="utf-8").splitlines():

        parts = line.strip().split()

        if len(parts) < 6:
            continue

        cls = int(parts[0])

        if cls not in CLASS_NAMES:
            continue

        xc = float(parts[1])
        yc = float(parts[2])
        w = float(parts[3])
        h = float(parts[4])
        conf = float(parts[5])

        x1 = xc - w / 2
        y1 = yc - h / 2
        x2 = xc + w / 2
        y2 = yc + h / 2

        result.append(
            (
                cls,
                conf,
                np.array(
                    [x1, y1, x2, y2],
                    dtype=np.float32,
                ),
            )
        )

    return result


def iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)

    inter = iw * ih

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


def compute_ap(recalls, precisions):

    if len(recalls) == 0:
        return 0.0

    mrec = np.concatenate(
        (
            [0.0],
            recalls,
            [1.0],
        )
    )

    mpre = np.concatenate(
        (
            [0.0],
            precisions,
            [0.0],
        )
    )

    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(
            mpre[i - 1],
            mpre[i],
        )

    indices = np.where(
        mrec[1:] != mrec[:-1]
    )[0]

    ap = np.sum(
        (
            mrec[indices + 1]
            - mrec[indices]
        )
        * mpre[indices + 1]
    )

    return float(ap)


def evaluate_class(class_id, iou_threshold):

    gt_by_image = {}
    predictions = []

    image_stems = sorted(
        {
            p.stem
            for p in GT_DIR.glob("*.txt")
        }
        |
        {
            p.stem
            for p in PRED_DIR.glob("*.txt")
        }
    )

    gt_count = 0

    for stem in image_stems:

        gt_items = load_gt(
            GT_DIR / f"{stem}.txt"
        )

        gt_boxes = [
            box
            for cls, box in gt_items
            if cls == class_id
        ]

        gt_by_image[stem] = gt_boxes

        gt_count += len(gt_boxes)

        pred_items = load_pred(
            PRED_DIR / f"{stem}.txt"
        )

        for cls, conf, box in pred_items:

            if cls != class_id:
                continue

            predictions.append(
                (
                    conf,
                    stem,
                    box,
                )
            )

    predictions.sort(
        key=lambda x: x[0],
        reverse=True,
    )

    tp = np.zeros(
        len(predictions),
        dtype=np.float32,
    )

    fp = np.zeros(
        len(predictions),
        dtype=np.float32,
    )

    matched = {
        stem: set()
        for stem in gt_by_image
    }

    for i, (
        conf,
        stem,
        pred_box,
    ) in enumerate(predictions):

        gt_boxes = gt_by_image.get(
            stem,
            [],
        )

        best_iou = 0.0
        best_index = None

        for gt_index, gt_box in enumerate(
            gt_boxes
        ):

            if gt_index in matched[stem]:
                continue

            current_iou = iou(
                pred_box,
                gt_box,
            )

            if current_iou > best_iou:
                best_iou = current_iou
                best_index = gt_index

        if (
            best_index is not None
            and best_iou >= iou_threshold
        ):

            tp[i] = 1.0
            matched[stem].add(best_index)

        else:

            fp[i] = 1.0

    if gt_count == 0:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "ap": 0.0,
            "gt": 0,
            "pred": len(predictions),
        }

    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(fp)

    recalls = cumulative_tp / gt_count

    precisions = cumulative_tp / np.maximum(
        cumulative_tp + cumulative_fp,
        1e-12,
    )

    ap = compute_ap(
        recalls,
        precisions,
    )

    final_tp = (
        cumulative_tp[-1]
        if len(tp)
        else 0
    )

    final_fp = (
        cumulative_fp[-1]
        if len(fp)
        else 0
    )

    precision = final_tp / max(
        final_tp + final_fp,
        1,
    )

    recall = final_tp / gt_count

    return {
        "precision": float(precision),
        "recall": float(recall),
        "ap": float(ap),
        "gt": gt_count,
        "pred": len(predictions),
    }


print("=" * 75)
print("Fallback tiled prediction metrics")
print("=" * 75)
print("GT:", GT_DIR)
print("PRED:", PRED_DIR)
print()

all_results = {}

for class_id, class_name in CLASS_NAMES.items():

    class_results = []

    for threshold in IOU_THRESHOLDS:

        result = evaluate_class(
            class_id,
            threshold,
        )

        class_results.append(result)

    result_50 = class_results[0]

    map5095 = np.mean(
        [
            item["ap"]
            for item in class_results
        ]
    )

    all_results[class_id] = {
        "precision": result_50["precision"],
        "recall": result_50["recall"],
        "ap50": result_50["ap"],
        "map5095": map5095,
        "gt": result_50["gt"],
        "pred": result_50["pred"],
    }

    print(
        f"{class_name:<12} "
        f"P={result_50['precision']:.3f} "
        f"R={result_50['recall']:.3f} "
        f"AP50={result_50['ap']:.3f} "
        f"mAP50-95={map5095:.3f} "
        f"GT={result_50['gt']} "
        f"PRED={result_50['pred']}"
    )

print()
print("=" * 75)

valid_classes = [
    x
    for x in all_results.values()
    if x["gt"] > 0
]

if valid_classes:

    mean_precision = np.mean(
        [x["precision"] for x in valid_classes]
    )

    mean_recall = np.mean(
        [x["recall"] for x in valid_classes]
    )

    map50 = np.mean(
        [x["ap50"] for x in valid_classes]
    )

    map5095 = np.mean(
        [x["map5095"] for x in valid_classes]
    )

    print(
        f"ALL       "
        f"P={mean_precision:.3f} "
        f"R={mean_recall:.3f} "
        f"mAP50={map50:.3f} "
        f"mAP50-95={map5095:.3f}"
    )

print("=" * 75)