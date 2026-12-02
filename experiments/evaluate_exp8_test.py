from pathlib import Path
import os
import json
import csv
import cv2
import numpy as np
from ultralytics import YOLO

from _imageio import imread_unicode


# ============================================================
# 1. 基本配置
# ============================================================

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    r"runs\detect\runs\yolov8s_exp3_capacity\weights\best.pt"
)

DATASET_ROOT = os.path.join(
    PROJECT_ROOT,
    r"dataset\processed\v1_clean"
)

IMAGE_DIR = os.path.join(
    DATASET_ROOT,
    r"test\images"
)

LABEL_DIR = os.path.join(
    DATASET_ROOT,
    r"test\labels"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    r"runs\detect\runs\final_standard_metrics\exp8_test"
)

PRED_JSON = os.path.join(
    OUTPUT_DIR,
    "predictions.json"
)

PRED_CSV = os.path.join(
    OUTPUT_DIR,
    "predictions.csv"
)

METRICS_JSON = os.path.join(
    OUTPUT_DIR,
    "metrics.json"
)

METRICS_CSV = os.path.join(
    OUTPUT_DIR,
    "metrics.csv"
)

# ------------------------------------------------------------
# Exp8 Hybrid 参数
# ------------------------------------------------------------

TILE_SIZE = 320
OVERLAP = 0.20
STRIDE = int(TILE_SIZE * (1 - OVERLAP))

MODEL_IMGSZ = 640

CONF = 0.001
NMS_IOU = 0.50

DEVICE = 0
BATCH = 8

# 类别
CLASS_NAMES = {
    0: "bird_drop",
    1: "cracked",
    2: "dusty",
    3: "panel",
}

NUM_CLASSES = 4

# AP 计算 IoU
IOU_THRESHOLDS = np.arange(
    0.50,
    0.96,
    0.05
)

# 用于最终 TP/FP/FN/Recall 的 IoU
FINAL_IOU = 0.50


# ============================================================
# 2. 工具函数
# ============================================================

def xywh_to_xyxy(box):
    x, y, w, h = box

    return np.array(
        [
            x - w / 2,
            y - h / 2,
            x + w / 2,
            y + h / 2
        ],
        dtype=np.float32
    )


def box_iou_np(box1, boxes2):
    """
    box1: [4]
    boxes2: [N,4]
    xyxy
    """

    boxes2 = np.asarray(
        boxes2,
        dtype=np.float32
    )

    if len(boxes2) == 0:
        return np.zeros(
            (0,),
            dtype=np.float32
        )

    x1 = np.maximum(
        box1[0],
        boxes2[:, 0]
    )

    y1 = np.maximum(
        box1[1],
        boxes2[:, 1]
    )

    x2 = np.minimum(
        box1[2],
        boxes2[:, 2]
    )

    y2 = np.minimum(
        box1[3],
        boxes2[:, 3]
    )

    inter_w = np.maximum(
        0,
        x2 - x1
    )

    inter_h = np.maximum(
        0,
        y2 - y1
    )

    inter = inter_w * inter_h

    area1 = max(
        0,
        box1[2] - box1[0]
    ) * max(
        0,
        box1[3] - box1[1]
    )

    area2 = np.maximum(
        0,
        boxes2[:, 2] - boxes2[:, 0]
    ) * np.maximum(
        0,
        boxes2[:, 3] - boxes2[:, 1]
    )

    union = area1 + area2 - inter

    return inter / np.maximum(
        union,
        1e-12
    )


# ============================================================
# 3. Tile 位置
# ============================================================

def make_positions(
    length,
    tile_size,
    stride
):

    positions = []

    pos = 0

    while True:

        positions.append(pos)

        if pos + tile_size >= length:
            break

        next_pos = pos + stride

        if next_pos + tile_size > length:
            next_pos = length - tile_size

        if next_pos == pos:
            break

        pos = next_pos

    return sorted(
        set(positions)
    )


# ============================================================
# 4. 生成 Tiles
# ============================================================

def make_tiles(image):

    h, w = image.shape[:2]

    xs = make_positions(
        w,
        TILE_SIZE,
        STRIDE
    )

    ys = make_positions(
        h,
        TILE_SIZE,
        STRIDE
    )

    tile_images = []
    tile_infos = []

    for y in ys:

        for x in xs:

            crop = image[
                y:y + TILE_SIZE,
                x:x + TILE_SIZE
            ]

            # 理论上应该始终是 320x320
            if (
                crop.shape[0] != TILE_SIZE
                or crop.shape[1] != TILE_SIZE
            ):
                continue

            resized = cv2.resize(
                crop,
                (
                    MODEL_IMGSZ,
                    MODEL_IMGSZ
                ),
                interpolation=cv2.INTER_LINEAR
            )

            tile_images.append(
                resized
            )

            tile_infos.append(
                {
                    "x": x,
                    "y": y
                }
            )

    return tile_images, tile_infos


# ============================================================
# 5. 原图预测
# ============================================================

def predict_full_image(
    model,
    image
):

    result = model.predict(
        source=image,
        imgsz=MODEL_IMGSZ,
        conf=CONF,
        device=DEVICE,
        verbose=False
    )[0]

    predictions = []

    if result.boxes is None:
        return predictions

    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)

    for box, score, cls_id in zip(
        boxes,
        scores,
        classes
    ):

        predictions.append(
            {
                "class_id": int(cls_id),
                "confidence": float(score),
                "bbox": [
                    float(box[0]),
                    float(box[1]),
                    float(box[2]),
                    float(box[3])
                ],
                "source": "full"
            }
        )

    return predictions


# ============================================================
# 6. Tile 预测
# ============================================================

def predict_tiles(
    model,
    image
):

    tile_images, tile_infos = make_tiles(
        image
    )

    if len(tile_images) == 0:
        return []

    results = model.predict(
        source=tile_images,
        imgsz=MODEL_IMGSZ,
        conf=CONF,
        device=DEVICE,
        batch=BATCH,
        verbose=False
    )

    predictions = []

    for result, info in zip(
        results,
        tile_infos
    ):

        if result.boxes is None:
            continue

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)

        tile_x = info["x"]
        tile_y = info["y"]

        scale_x = TILE_SIZE / MODEL_IMGSZ
        scale_y = TILE_SIZE / MODEL_IMGSZ

        for box, score, cls_id in zip(
            boxes,
            scores,
            classes
        ):

            x1 = box[0] * scale_x + tile_x
            y1 = box[1] * scale_y + tile_y
            x2 = box[2] * scale_x + tile_x
            y2 = box[3] * scale_y + tile_y

            predictions.append(
                {
                    "class_id": int(cls_id),
                    "confidence": float(score),
                    "bbox": [
                        float(x1),
                        float(y1),
                        float(x2),
                        float(y2)
                    ],
                    "source": "tile"
                }
            )

    return predictions


# ============================================================
# 7. Class-aware Global NMS
# ============================================================

def global_nms(predictions):

    if len(predictions) == 0:
        return []

    result = []

    grouped = {}

    for pred in predictions:

        cls_id = pred["class_id"]

        grouped.setdefault(
            cls_id,
            []
        ).append(pred)

    for cls_id, preds in grouped.items():

        boxes = []
        scores = []

        for pred in preds:

            x1, y1, x2, y2 = pred["bbox"]

            boxes.append(
                [
                    x1,
                    y1,
                    x2 - x1,
                    y2 - y1
                ]
            )

            scores.append(
                pred["confidence"]
            )

        boxes = np.asarray(
            boxes,
            dtype=np.float32
        )

        scores = np.asarray(
            scores,
            dtype=np.float32
        )

        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(),
            scores.tolist(),
            CONF,
            NMS_IOU
        )

        if indices is None:
            continue

        indices = np.asarray(
            indices
        ).reshape(-1)

        for idx in indices:

            result.append(
                preds[int(idx)]
            )

    result.sort(
        key=lambda x: x["confidence"],
        reverse=True
    )

    return result


# ============================================================
# 8. GT 读取
# ============================================================

def load_ground_truth(
    label_path,
    image_width,
    image_height
):

    ground_truths = []

    if not os.path.exists(label_path):
        return ground_truths

    with open(
        label_path,
        "r",
        encoding="utf-8"
    ) as f:

        lines = f.readlines()

    for line in lines:

        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) < 5:
            continue

        cls_id = int(parts[0])

        x_center = float(parts[1]) * image_width
        y_center = float(parts[2]) * image_height
        width = float(parts[3]) * image_width
        height = float(parts[4]) * image_height

        x1 = x_center - width / 2
        y1 = y_center - height / 2
        x2 = x_center + width / 2
        y2 = y_center + height / 2

        ground_truths.append(
            {
                "class_id": cls_id,
                "bbox": [
                    x1,
                    y1,
                    x2,
                    y2
                ]
            }
        )

    return ground_truths


# ============================================================
# 9. Test 集预测
# ============================================================

def collect_test_predictions():

    print()
    print("=" * 70)
    print("Exp8 Hybrid Test 推理")
    print("=" * 70)

    print(
        f"模型: {MODEL_PATH}"
    )

    print(
        f"测试图片: {IMAGE_DIR}"
    )

    print(
        f"输出目录: {OUTPUT_DIR}"
    )

    print(
        f"Tile: {TILE_SIZE}x{TILE_SIZE}"
    )

    print(
        f"Overlap: {OVERLAP}"
    )

    print(
        f"Stride: {STRIDE}"
    )

    print(
        f"Model imgsz: {MODEL_IMGSZ}"
    )

    print(
        f"Conf: {CONF}"
    )

    print(
        f"NMS IoU: {NMS_IOU}"
    )

    print("=" * 70)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    model = YOLO(
        MODEL_PATH
    )

    image_files = []

    for name in os.listdir(IMAGE_DIR):

        lower = name.lower()

        if lower.endswith(
            (
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".tif",
                ".tiff"
            )
        ):

            image_files.append(
                os.path.join(
                    IMAGE_DIR,
                    name
                )
            )

    image_files.sort()

    print(
        f"Test 图片数量: {len(image_files)}"
    )

    all_predictions = []

    for idx, image_path in enumerate(
        image_files,
        start=1
    ):

        image = imread_unicode(
            image_path
        )

        if image is None:

            print(
                f"[WARNING] 无法读取: {image_path}"
            )

            continue

        h, w = image.shape[:2]

        # ------------------------------
        # 原图
        # ------------------------------

        full_predictions = predict_full_image(
            model,
            image
        )

        # ------------------------------
        # Tiles
        # ------------------------------

        tile_predictions = predict_tiles(
            model,
            image
        )

        # ------------------------------
        # 合并
        # ------------------------------

        merged = (
            full_predictions
            + tile_predictions
        )

        final_predictions = global_nms(
            merged
        )

        image_name = os.path.basename(
            image_path
        )

        label_name = os.path.splitext(
            image_name
        )[0] + ".txt"

        label_path = os.path.join(
            LABEL_DIR,
            label_name
        )

        ground_truths = load_ground_truth(
            label_path,
            w,
            h
        )

        all_predictions.append(
            {
                "image": image_name,
                "width": int(w),
                "height": int(h),
                "predictions": final_predictions,
                "ground_truths": ground_truths
            }
        )

        if (
            idx == 1
            or idx % 25 == 0
            or idx == len(image_files)
        ):

            print(
                f"[{idx:4d}/{len(image_files):4d}] "
                f"{image_name} | "
                f"full={len(full_predictions)} | "
                f"tile={len(tile_predictions)} | "
                f"final={len(final_predictions)} | "
                f"GT={len(ground_truths)}"
            )

    # JSON
    with open(
        PRED_JSON,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            all_predictions,
            f,
            ensure_ascii=False,
            indent=2
        )

    # CSV
    with open(
        PRED_CSV,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            [
                "image",
                "class_id",
                "class_name",
                "confidence",
                "x1",
                "y1",
                "x2",
                "y2",
                "source"
            ]
        )

        for item in all_predictions:

            image_name = item["image"]

            for pred in item["predictions"]:

                box = pred["bbox"]

                cls_id = pred["class_id"]

                writer.writerow(
                    [
                        image_name,
                        cls_id,
                        CLASS_NAMES.get(
                            cls_id,
                            str(cls_id)
                        ),
                        pred["confidence"],
                        box[0],
                        box[1],
                        box[2],
                        box[3],
                        pred["source"]
                    ]
                )

    print()
    print(
        f"预测 JSON 已保存:"
    )

    print(
        PRED_JSON
    )

    print(
        f"预测 CSV 已保存:"
    )

    print(
        PRED_CSV
    )

    return all_predictions


# ============================================================
# 10. 计算 AP
# ============================================================

def compute_ap(
    recall,
    precision
):

    recall = np.asarray(
        recall,
        dtype=np.float64
    )

    precision = np.asarray(
        precision,
        dtype=np.float64
    )

    if len(recall) == 0:
        return 0.0

    # 添加边界
    mrec = np.concatenate(
        (
            [0.0],
            recall,
            [1.0]
        )
    )

    mpre = np.concatenate(
        (
            [1.0],
            precision,
            [0.0]
        )
    )

    # precision envelope
    for i in range(
        len(mpre) - 1,
        0,
        -1
    ):

        mpre[i - 1] = max(
            mpre[i - 1],
            mpre[i]
        )

    # 101-point interpolation
    x = np.linspace(
        0,
        1,
        101
    )

    ap = np.trapezoid(
        np.interp(
            x,
            mrec,
            mpre
        ),
        x
    )

    return float(ap)


# ============================================================
# 11. 匹配预测与 GT
# ============================================================

def match_predictions(
    predictions,
    ground_truths,
    class_id,
    iou_threshold
):

    preds = [
        p for p in predictions
        if p["class_id"] == class_id
        and p["confidence"] >= CONF
    ]

    gts = [
        g for g in ground_truths
        if g["class_id"] == class_id
    ]

    # 按 confidence 降序
    preds.sort(
        key=lambda x: x["confidence"],
        reverse=True
    )

    matched_gt = set()

    records = []

    tp = 0
    fp = 0

    for pred in preds:

        pred_box = np.asarray(
            pred["bbox"],
            dtype=np.float32
        )

        best_iou = 0.0
        best_gt_idx = -1

        for gt_idx, gt in enumerate(gts):

            if gt_idx in matched_gt:
                continue

            gt_box = np.asarray(
                gt["bbox"],
                dtype=np.float32
            )

            iou = float(
                box_iou_np(
                    pred_box,
                    np.asarray(
                        [gt_box]
                    )
                )[0]
            )

            if iou > best_iou:

                best_iou = iou
                best_gt_idx = gt_idx

        if (
            best_gt_idx >= 0
            and best_iou >= iou_threshold
        ):

            matched_gt.add(
                best_gt_idx
            )

            tp += 1

            records.append(
                {
                    "confidence": pred["confidence"],
                    "tp": 1,
                    "fp": 0
                }
            )

        else:

            fp += 1

            records.append(
                {
                    "confidence": pred["confidence"],
                    "tp": 0,
                    "fp": 1
                }
            )

    fn = len(gts) - tp

    return (
        records,
        tp,
        fp,
        fn,
        len(gts)
    )


# ============================================================
# 12. 单类别单 IoU 评估
# ============================================================

def evaluate_class_iou(
    predictions,
    ground_truths,
    class_id,
    iou_threshold
):

    (
        records,
        tp,
        fp,
        fn,
        gt_count
    ) = match_predictions(
        predictions,
        ground_truths,
        class_id,
        iou_threshold
    )

    if gt_count == 0:

        return {
            "precision": 0.0,
            "recall": 0.0,
            "ap": 0.0,
            "tp": 0,
            "fp": fp,
            "fn": fn,
            "gt": gt_count
        }

    if len(records) == 0:

        return {
            "precision": 0.0,
            "recall": 0.0,
            "ap": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": gt_count,
            "gt": gt_count
        }

    tp_array = np.array(
        [
            r["tp"]
            for r in records
        ],
        dtype=np.float64
    )

    fp_array = np.array(
        [
            r["fp"]
            for r in records
        ],
        dtype=np.float64
    )

    confidence_array = np.array(
        [
            r["confidence"]
            for r in records
        ],
        dtype=np.float64
    )

    # 已经按 confidence 排序
    cumulative_tp = np.cumsum(
        tp_array
    )

    cumulative_fp = np.cumsum(
        fp_array
    )

    recall_curve = (
        cumulative_tp
        / max(
            gt_count,
            1
        )
    )

    precision_curve = (
        cumulative_tp
        /
        np.maximum(
            cumulative_tp
            + cumulative_fp,
            1e-12
        )
    )

    ap = compute_ap(
        recall_curve,
        precision_curve
    )

    # 这里使用最后一个 confidence >= CONF 的点
    # 作为固定 CONF=0.001 下的 Precision / Recall
    final_tp = int(
        cumulative_tp[-1]
    )

    final_fp = int(
        cumulative_fp[-1]
    )

    final_fn = (
        gt_count
        - final_tp
    )

    precision = (
        final_tp
        /
        max(
            final_tp + final_fp,
            1
        )
    )

    recall = (
        final_tp
        /
        max(
            gt_count,
            1
        )
    )

    return {
        "precision": float(precision),
        "recall": float(recall),
        "ap": float(ap),
        "tp": final_tp,
        "fp": final_fp,
        "fn": final_fn,
        "gt": gt_count
    }


# ============================================================
# 13. 全部类别评估
# ============================================================
def evaluate_dataset_class(
    image_predictions,
    image_ground_truths,
    class_id,
    iou_threshold
):

    all_records = []

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_gt = 0

    # ========================================================
    # 对每一张图片分别进行匹配
    # ========================================================

    for predictions, ground_truths in zip(
        image_predictions,
        image_ground_truths
    ):

        (
            records,
            tp,
            fp,
            fn,
            gt_count
        ) = match_predictions(
            predictions,
            ground_truths,
            class_id,
            iou_threshold
        )

        all_records.extend(
            records
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_gt += gt_count

    # ========================================================
    # 没有 GT
    # ========================================================

    if total_gt == 0:

        return {
            "precision": 0.0,
            "recall": 0.0,
            "ap": 0.0,
            "tp": 0,
            "fp": total_fp,
            "fn": 0,
            "gt": 0
        }

    # ========================================================
    # 没有预测
    # ========================================================

    if len(all_records) == 0:

        return {
            "precision": 0.0,
            "recall": 0.0,
            "ap": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": total_gt,
            "gt": total_gt
        }

    # ========================================================
    # 非常重要：
    # AP 必须把整个数据集所有预测放在一起，
    # 再按照 confidence 从高到低排序。
    # ========================================================

    all_records.sort(
        key=lambda x: x["confidence"],
        reverse=True
    )

    tp_array = np.array(
        [
            r["tp"]
            for r in all_records
        ],
        dtype=np.float64
    )

    fp_array = np.array(
        [
            r["fp"]
            for r in all_records
        ],
        dtype=np.float64
    )

    cumulative_tp = np.cumsum(
        tp_array
    )

    cumulative_fp = np.cumsum(
        fp_array
    )

    recall_curve = (
        cumulative_tp
        /
        max(
            total_gt,
            1
        )
    )

    precision_curve = (
        cumulative_tp
        /
        np.maximum(
            cumulative_tp
            + cumulative_fp,
            1e-12
        )
    )

    ap = compute_ap(
        recall_curve,
        precision_curve
    )

    # ========================================================
    # CONF=0.001 下最终 P/R
    # ========================================================

    precision = (
        total_tp
        /
        max(
            total_tp + total_fp,
            1
        )
    )

    recall = (
        total_tp
        /
        max(
            total_gt,
            1
        )
    )

    return {
        "precision": float(precision),
        "recall": float(recall),
        "ap": float(ap),
        "tp": int(total_tp),
        "fp": int(total_fp),
        "fn": int(total_fn),
        "gt": int(total_gt)
    }
def evaluate_all(
    all_predictions
):

    print()
    print("=" * 70)
    print("开始评估 Exp8 Test")
    print("=" * 70)

    # ========================================================
    # 将每张图片的预测和 GT 分开保存
    # ========================================================

    image_predictions = []
    image_ground_truths = []

    for item in all_predictions:

        image_predictions.append(
            item["predictions"]
        )

        image_ground_truths.append(
            item["ground_truths"]
        )

    results = {}

    # ========================================================
    # 每个类别分别评估
    # ========================================================

    for class_id in range(
        NUM_CLASSES
    ):

        class_name = CLASS_NAMES[
            class_id
        ]

        print()
        print(
            f"评估类别: {class_name}"
        )

        # ----------------------------------------------------
        # IoU = 0.50
        # ----------------------------------------------------

        result_50 = evaluate_dataset_class(
            image_predictions,
            image_ground_truths,
            class_id,
            0.50
        )

        # ----------------------------------------------------
        # IoU = 0.50:0.95
        # ----------------------------------------------------

        aps = []

        for iou_threshold in IOU_THRESHOLDS:

            result = evaluate_dataset_class(
                image_predictions,
                image_ground_truths,
                class_id,
                float(iou_threshold)
            )

            aps.append(
                result["ap"]
            )

        map50 = result_50["ap"]

        map50_95 = float(
            np.mean(aps)
        )

        precision = result_50[
            "precision"
        ]

        recall = result_50[
            "recall"
        ]

        tp = result_50["tp"]
        fp = result_50["fp"]
        fn = result_50["fn"]
        gt = result_50["gt"]

        gt_recall = (
            tp / gt
            if gt > 0
            else 0.0
        )

        results[
            class_name
        ] = {
            "class_id": class_id,
            "precision": float(precision),
            "recall": float(recall),
            "mAP50": float(map50),
            "mAP50-95": float(map50_95),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "gt": int(gt),
            "gt_recall": float(gt_recall)
        }

        print(
            f"  GT        = {gt}"
        )

        print(
            f"  TP        = {tp}"
        )

        print(
            f"  FP        = {fp}"
        )

        print(
            f"  FN        = {fn}"
        )

        print(
            f"  Precision = {precision:.4f}"
        )

        print(
            f"  Recall    = {recall:.4f}"
        )

        print(
            f"  mAP50     = {map50:.4f}"
        )

        print(
            f"  mAP50-95  = {map50_95:.4f}"
        )

        print(
            f"  GT Recall = {gt_recall:.4f}"
        )

    # ========================================================
    # 全类别汇总
    # ========================================================

    all_gt = sum(
        r["gt"]
        for r in results.values()
    )

    all_tp = sum(
        r["tp"]
        for r in results.values()
    )

    all_fp = sum(
        r["fp"]
        for r in results.values()
    )

    all_fn = sum(
        r["fn"]
        for r in results.values()
    )

    all_precision = (
        all_tp
        /
        max(
            all_tp + all_fp,
            1
        )
    )

    all_recall = (
        all_tp
        /
        max(
            all_gt,
            1
        )
    )

    all_map50 = float(
        np.mean(
            [
                r["mAP50"]
                for r in results.values()
            ]
        )
    )

    all_map50_95 = float(
        np.mean(
            [
                r["mAP50-95"]
                for r in results.values()
            ]
        )
    )

    results["all"] = {
        "class_id": -1,
        "precision": float(all_precision),
        "recall": float(all_recall),
        "mAP50": float(all_map50),
        "mAP50-95": float(all_map50_95),
        "tp": int(all_tp),
        "fp": int(all_fp),
        "fn": int(all_fn),
        "gt": int(all_gt),
        "gt_recall": float(all_recall)
    }

    return results

# ============================================================
# 14. 保存 metrics
# ============================================================

def save_metrics(
    results
):

    with open(
        METRICS_JSON,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            ensure_ascii=False,
            indent=2
        )

    with open(
        METRICS_CSV,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            [
                "class",
                "class_id",
                "precision",
                "recall",
                "mAP50",
                "mAP50-95",
                "TP",
                "FP",
                "FN",
                "GT",
                "GT_recall"
            ]
        )

        order = [
            "all",
            "bird_drop",
            "cracked",
            "dusty",
            "panel"
        ]

        for name in order:

            r = results[name]

            writer.writerow(
                [
                    name,
                    r["class_id"],
                    r["precision"],
                    r["recall"],
                    r["mAP50"],
                    r["mAP50-95"],
                    r["tp"],
                    r["fp"],
                    r["fn"],
                    r["gt"],
                    r["gt_recall"]
                ]
            )

    print()
    print(
        f"Metrics JSON 已保存:"
    )

    print(
        METRICS_JSON
    )

    print(
        f"Metrics CSV 已保存:"
    )

    print(
        METRICS_CSV
    )


# ============================================================
# 15. 打印最终表格
# ============================================================

def print_final_table(
    results
):

    print()
    print()
    print("=" * 90)
    print("Exp8 Hybrid — Test 标准评估结果")
    print("=" * 90)

    print(
        f"{'Class':<15}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'mAP50':>12}"
        f"{'mAP50-95':>14}"
        f"{'GT Recall':>14}"
    )

    print("-" * 90)

    order = [
        "all",
        "bird_drop",
        "cracked",
        "dusty",
        "panel"
    ]

    for name in order:

        r = results[name]

        print(
            f"{name:<15}"
            f"{r['precision']:>12.4f}"
            f"{r['recall']:>12.4f}"
            f"{r['mAP50']:>12.4f}"
            f"{r['mAP50-95']:>14.4f}"
            f"{r['gt_recall']:>14.4f}"
        )

    print("=" * 90)

    cracked = results[
        "cracked"
    ]

    print()
    print(
        "Cracked 专项:"
    )

    print(
        f"GT  = {cracked['gt']}"
    )

    print(
        f"TP  = {cracked['tp']}"
    )

    print(
        f"FP  = {cracked['fp']}"
    )

    print(
        f"FN  = {cracked['fn']}"
    )

    print(
        f"GT Recall = "
        f"{cracked['gt_recall']:.4f}"
        f" ({cracked['gt_recall'] * 100:.2f}%)"
    )

    print()
    print(
        "说明："
    )

    print(
        "Exp8 使用 Exp3 YOLOv8s 权重进行 "
        "Full + Tile Hybrid 推理。"
    )

    print(
        "Tile = 320x320，Overlap = 20%，"
        "Stride = 256，Tile resize = 640。"
    )

    print(
        "全图与 Tile 预测合并后进行 class-aware NMS，"
        f"NMS IoU = {NMS_IOU}。"
    )

    print(
        f"预测置信度阈值 CONF = {CONF}。"
    )

    print(
        "这里的 GT Recall 是 IoU=0.50 下，"
        "最终匹配 TP / GT。"
    )

    print()
    print(
        "注意：由于 Exp8 是自定义 Hybrid 推理流程，"
        "其结果不是直接由 `yolo detect val` 产生。"
    )

    print(
        "因此这里的指标用于与 Exp3/Exp6 做实验对比时，"
        "应同时记录评估方法。"
    )


# ============================================================
# 16. 主程序
# ============================================================

def main():

    print()
    print("=" * 70)
    print("evaluate_exp8_test.py START")
    print("=" * 70)

    print(
        "如果看到这行，说明 main() 已正常执行。"
    )

    print()

    # --------------------------------------------------------
    # 检查路径
    # --------------------------------------------------------

    if not os.path.exists(MODEL_PATH):

        raise FileNotFoundError(
            f"模型不存在:\n{MODEL_PATH}"
        )

    if not os.path.exists(IMAGE_DIR):

        raise FileNotFoundError(
            f"Test 图片目录不存在:\n{IMAGE_DIR}"
        )

    if not os.path.exists(LABEL_DIR):

        raise FileNotFoundError(
            f"Test 标签目录不存在:\n{LABEL_DIR}"
        )

    # --------------------------------------------------------
    # 读取已有预测，避免重复推理
    # --------------------------------------------------------

    if os.path.exists(PRED_JSON):

        print(
            "发现已有 predictions.json，直接读取，不再重新推理："
        )
        print(PRED_JSON)

        with open(
            PRED_JSON,
            "r",
            encoding="utf-8"
        ) as f:

            all_predictions = json.load(f)

        print()
        print("JSON 读取成功")
        print(
            "all_predictions 类型：",
            type(all_predictions)
        )
        print(
            "all_predictions 数量：",
            len(all_predictions)
        )

        if len(all_predictions) > 0:

            print(
                "第一条数据类型：",
                type(all_predictions[0])
            )

            print(
                "第一条数据图片：",
                all_predictions[0].get("image", "未知")
            )

            print(
                "第一条预测数量：",
                len(
                    all_predictions[0].get(
                        "predictions",
                        []
                    )
                )
            )

            print(
                "第一条 GT 数量：",
                len(
                    all_predictions[0].get(
                        "ground_truths",
                        []
                    )
                )
            )

    else:

        print(
            "未发现已有 predictions.json，"
            "开始执行 Test 推理……"
        )

        all_predictions = collect_test_predictions()

        print()
        print("推理完成")
        print(
            "all_predictions 数量：",
            len(all_predictions)
        )

    # --------------------------------------------------------
    # 开始评估
    # --------------------------------------------------------

    print()
    print("准备进入 evaluate_all()")

    results = evaluate_all(
        all_predictions
    )

    print()
    print("evaluate_all() 执行完成")

    # --------------------------------------------------------
    # 保存指标
    # --------------------------------------------------------

    save_metrics(
        results
    )

    print()
    print("save_metrics() 执行完成")

    # --------------------------------------------------------
    # 打印最终表格
    # --------------------------------------------------------

    print_final_table(
        results
    )

    print()
    print("程序执行结束")


# ============================================================
# 程序入口
# ============================================================

if __name__ == "__main__":
    main()