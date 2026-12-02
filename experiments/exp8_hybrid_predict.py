from pathlib import Path
import os
import json
import csv
import cv2
import numpy as np
from ultralytics import YOLO

from _imageio import imread_unicode


# ============================================================
# 配置
# ============================================================

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    r"runs\detect\runs\yolov8s_exp3_capacity\weights\best.pt"
)

IMAGE_DIR = os.path.join(
    PROJECT_ROOT,
    r"dataset\processed\v1_clean\valid\images"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    r"runs\detect\runs\yolov8s_exp8_hybrid"
)

PRED_JSON = os.path.join(
    OUTPUT_DIR,
    "predictions.json"
)

PRED_CSV = os.path.join(
    OUTPUT_DIR,
    "predictions.csv"
)


# ============================================================
# 参数
# ============================================================

TILE_SIZE = 320
OVERLAP = 0.20
STRIDE = int(TILE_SIZE * (1 - OVERLAP))

MODEL_IMGSZ = 640

CONF = 0.001

NMS_IOU = 0.50

DEVICE = 0

# tile batch
BATCH = 8


# ============================================================
# tile位置
# ============================================================

def make_positions(length, tile_size, stride):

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

    return sorted(set(positions))


# ============================================================
# 生成tiles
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

    tiles = []

    for y in ys:
        for x in xs:

            tile = image[
                y:y + TILE_SIZE,
                x:x + TILE_SIZE
            ]

            tile_resized = cv2.resize(
                tile,
                (MODEL_IMGSZ, MODEL_IMGSZ),
                interpolation=cv2.INTER_LINEAR
            )

            tiles.append({
                "image": tile_resized,
                "x": x,
                "y": y
            })

    return tiles


# ============================================================
# Class-aware NMS
# ============================================================

def global_nms(predictions):

    if not predictions:
        return []

    result = []

    class_ids = sorted(
        set(
            int(p["class_id"])
            for p in predictions
        )
    )

    for cls in class_ids:

        cls_preds = [
            p for p in predictions
            if int(p["class_id"]) == cls
        ]

        boxes = np.array([
            [
                p["x1"],
                p["y1"],
                p["x2"],
                p["y2"]
            ]
            for p in cls_preds
        ], dtype=np.float32)

        scores = np.array([
            p["conf"]
            for p in cls_preds
        ], dtype=np.float32)

        boxes_xywh = boxes.copy()

        boxes_xywh[:, 2] -= boxes_xywh[:, 0]
        boxes_xywh[:, 3] -= boxes_xywh[:, 1]

        indices = cv2.dnn.NMSBoxes(
            boxes_xywh.tolist(),
            scores.tolist(),
            CONF,
            NMS_IOU
        )

        if len(indices) == 0:
            continue

        indices = np.array(
            indices
        ).reshape(-1)

        for idx in indices:

            result.append(
                cls_preds[int(idx)]
            )

    return result


# ============================================================
# Full-image预测
# ============================================================

def predict_full_image(model, image, image_name):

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

    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()

    for box, conf, cls_id in zip(
        xyxy,
        confs,
        classes
    ):

        x1, y1, x2, y2 = box

        predictions.append({
            "image": image_name,
            "source": "full",
            "x1": float(x1),
            "y1": float(y1),
            "x2": float(x2),
            "y2": float(y2),
            "conf": float(conf),
            "class_id": int(cls_id)
        })

    return predictions


# ============================================================
# Tile预测
# ============================================================

def predict_tiles(model, image, image_name):

    tiles = make_tiles(image)

    tile_images = [
        t["image"]
        for t in tiles
    ]

    results = model.predict(
        source=tile_images,
        imgsz=MODEL_IMGSZ,
        conf=CONF,
        device=DEVICE,
        batch=BATCH,
        verbose=False
    )

    predictions = []

    scale_x = TILE_SIZE / MODEL_IMGSZ
    scale_y = TILE_SIZE / MODEL_IMGSZ

    h, w = image.shape[:2]

    for tile_info, result in zip(
        tiles,
        results
    ):

        tile_x = tile_info["x"]
        tile_y = tile_info["y"]

        if result.boxes is None:
            continue

        xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()

        for box, conf, cls_id in zip(
            xyxy,
            confs,
            classes
        ):

            x1, y1, x2, y2 = box

            # 640 tile坐标 -> 320 tile坐标
            x1 *= scale_x
            x2 *= scale_x

            y1 *= scale_y
            y2 *= scale_y

            # 加回原图位置
            x1 += tile_x
            x2 += tile_x

            y1 += tile_y
            y2 += tile_y

            # 限制到原图
            x1 = max(0, min(w, x1))
            x2 = max(0, min(w, x2))
            y1 = max(0, min(h, y1))
            y2 = max(0, min(h, y2))

            if x2 <= x1 or y2 <= y1:
                continue

            predictions.append({
                "image": image_name,
                "source": "tile",
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "conf": float(conf),
                "class_id": int(cls_id)
            })

    return predictions


# ============================================================
# 主程序
# ============================================================

def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    print("=" * 70)
    print("Exp8 Hybrid Inference")
    print("=" * 70)

    print("模型：", MODEL_PATH)
    print("验证集：", IMAGE_DIR)
    print("输出：", OUTPUT_DIR)

    print()
    print("Full image : 640")
    print("Tile       : 320")
    print("Tile input : 640")
    print("Overlap    :", OVERLAP)
    print("Stride     :", STRIDE)
    print("Conf       :", CONF)
    print("NMS IoU    :", NMS_IOU)
    print("Batch      :", BATCH)

    # --------------------------------------------------------
    # 加载模型
    # --------------------------------------------------------

    print("\n加载模型...")

    model = YOLO(
        MODEL_PATH
    )

    # --------------------------------------------------------
    # 图片
    # --------------------------------------------------------

    image_files = sorted([
        name
        for name in os.listdir(IMAGE_DIR)
        if name.lower().endswith(
            (
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp"
            )
        )
    ])

    print(
        f"验证集图片数量：{len(image_files)}"
    )

    # --------------------------------------------------------
    # 推理
    # --------------------------------------------------------

    all_predictions = []

    total_tiles = 0

    for i, image_name in enumerate(
        image_files,
        start=1
    ):

        image_path = os.path.join(
            IMAGE_DIR,
            image_name
        )

        image = imread_unicode(
            image_path
        )

        if image is None:
            print(
                "[警告] 无法读取：",
                image_path
            )
            continue

        # ==============================
        # Full
        # ==============================

        full_preds = predict_full_image(
            model,
            image,
            image_name
        )

        # ==============================
        # Tiles
        # ==============================

        tiles = make_tiles(
            image
        )

        total_tiles += len(tiles)

        tile_preds = predict_tiles(
            model,
            image,
            image_name
        )

        # ==============================
        # 合并
        # ==============================

        combined = (
            full_preds
            +
            tile_preds
        )

        final_preds = global_nms(
            combined
        )

        all_predictions.extend(
            final_preds
        )

        if (
            i % 50 == 0
            or
            i == len(image_files)
        ):

            print(
                f"[{i}/{len(image_files)}] "
                f"full={len(full_preds)} "
                f"tile={len(tile_preds)} "
                f"final={len(final_preds)} "
                f"累积={len(all_predictions)}"
            )

    # --------------------------------------------------------
    # JSON
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    fieldnames = [
        "image",
        "source",
        "x1",
        "y1",
        "x2",
        "y2",
        "conf",
        "class_id"
    ]

    with open(
        PRED_CSV,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            all_predictions
        )

    # --------------------------------------------------------
    # 完成
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("Exp8 完成")
    print("=" * 70)

    print(
        "Images      :",
        len(image_files)
    )

    print(
        "Total tiles :",
        total_tiles
    )

    print(
        "Predictions :",
        len(all_predictions)
    )

    print("\nJSON：")
    print(PRED_JSON)

    print("\nCSV：")
    print(PRED_CSV)

    print("=" * 70)


if __name__ == "__main__":
    main()