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
    r"runs\detect\runs\yolov8s_exp7_tiled_320"
)

PRED_JSON = os.path.join(OUTPUT_DIR, "predictions.json")
PRED_CSV = os.path.join(OUTPUT_DIR, "predictions.csv")


# 原图 640x640
# 切成 320x320
TILE_SIZE = 320

# 20% overlap
OVERLAP = 0.20

# stride = 320 * (1 - 0.20) = 256
STRIDE = int(TILE_SIZE * (1 - OVERLAP))

# 每个 tile 放大到 640x640 后送入模型
MODEL_IMGSZ = 640

# 保留低置信度候选，方便后续 GT-level 分析
CONF = 0.001

# 全局 class-aware NMS
NMS_IOU = 0.50

# GPU
DEVICE = 0

# 一次推理多少 tile
BATCH = 8


# ============================================================
# 切片函数
# ============================================================

def make_positions(length, tile_size, stride):
    """
    生成某一个方向上的 tile 起点。
    保证最后一定覆盖到边缘。
    """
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


def make_tiles(image):
    """
    把 640x640 原图切成 320x320 tile。
    对 640x640 图像，在 20% overlap 下会得到 3x3 = 9 个 tile。
    """

    h, w = image.shape[:2]

    xs = make_positions(w, TILE_SIZE, STRIDE)
    ys = make_positions(h, TILE_SIZE, STRIDE)

    tiles = []

    for y in ys:
        for x in xs:

            tile = image[
                y:y + TILE_SIZE,
                x:x + TILE_SIZE
            ]

            # tile -> 640x640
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
# 全局 NMS
# ============================================================

def global_nms(predictions, iou_threshold=0.5):
    """
    predictions:
        [
            {
                "x1": ...,
                "y1": ...,
                "x2": ...,
                "y2": ...,
                "conf": ...,
                "class_id": ...
            },
            ...
        ]

    对不同类别分别做 NMS。
    """

    if not predictions:
        return []

    result = []

    class_ids = sorted(
        set(int(p["class_id"]) for p in predictions)
    )

    for cls in class_ids:

        cls_preds = [
            p for p in predictions
            if int(p["class_id"]) == cls
        ]

        if not cls_preds:
            continue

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

        # xyxy -> x,y,w,h
        boxes_xywh = boxes.copy()
        boxes_xywh[:, 2] -= boxes_xywh[:, 0]
        boxes_xywh[:, 3] -= boxes_xywh[:, 1]

        indices = cv2.dnn.NMSBoxes(
            boxes_xywh.tolist(),
            scores.tolist(),
            CONF,
            iou_threshold
        )

        if len(indices) == 0:
            continue

        indices = np.array(indices).reshape(-1)

        for idx in indices:
            result.append(cls_preds[int(idx)])

    return result


# ============================================================
# 单张图片推理
# ============================================================

def predict_one_image(model, image_path):

    image = imread_unicode(image_path)

    if image is None:
        print(f"[警告] 无法读取：{image_path}")
        return []

    h, w = image.shape[:2]

    tiles = make_tiles(image)

    print(
        f"{os.path.basename(image_path)} "
        f"{w}x{h} tiles={len(tiles)}"
    )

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

    all_predictions = []

    scale_x = TILE_SIZE / MODEL_IMGSZ
    scale_y = TILE_SIZE / MODEL_IMGSZ

    for tile_info, result in zip(tiles, results):

        tile_x = tile_info["x"]
        tile_y = tile_info["y"]

        if result.boxes is None:
            continue

        boxes = result.boxes

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy()

        for box, conf, cls_id in zip(
            xyxy,
            confs,
            classes
        ):

            x1, y1, x2, y2 = box

            # 从 640x640 tile 坐标
            # 映射回 320x320 原 tile
            x1 *= scale_x
            x2 *= scale_x
            y1 *= scale_y
            y2 *= scale_y

            # 加回 tile 在原图中的偏移
            x1 += tile_x
            x2 += tile_x
            y1 += tile_y
            y2 += tile_y

            # 限制在原图范围内
            x1 = max(0, min(w, x1))
            x2 = max(0, min(w, x2))
            y1 = max(0, min(h, y1))
            y2 = max(0, min(h, y2))

            if x2 <= x1 or y2 <= y1:
                continue

            all_predictions.append({
                "image": os.path.basename(image_path),
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "conf": float(conf),
                "class_id": int(cls_id)
            })

    # 全局 class-aware NMS
    final_predictions = global_nms(
        all_predictions,
        NMS_IOU
    )

    return final_predictions


# ============================================================
# 主程序
# ============================================================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("Exp7 Tiled Inference")
    print("=" * 70)

    print("模型：", MODEL_PATH)
    print("验证集：", IMAGE_DIR)
    print("输出：", OUTPUT_DIR)

    print()
    print(f"Tile size : {TILE_SIZE}")
    print(f"Overlap   : {OVERLAP}")
    print(f"Stride    : {STRIDE}")
    print(f"Input     : {MODEL_IMGSZ}")
    print(f"Conf      : {CONF}")
    print(f"NMS IoU   : {NMS_IOU}")
    print(f"Batch     : {BATCH}")
    print("=" * 70)

    # --------------------------------------------------------
    # 加载模型
    # --------------------------------------------------------

    print("\n加载模型...")

    model = YOLO(MODEL_PATH)

    # --------------------------------------------------------
    # 获取图片
    # --------------------------------------------------------

    image_files = []

    for name in os.listdir(IMAGE_DIR):

        if name.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp")
        ):
            image_files.append(name)

    image_files.sort()

    print(f"验证集图片数量：{len(image_files)}")

    # --------------------------------------------------------
    # 推理
    # --------------------------------------------------------

    all_predictions = []

    total_tiles = 0

    for i, filename in enumerate(image_files, start=1):

        image_path = os.path.join(
            IMAGE_DIR,
            filename
        )

        image = imread_unicode(image_path)

        if image is None:
            continue

        tiles = make_tiles(image)

        total_tiles += len(tiles)

        preds = predict_one_image(
            model,
            image_path
        )

        all_predictions.extend(preds)

        if i % 50 == 0 or i == len(image_files):

            print(
                f"[{i}/{len(image_files)}] "
                f"累积 predictions={len(all_predictions)}"
            )

    # --------------------------------------------------------
    # 保存 JSON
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
    # 保存 CSV
    # --------------------------------------------------------

    fieldnames = [
        "image",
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
    # 总结
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("Exp7 完成")
    print("=" * 70)

    print(f"Images processed : {len(image_files)}")
    print(f"Total tiles      : {total_tiles}")
    print(f"Predictions      : {len(all_predictions)}")

    print()
    print("JSON：")
    print(PRED_JSON)

    print()
    print("CSV：")
    print(PRED_CSV)

    print("=" * 70)


# ============================================================
# 关键：只有直接运行本脚本时才执行 main()
# import exp7_tiled_predict 时不会自动跑 950 张图片
# ============================================================

if __name__ == "__main__":
    main()