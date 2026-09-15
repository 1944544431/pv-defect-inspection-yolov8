import os
import csv
import argparse
import cv2
import numpy as np
from ultralytics import YOLO


# ============================================================
# 默认配置
# ============================================================

PROJECT_ROOT = r"D:\Other\pv-defect-inspection-yolov8"

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    r"runs\detect\runs\yolov8s_exp3_capacity\weights\best.pt"
)

DEFAULT_OUTPUT = os.path.join(
    PROJECT_ROOT,
    "prediction_results"
)

TILE_SIZE = 320
OVERLAP = 0.20
STRIDE = int(TILE_SIZE * (1 - OVERLAP))

MODEL_IMGSZ = 640
NMS_IOU = 0.50
DEVICE = 0


# ============================================================
# Tile位置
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
# 生成Tile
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

def class_aware_nms(predictions, conf_threshold, iou_threshold):

    if not predictions:
        return []

    final_predictions = []

    class_ids = sorted(
        set(
            int(p["class_id"])
            for p in predictions
        )
    )

    for cls_id in class_ids:

        cls_preds = [
            p for p in predictions
            if int(p["class_id"]) == cls_id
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

        # 只让正式阈值以上的框进入NMS
        keep = scores >= conf_threshold

        if not np.any(keep):
            continue

        boxes = boxes[keep]
        scores = scores[keep]

        filtered_preds = [
            p for p, k in zip(cls_preds, keep)
            if k
        ]

        boxes_xywh = boxes.copy()
        boxes_xywh[:, 2] -= boxes_xywh[:, 0]
        boxes_xywh[:, 3] -= boxes_xywh[:, 1]

        indices = cv2.dnn.NMSBoxes(
            boxes_xywh.tolist(),
            scores.tolist(),
            conf_threshold,
            iou_threshold
        )

        if len(indices) == 0:
            continue

        indices = np.array(
            indices
        ).reshape(-1)

        for idx in indices:
            final_predictions.append(
                filtered_preds[int(idx)]
            )

    return final_predictions


# ============================================================
# Full-image预测
# ============================================================

def predict_full(
    model,
    image,
    image_name,
    conf
):

    result = model.predict(
        source=image,
        imgsz=MODEL_IMGSZ,
        conf=conf,
        device=DEVICE,
        verbose=False
    )[0]

    predictions = []

    if result.boxes is None:
        return predictions

    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()

    for box, score, cls_id in zip(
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
            "conf": float(score),
            "class_id": int(cls_id)
        })

    return predictions


# ============================================================
# Tile预测
# ============================================================

def predict_tiles(
    model,
    image,
    image_name,
    conf,
    batch
):

    tiles = make_tiles(image)

    tile_images = [
        t["image"]
        for t in tiles
    ]

    results = model.predict(
        source=tile_images,
        imgsz=MODEL_IMGSZ,
        conf=conf,
        device=DEVICE,
        batch=batch,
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

        for box, score, cls_id in zip(
            xyxy,
            confs,
            classes
        ):

            x1, y1, x2, y2 = box

            # 640x640 tile -> 320x320原tile
            x1 *= scale_x
            x2 *= scale_x
            y1 *= scale_y
            y2 *= scale_y

            # 映射回原图
            x1 += tile_x
            x2 += tile_x
            y1 += tile_y
            y2 += tile_y

            # 限制在原图范围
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
                "conf": float(score),
                "class_id": int(cls_id)
            })

    return predictions


# ============================================================
# 绘制结果
# ============================================================

def draw_predictions(
    image,
    predictions,
    model_names
):

    result = image.copy()

    for p in predictions:

        x1 = int(round(p["x1"]))
        y1 = int(round(p["y1"]))
        x2 = int(round(p["x2"]))
        y2 = int(round(p["y2"]))

        conf = p["conf"]
        cls_id = p["class_id"]

        class_name = model_names.get(
            cls_id,
            str(cls_id)
        )

        label = (
            f"{class_name} "
            f"{conf:.2f}"
        )

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        (tw, th), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            1
        )

        text_y = max(
            y1 - 6,
            th + 4
        )

        cv2.rectangle(
            result,
            (x1, text_y - th - 4),
            (x1 + tw + 4, text_y),
            (0, 255, 0),
            -1
        )

        cv2.putText(
            result,
            label,
            (x1 + 2, text_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            1,
            cv2.LINE_AA
        )

    return result


# ============================================================
# 获取输入图片
# ============================================================

def collect_images(source):

    if os.path.isfile(source):

        if source.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        ):
            return [source]

        raise ValueError(
            f"不是支持的图片文件：{source}"
        )

    if os.path.isdir(source):

        files = []

        for name in sorted(
            os.listdir(source)
        ):

            if name.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp", ".webp")
            ):
                files.append(
                    os.path.join(
                        source,
                        name
                    )
                )

        if not files:
            raise ValueError(
                f"文件夹中没有图片：{source}"
            )

        return files

    raise FileNotFoundError(
        f"找不到输入：{source}"
    )


# ============================================================
# 单图处理
# ============================================================

def process_image(
    model,
    image_path,
    output_dir,
    mode,
    conf,
    batch
):

    image = cv2.imread(
        image_path
    )

    if image is None:
        print(
            f"[跳过] 无法读取：{image_path}"
        )
        return []

    image_name = os.path.basename(
        image_path
    )

    all_predictions = []

    if mode in ("full", "hybrid"):

        full_preds = predict_full(
            model,
            image,
            image_name,
            conf
        )

        all_predictions.extend(
            full_preds
        )

    if mode in ("tile", "hybrid"):

        tile_preds = predict_tiles(
            model,
            image,
            image_name,
            conf,
            batch
        )

        all_predictions.extend(
            tile_preds
        )

    predictions = class_aware_nms(
        all_predictions,
        conf,
        NMS_IOU
    )

    # 绘图
    class_names = {}

    if hasattr(model, "names"):

        if isinstance(
            model.names,
            dict
        ):
            class_names = model.names

        else:
            class_names = {
                i: n
                for i, n in enumerate(
                    model.names
                )
            }

    result_image = draw_predictions(
        image,
        predictions,
        class_names
    )

    output_path = os.path.join(
        output_dir,
        image_name
    )

    cv2.imwrite(
        output_path,
        result_image
    )

    print(
        f"{image_name}: "
        f"{len(predictions)} detections"
    )

    return predictions


# ============================================================
# 主程序
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="PV defect inspection prediction"
    )

    parser.add_argument(
        "--source",
        required=True,
        help="图片或图片文件夹"
    )

    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="输出文件夹"
    )

    parser.add_argument(
        "--mode",
        choices=[
            "full",
            "tile",
            "hybrid"
        ],
        default="hybrid",
        help="推理模式"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="confidence threshold"
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help="tile batch size"
    )

    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="GPU编号"
    )

    args = parser.parse_args()

    global DEVICE
    DEVICE = args.device

    os.makedirs(
        args.output,
        exist_ok=True
    )

    print("=" * 70)
    print("PV Defect Inspection Prediction")
    print("=" * 70)

    print("Model :", MODEL_PATH)
    print("Source:", args.source)
    print("Mode  :", args.mode)
    print("Conf  :", args.conf)
    print("Output:", args.output)

    print("\n加载模型...")

    model = YOLO(
        MODEL_PATH
    )

    images = collect_images(
        args.source
    )

    print(
        f"图片数量：{len(images)}"
    )

    all_rows = []

    for i, image_path in enumerate(
        images,
        start=1
    ):

        print(
            f"\n[{i}/{len(images)}]"
        )

        predictions = process_image(
            model,
            image_path,
            args.output,
            args.mode,
            args.conf,
            args.batch
        )

        for p in predictions:
            all_rows.append(p)

    # --------------------------------------------------------
    # 保存CSV
    # --------------------------------------------------------

    csv_path = os.path.join(
        args.output,
        "predictions.csv"
    )

    with open(
        csv_path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "source",
                "x1",
                "y1",
                "x2",
                "y2",
                "conf",
                "class_id"
            ]
        )

        writer.writeheader()

        writer.writerows(
            all_rows
        )

    print("\n" + "=" * 70)
    print("预测完成")
    print("=" * 70)

    print(
        f"总图片：{len(images)}"
    )

    print(
        f"总检测框：{len(all_rows)}"
    )

    print(
        f"结果目录：{args.output}"
    )

    print(
        f"CSV：{csv_path}"
    )


if __name__ == "__main__":
    main()