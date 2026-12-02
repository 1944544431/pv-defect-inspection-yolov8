from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

from _imageio import imread_unicode

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "dataset" / "processed" / "v1_clean" / "test" / "images"

MODEL_PATH = (
    ROOT
    / "runs"
    / "detect"
    / "runs"
    / "yolov8s_exp3_capacity-2"
    / "weights"
    / "best.pt"
)

OUT_DIR = ROOT / "runs" / "detect" / "hybrid_test_predictions"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONF = 0.25
MERGE_IOU = 0.50


def box_iou(box1, box2):
    xa = max(box1[0], box2[0])
    ya = max(box1[1], box2[1])
    xb = min(box1[2], box2[2])
    yb = min(box1[3], box2[3])

    inter_w = max(0.0, xb - xa)
    inter_h = max(0.0, yb - ya)
    inter = inter_w * inter_h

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


def nms_boxes(boxes):
    if not boxes:
        return []

    boxes = sorted(
        boxes,
        key=lambda x: x[1],
        reverse=True,
    )

    kept = []

    while boxes:

        current = boxes.pop(0)
        kept.append(current)

        remaining = []

        for item in boxes:

            if box_iou(current[0], item[0]) < MERGE_IOU:
                remaining.append(item)

        boxes = remaining

    return kept


model = YOLO(str(MODEL_PATH))

image_files = sorted(
    p
    for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

print("=" * 70)
print("Hybrid test prediction")
print("=" * 70)
print("图片数量:", len(image_files))
print("模型:", MODEL_PATH)
print("conf:", CONF)
print("merge IoU:", MERGE_IOU)
print("输出:", OUT_DIR)
print()


for index, image_file in enumerate(image_files, 1):

    img = imread_unicode(image_file)

    if img is None:
        print("无法读取:", image_file.name)
        continue

    img_h, img_w = img.shape[:2]

    pred_boxes = []

    # =========================================================
    # 1. 原图预测
    # =========================================================

    results = model.predict(
        source=img,
        imgsz=640,
        device=0,
        conf=CONF,
        verbose=False,
    )

    result = results[0]

    if result.boxes is not None and len(result.boxes) > 0:

        xyxy = result.boxes.xyxy.detach().cpu().numpy()
        confs = result.boxes.conf.detach().cpu().numpy()
        classes = result.boxes.cls.detach().cpu().numpy()

        for box, conf, cls in zip(
            xyxy,
            confs,
            classes,
        ):

            pred_boxes.append(
                (
                    np.array(box, dtype=np.float32),
                    float(conf),
                    int(cls),
                )
            )

    # =========================================================
    # 2. 四块切片预测
    # =========================================================

    mid_x = img_w // 2
    mid_y = img_h // 2

    crops = [
        (
            img[0:mid_y, 0:mid_x],
            0,
            0,
        ),
        (
            img[0:mid_y, mid_x:img_w],
            mid_x,
            0,
        ),
        (
            img[mid_y:img_h, 0:mid_x],
            0,
            mid_y,
        ),
        (
            img[mid_y:img_h, mid_x:img_w],
            mid_x,
            mid_y,
        ),
    ]

    for crop, offset_x, offset_y in crops:

        if crop.size == 0:
            continue

        results = model.predict(
            source=crop,
            imgsz=640,
            device=0,
            conf=CONF,
            verbose=False,
        )

        result = results[0]

        if result.boxes is None or len(result.boxes) == 0:
            continue

        xyxy = result.boxes.xyxy.detach().cpu().numpy()
        confs = result.boxes.conf.detach().cpu().numpy()
        classes = result.boxes.cls.detach().cpu().numpy()

        for box, conf, cls in zip(
            xyxy,
            confs,
            classes,
        ):

            x1, y1, x2, y2 = box

            x1 += offset_x
            x2 += offset_x
            y1 += offset_y
            y2 += offset_y

            x1 = max(0, min(img_w, x1))
            x2 = max(0, min(img_w, x2))
            y1 = max(0, min(img_h, y1))
            y2 = max(0, min(img_h, y2))

            pred_boxes.append(
                (
                    np.array(
                        [x1, y1, x2, y2],
                        dtype=np.float32,
                    ),
                    float(conf),
                    int(cls),
                )
            )

    # =========================================================
    # 3. 按类别分别 NMS
    # =========================================================

    final_boxes = []

    class_ids = sorted(
        set(item[2] for item in pred_boxes)
    )

    for class_id in class_ids:

        class_boxes = [
            (box, conf)
            for box, conf, cls in pred_boxes
            if cls == class_id
        ]

        class_kept = nms_boxes(class_boxes)

        for box, conf in class_kept:

            final_boxes.append(
                (
                    box,
                    conf,
                    class_id,
                )
            )

    # =========================================================
    # 4. 保存标准 YOLO TXT
    # =========================================================

    output_txt = OUT_DIR / f"{image_file.stem}.txt"

    lines = []

    for box, conf, cls in final_boxes:

        x1, y1, x2, y2 = box

        xc = (x1 + x2) / 2 / img_w
        yc = (y1 + y2) / 2 / img_h
        bw = (x2 - x1) / img_w
        bh = (y2 - y1) / img_h

        lines.append(
            f"{cls} "
            f"{xc:.6f} "
            f"{yc:.6f} "
            f"{bw:.6f} "
            f"{bh:.6f} "
            f"{conf:.6f}"
        )

    output_txt.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    if index % 50 == 0 or index == len(image_files):

        print(
            f"[{index}/{len(image_files)}] "
            f"{image_file.name} | "
            f"最终框={len(final_boxes)}"
        )

print()
print("=" * 70)
print("Hybrid test prediction 完成")
print("=" * 70)
print("预测文件数:", len(list(OUT_DIR.glob("*.txt"))))
print("输出目录:", OUT_DIR)