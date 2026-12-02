from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

from _imageio import imread_unicode
from _labels import warn_missing_label

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "dataset" / "processed" / "v1_clean" / "test" / "images"
LABEL_DIR = ROOT / "dataset" / "processed" / "v1_clean" / "test" / "labels"

MODEL_PATH = (
    ROOT
    / "runs"
    / "detect"
    / "runs"
    / "yolov8s_exp3_capacity-2"
    / "weights"
    / "best.pt"
)

CONF_WHOLE = 0.25
CONF_TILE = 0.25
IOU_MATCH = 0.50


def yolo_to_xyxy(line, img_w, img_h):
    parts = line.strip().split()

    if len(parts) < 5:
        return None

    cls = int(parts[0])

    xc = float(parts[1]) * img_w
    yc = float(parts[2]) * img_h
    w = float(parts[3]) * img_w
    h = float(parts[4]) * img_h

    return cls, np.array(
        [
            xc - w / 2,
            yc - h / 2,
            xc + w / 2,
            yc + h / 2,
        ],
        dtype=np.float32,
    )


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


model = YOLO(str(MODEL_PATH))

image_files = sorted(
    p
    for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

total_gt = 0
matched_gt = 0

images_with_gt = 0
images_with_match = 0

whole_detected_images = 0
fallback_images = 0
fallback_detected_images = 0

print("=" * 70)
print("Fallback tiled cracked evaluation")
print("=" * 70)
print("图片数量:", len(image_files))
print("模型:", MODEL_PATH)
print("whole conf:", CONF_WHOLE)
print("tile conf:", CONF_TILE)
print("IoU match:", IOU_MATCH)
print()


for index, image_file in enumerate(image_files, 1):

    img = imread_unicode(image_file)

    if img is None:
        continue

    img_h, img_w = img.shape[:2]

    label_file = LABEL_DIR / f"{image_file.stem}.txt"

    if not label_file.exists():
        warn_missing_label(label_file, context=image_file.name)
        continue

    # =========================================================
    # 1. 读取 cracked GT
    # =========================================================

    gt_boxes = []

    for line in label_file.read_text(
        encoding="utf-8"
    ).splitlines():

        line = line.strip()

        if not line:
            continue

        item = yolo_to_xyxy(
            line,
            img_w,
            img_h,
        )

        if item is None:
            continue

        cls, box = item

        # class 1 = cracked
        if cls == 1:
            gt_boxes.append(box)

    if not gt_boxes:
        continue

    images_with_gt += 1
    total_gt += len(gt_boxes)

    # =========================================================
    # 2. 原图检测 cracked
    # =========================================================

    final_pred_boxes = []

    results = model.predict(
        source=img,
        imgsz=640,
        device=0,
        conf=CONF_WHOLE,
        classes=[1],
        verbose=False,
    )

    result = results[0]

    whole_has_cracked = (
        result.boxes is not None
        and len(result.boxes) > 0
    )

    if whole_has_cracked:
        whole_detected_images += 1

        xyxy = (
            result.boxes.xyxy
            .detach()
            .cpu()
            .numpy()
        )

        for box in xyxy:
            final_pred_boxes.append(
                np.array(
                    box,
                    dtype=np.float32,
                )
            )

    # =========================================================
    # 3. 只有原图没有 cracked 预测时，才切块
    # =========================================================

    if not whole_has_cracked:

        fallback_images += 1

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

        tile_boxes = []

        for crop, offset_x, offset_y in crops:

            if crop.size == 0:
                continue

            results = model.predict(
                source=crop,
                imgsz=640,
                device=0,
                conf=CONF_TILE,
                classes=[1],
                verbose=False,
            )

            result = results[0]

            if (
                result.boxes is None
                or len(result.boxes) == 0
            ):
                continue

            xyxy = (
                result.boxes.xyxy
                .detach()
                .cpu()
                .numpy()
            )

            confs = (
                result.boxes.conf
                .detach()
                .cpu()
                .numpy()
            )

            for box, conf in zip(
                xyxy,
                confs,
            ):

                x1, y1, x2, y2 = box

                # 映射回原图
                x1 += offset_x
                x2 += offset_x
                y1 += offset_y
                y2 += offset_y

                x1 = max(
                    0,
                    min(img_w, x1)
                )
                x2 = max(
                    0,
                    min(img_w, x2)
                )
                y1 = max(
                    0,
                    min(img_h, y1)
                )
                y2 = max(
                    0,
                    min(img_h, y2)
                )

                tile_boxes.append(
                    (
                        np.array(
                            [
                                x1,
                                y1,
                                x2,
                                y2,
                            ],
                            dtype=np.float32,
                        ),
                        float(conf),
                    )
                )

        if tile_boxes:

            fallback_detected_images += 1

            # 只在这些原图漏检图片里做一次简单 NMS
            tile_boxes.sort(
                key=lambda x: x[1],
                reverse=True,
            )

            kept = []

            for box, conf in tile_boxes:

                keep = True

                for kept_box, kept_conf in kept:

                    if box_iou(
                        box,
                        kept_box,
                    ) >= 0.50:

                        keep = False
                        break

                if keep:
                    kept.append(
                        (box, conf)
                    )

            for box, conf in kept:
                final_pred_boxes.append(box)

    # =========================================================
    # 4. GT 一对一匹配
    # =========================================================

    used_pred = set()
    image_matched = 0

    for gt in gt_boxes:

        best_iou = 0.0
        best_index = None

        for pred_index, pred in enumerate(
            final_pred_boxes
        ):

            if pred_index in used_pred:
                continue

            current_iou = box_iou(
                gt,
                pred,
            )

            if current_iou > best_iou:

                best_iou = current_iou
                best_index = pred_index

        if (
            best_index is not None
            and best_iou >= IOU_MATCH
        ):

            used_pred.add(best_index)

            matched_gt += 1
            image_matched += 1

    if image_matched > 0:
        images_with_match += 1

    if (
        index % 50 == 0
        or index == len(image_files)
    ):

        print(
            f"[{index}/{len(image_files)}] "
            f"GT={total_gt} "
            f"匹配={matched_gt}"
        )


print()
print("=" * 70)
print("Fallback tiled cracked Recall 统计完成")
print("=" * 70)

print("含 cracked GT 的图片:", images_with_gt)
print("原图直接检测到 cracked 的图片:", whole_detected_images)
print("进入切片补检的图片:", fallback_images)
print("切片补检成功的图片:", fallback_detected_images)

print("cracked GT 总框数:", total_gt)
print("IoU>=0.50 匹配框数:", matched_gt)
print("含至少一个匹配的图片:", images_with_match)

if total_gt > 0:

    recall = matched_gt / total_gt

    print(
        f"实例 Recall: "
        f"{recall:.4f} ({recall:.1%})"
    )

if images_with_gt > 0:

    image_recall = (
        images_with_match
        / images_with_gt
    )

    print(
        f"图片级 Recall: "
        f"{image_recall:.4f} ({image_recall:.1%})"
    )

print("=" * 70)