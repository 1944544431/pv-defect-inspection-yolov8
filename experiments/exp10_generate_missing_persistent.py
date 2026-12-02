from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from _imageio import imread_unicode, imwrite_unicode


# ============================================================
# 基本路径
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

TRAIN_IMAGES = ROOT / "dataset" / "processed" / "v1_clean" / "train" / "images"
TRAIN_LABELS = ROOT / "dataset" / "processed" / "v1_clean" / "train" / "labels"

EXP3_MODEL_PATH = (
    ROOT
    / "runs"
    / "detect"
    / "runs"
    / "yolov8s_exp3_capacity-2"
    / "weights"
    / "best.pt"
)

EXP10_MODEL_PATH = (
    ROOT
    / "runs"
    / "detect"
    / "runs"
    / "yolov8s_exp10_hard5"
    / "weights"
    / "best.pt"
)

OUTPUT_DIR = (
    ROOT
    / "analysis_exp10_final_visualization"
    / "persistent_9"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 参数
# ============================================================

CRACKED_CLASS_ID = 1

CONF = 0.25
IOU = 0.50
IMGSZ = 640
DEVICE = 0


# ============================================================
# 缺失的两个案例
# ============================================================

IMAGE_NAMES = [
    "WhatsApp-Image-2023-03-20-at-19-18-54_jpeg_jpg.rf.796e5512c08eb73dd0994f61667c30d9.jpg",
    "WhatsApp-Image-2023-03-20-at-19-18-54_jpeg_jpg.rf.e6be0a268736e8315f88a87cf7e5f20f.jpg",
]


# ============================================================
# 读取 YOLO GT
# ============================================================

def load_cracked_gt(label_path, width, height):
    """
    读取 YOLO 格式标签，只保留 cracked(class=1)。
    返回像素坐标：
        [(x1, y1, x2, y2), ...]
    """

    boxes = []

    if not label_path.exists():
        return boxes

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if len(parts) < 5:
                continue

            try:
                cls = int(float(parts[0]))

                if cls != CRACKED_CLASS_ID:
                    continue

                xc = float(parts[1])
                yc = float(parts[2])
                w = float(parts[3])
                h = float(parts[4])

            except ValueError:
                continue

            x1 = int((xc - w / 2) * width)
            y1 = int((yc - h / 2) * height)
            x2 = int((xc + w / 2) * width)
            y2 = int((yc + h / 2) * height)

            x1 = max(0, min(width - 1, x1))
            y1 = max(0, min(height - 1, y1))
            x2 = max(0, min(width - 1, x2))
            y2 = max(0, min(height - 1, y2))

            boxes.append((x1, y1, x2, y2))

    return boxes


# ============================================================
# 模型预测
# ============================================================

def predict_cracked(model, image):
    """
    只返回 cracked(class=1) 的预测框。
    """

    result = model.predict(
        source=image,
        conf=CONF,
        iou=IOU,
        imgsz=IMGSZ,
        device=DEVICE,
        verbose=False,
    )[0]

    boxes = []

    if result.boxes is None:
        return boxes

    xyxy = result.boxes.xyxy.detach().cpu().numpy()
    confs = result.boxes.conf.detach().cpu().numpy()
    classes = result.boxes.cls.detach().cpu().numpy()

    for box, score, cls in zip(xyxy, confs, classes):

        if int(cls) != CRACKED_CLASS_ID:
            continue

        x1, y1, x2, y2 = box.astype(int)

        boxes.append({
            "box": (x1, y1, x2, y2),
            "conf": float(score),
        })

    return boxes


# ============================================================
# 绘图
# ============================================================

def draw_gt(image, boxes):
    """
    Ground Truth。
    """

    canvas = image.copy()

    for idx, (x1, y1, x2, y2) in enumerate(boxes, start=1):

        cv2.rectangle(
            canvas,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            canvas,
            f"GT #{idx}",
            (x1, max(20, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    return canvas


def draw_predictions(image, predictions, model_name):
    """
    绘制预测框。
    """

    canvas = image.copy()

    for idx, pred in enumerate(predictions, start=1):

        x1, y1, x2, y2 = pred["box"]
        score = pred["conf"]

        cv2.rectangle(
            canvas,
            (x1, y1),
            (x2, y2),
            (0, 165, 255),
            2,
        )

        cv2.putText(
            canvas,
            f"{model_name} #{idx} {score:.2f}",
            (x1, max(20, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )

    return canvas


def add_title(image, title, subtitle):
    """
    给单栏图片加标题。
    """

    canvas = image.copy()

    # 顶部增加标题区域
    h, w = canvas.shape[:2]

    header_h = 70

    header = np.zeros(
        (header_h, w, 3),
        dtype=np.uint8,
    )

    cv2.putText(
        header,
        title,
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        header,
        subtitle,
        (15, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    return np.vstack([header, canvas])


def resize_same_height(images):
    """
    把三张图缩放到相同高度。
    """

    target_h = min(img.shape[0] for img in images)

    resized = []

    for img in images:

        h, w = img.shape[:2]

        new_w = int(w * target_h / h)

        img2 = cv2.resize(
            img,
            (new_w, target_h),
            interpolation=cv2.INTER_AREA,
        )

        resized.append(img2)

    return resized


# ============================================================
# 主程序
# ============================================================

print("=" * 80)
print("补生成 Persistent 缺失的 2 个可视化案例")
print("=" * 80)

print("\n加载模型...")

print("\nExp3:")
print(EXP3_MODEL_PATH)

print("\nExp10:")
print(EXP10_MODEL_PATH)

exp3 = YOLO(str(EXP3_MODEL_PATH))
exp10 = YOLO(str(EXP10_MODEL_PATH))

print("\n模型加载完成。")


# ============================================================
# 逐张生成
# ============================================================

for rank, image_name in enumerate(IMAGE_NAMES, start=5):

    print("\n" + "-" * 80)
    print(f"案例 {rank}/9")
    print(image_name)

    image_path = TRAIN_IMAGES / image_name
    label_path = TRAIN_LABELS / Path(image_name).with_suffix(".txt")

    print(f"图片：{image_path}")
    print(f"标签：{label_path}")

    if not image_path.exists():
        print("[错误] 图片不存在")
        continue

    if not label_path.exists():
        print("[错误] 标签不存在")
        continue

    image = imread_unicode(image_path)

    if image is None:
        print("[错误] OpenCV 无法读取图片")
        continue

    height, width = image.shape[:2]

    # --------------------------------------------------------
    # GT
    # --------------------------------------------------------

    gt_boxes = load_cracked_gt(
        label_path,
        width,
        height,
    )

    # --------------------------------------------------------
    # Exp3
    # --------------------------------------------------------

    print("运行 Exp3...")

    exp3_predictions = predict_cracked(
        exp3,
        image,
    )

    # --------------------------------------------------------
    # Exp10
    # --------------------------------------------------------

    print("运行 Exp10...")

    exp10_predictions = predict_cracked(
        exp10,
        image,
    )

    print(f"GT cracked：{len(gt_boxes)}")
    print(f"Exp3 predictions：{len(exp3_predictions)}")
    print(f"Exp10 predictions：{len(exp10_predictions)}")

    # --------------------------------------------------------
    # 三栏
    # --------------------------------------------------------

    gt_img = draw_gt(
        image,
        gt_boxes,
    )

    exp3_img = draw_predictions(
        image,
        exp3_predictions,
        "Exp3",
    )

    exp10_img = draw_predictions(
        image,
        exp10_predictions,
        "Exp10",
    )

    gt_img = add_title(
        gt_img,
        "Ground Truth",
        f"Cracked GT: {len(gt_boxes)}",
    )

    exp3_img = add_title(
        exp3_img,
        "Exp3 Baseline",
        f"Cracked predictions: {len(exp3_predictions)}",
    )

    exp10_img = add_title(
        exp10_img,
        "Exp10 Hard-case",
        f"Cracked predictions: {len(exp10_predictions)}",
    )

    gt_img, exp3_img, exp10_img = resize_same_height(
        [gt_img, exp3_img, exp10_img]
    )

    final_img = np.hstack(
        [gt_img, exp3_img, exp10_img]
    )

    # --------------------------------------------------------
    # 底部信息栏
    # --------------------------------------------------------

    info_h = 55

    info = np.zeros(
        (info_h, final_img.shape[1], 3),
        dtype=np.uint8,
    )

    info_text = (
        f"Persistent case {rank}/9 | "
        f"CONF={CONF} | IoU={IOU} | imgsz={IMGSZ}"
    )

    cv2.putText(
        info,
        info_text,
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    final_img = np.vstack(
        [final_img, info]
    )

    # --------------------------------------------------------
    # 保存
    # --------------------------------------------------------

    output_name = (
        f"{rank:02d}_{Path(image_name).stem}.jpg"
    )

    output_path = OUTPUT_DIR / output_name

    imwrite_unicode(
        output_path,
        final_img,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    print(f"[完成] {output_path}")


print("\n" + "=" * 80)
print("补图完成")
print("=" * 80)

print(f"\n输出目录：")
print(OUTPUT_DIR)

print("\n现在检查文件数量：")

files = list(OUTPUT_DIR.glob("*.jpg"))

print(f"Persistent 目录 JPG 数量：{len(files)}")

for p in sorted(files):
    print(p.name)

print("\n" + "=" * 80)
print("结束")
print("=" * 80)