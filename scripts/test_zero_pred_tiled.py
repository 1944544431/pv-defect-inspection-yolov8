from pathlib import Path
import cv2
from ultralytics import YOLO

from _imageio import imread_unicode

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "runs" / "detect" / "zero_pred_samples"

MODEL_PATH = (
    ROOT
    / "runs"
    / "detect"
    / "runs"
    / "yolov8s_exp3_capacity-2"
    / "weights"
    / "best.pt"
)

OUT_DIR = ROOT / "runs" / "detect" / "zero_pred_tiled"
OUT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(str(MODEL_PATH))

image_files = sorted(IMAGE_DIR.glob("*.jpg"))

total_images = len(image_files)
detected_images = 0
total_predictions = 0

print(f"待测试图片: {total_images}")
print()

for image_file in image_files:

    img = imread_unicode(image_file)

    if img is None:
        print("无法读取:", image_file.name)
        continue

    h, w = img.shape[:2]

    mid_x = w // 2
    mid_y = h // 2

    crops = [
        ("TL", img[0:mid_y, 0:mid_x]),
        ("TR", img[0:mid_y, mid_x:w]),
        ("BL", img[mid_y:h, 0:mid_x]),
        ("BR", img[mid_y:h, mid_x:w]),
    ]

    found = []

    for crop_name, crop in crops:

        if crop.size == 0:
            continue

        results = model.predict(
            source=crop,
            imgsz=640,
            device=0,
            conf=0.25,
            classes=[1],
            verbose=False,
        )

        result = results[0]

        if result.boxes is None or len(result.boxes) == 0:
            continue

        confs = result.boxes.conf.detach().cpu().numpy()

        for conf in confs:
            found.append((crop_name, float(conf)))

    if found:
        detected_images += 1
        total_predictions += len(found)

        best_conf = max(x[1] for x in found)

        print(
            f"[检测到] {image_file.name} | "
            f"预测框={len(found)} | "
            f"最高conf={best_conf:.3f} | "
            f"区域={','.join(x[0] for x in found)}"
        )
    else:
        print(f"[仍漏检] {image_file.name}")

print()
print("=" * 60)
print(f"图片总数: {total_images}")
print(f"切块后检测到 cracked 的图片: {detected_images}")
print(f"切块后 cracked 总预测框: {total_predictions}")

if total_images:
    print(
        f"切块后图片检出率: "
        f"{detected_images / total_images:.1%}"
    )

print("=" * 60)
print(f"模型: {MODEL_PATH}")