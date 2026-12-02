from pathlib import Path
import cv2

from _imageio import imread_unicode, imwrite_unicode

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "dataset" / "processed" / "v1_clean" / "test" / "images"
LABEL_DIR = ROOT / "dataset" / "processed" / "v1_clean" / "test" / "labels"

OUT_DIR = ROOT / "runs" / "detect" / "zero_pred_gt_vis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

KEYWORDS = ["pv_crack-26", "pv_crack-152"]


def draw_gt(img, label_file):
    h, w = img.shape[:2]

    lines = label_file.read_text(encoding="utf-8").strip().splitlines()

    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            continue

        cls, xc, yc, bw, bh = map(float, parts)

        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)

        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)

        text = f"class={int(cls)}"
        cv2.putText(
            img,
            text,
            (x1, max(30, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
        )

    return img


count = 0

for label_file in sorted(LABEL_DIR.glob("*.txt")):

    name = label_file.stem

    if not any(k in name for k in KEYWORDS):
        continue

    candidates = list(IMAGE_DIR.glob(name + ".*"))

    if not candidates:
        print("找不到图片:", name)
        continue

    image_file = candidates[0]

    img = imread_unicode(image_file)

    if img is None:
        print("无法读取:", image_file)
        continue

    img = draw_gt(img, label_file)

    out_file = OUT_DIR / image_file.name
    imwrite_unicode(out_file, img)

    print("生成:", out_file.name)
    count += 1

print()
print(f"完成，共生成 {count} 张 GT 可视化图片")
print(f"输出目录：{OUT_DIR}")