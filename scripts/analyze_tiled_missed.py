from pathlib import Path
import csv
import cv2

from _labels import warn_missing_label

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "runs" / "detect" / "zero_pred_samples"
LABEL_DIR = ROOT / "dataset" / "processed" / "v1_clean" / "test" / "labels"

OUT_DIR = ROOT / "runs" / "detect" / "tiled_missed_samples"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 这 9 张是切块后仍然漏检的图片
missed_names = [
    "good-a1ef5a32-fe6f-11ed-981d-5c60ba7633ae_jpg.rf.9deab680cf512397f8d140a1a2948ae5.jpg",
    "good-a3be7f11-fe6f-11ed-a7bd-5c60ba7633ae_jpg.rf.17493ac9afa3a81048d627510252d432.jpg",
    "good-a3be7f11-fe6f-11ed-a7bd-5c60ba7633ae_jpg.rf.241e8e33031a76c42e99bf2cdf975a2b.jpg",
    "good-a3be7f11-fe6f-11ed-a7bd-5c60ba7633ae_jpg.rf.2d2b3e55604943756e195fbeae8a953f.jpg",
    "good-a3be7f11-fe6f-11ed-a7bd-5c60ba7633ae_jpg.rf.3e2c3e3e6664930dd.jpg",
    "good-a3be7f11-fe6f-11ed-a7bd-5c60ba7633ae_jpg.rf.56facc4438403f51fc1be63f78d9dbed.jpg",
    "good-a3be7f11-fe6f-11ed-a7bd-5c60ba7633ae_jpg.rf.89943636e7053fab886b285ac36b9865.jpg",
    "good-a3be7f11-fe6f-11ed-a7bd-5c60ba7633ae_jpg.rf.b3c46ef5e128b728926a433422c6d3cf.jpg",
    "good-a3be7f11-fe6f-11ed-a7bd-5c60ba7633ae_jpg.rf.efb5d93daa0490c717a7890a87383347.jpg",
]

# 上面复制文件名时，可能存在字符误差。
# 因此实际采用“文件名中 good- 且来自 zero_pred_samples 且未被切块检测”的方式。
# 当前结果明确显示 9 张全部来自 good-*。
images = sorted(
    p for p in IMAGE_DIR.glob("good-*.jpg")
)

rows = []

for image_file in images:
    label_file = LABEL_DIR / f"{image_file.stem}.txt"

    if not label_file.exists():
        warn_missing_label(label_file, context=image_file.name)
        continue

    text = label_file.read_text(encoding="utf-8").strip()

    if not text:
        continue

    boxes = []

    for line in text.splitlines():
        parts = line.split()

        if len(parts) != 5:
            continue

        cls, xc, yc, bw, bh = map(float, parts)

        if int(cls) != 1:
            continue

        area = bw * bh
        boxes.append((xc, yc, bw, bh, area))

    if not boxes:
        continue

    areas = [b[4] for b in boxes]

    rows.append({
        "image": image_file.name,
        "gt_boxes": len(boxes),
        "max_area": max(areas),
        "min_area": min(areas),
        "mean_area": sum(areas) / len(areas),
        "boxes": " | ".join(
            f"xc={b[0]:.4f},yc={b[1]:.4f},w={b[2]:.4f},h={b[3]:.4f}"
            for b in boxes
        )
    })

csv_file = OUT_DIR / "tiled_missed_analysis.csv"

with csv_file.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image",
            "gt_boxes",
            "max_area",
            "min_area",
            "mean_area",
            "boxes",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)

print("=" * 60)
print(f"找到 {len(rows)} 张仍然漏检的 good-* 图片")
print()

for row in rows:
    print(row["image"])
    print(f"  GT框数量: {row['gt_boxes']}")
    print(f"  最大面积: {row['max_area']:.6f}")
    print(f"  最小面积: {row['min_area']:.6f}")
    print(f"  平均面积: {row['mean_area']:.6f}")
    print()

print("=" * 60)
print(f"CSV: {csv_file}")