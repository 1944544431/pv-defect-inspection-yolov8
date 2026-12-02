from pathlib import Path
import random
import shutil
import csv

import cv2

from _imageio import imread_unicode, imwrite_unicode
from _safety import safe_rmtree


ROOT = Path(__file__).resolve().parent.parent

SRC_ROOT = ROOT / "dataset" / "processed" / "v1_clean"
OUT_ROOT = ROOT / "dataset" / "processed" / "v2_local_crop_aug"

TRAIN_IMG = SRC_ROOT / "train" / "images"
TRAIN_LAB = SRC_ROOT / "train" / "labels"

random.seed(42)

CROP_FRACTION = 0.30
SMALL_AREA_THRESHOLD = 0.01
CROP_RATIO = 0.60


def read_labels(label_path):
    records = []
    if not label_path.exists():
        return records
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls, xc, yc, bw, bh = map(float, parts)
        records.append({"cls": int(cls), "xc": xc, "yc": yc, "bw": bw, "bh": bh})
    return records


def box_to_pixels(box, w, h):
    x1 = (box["xc"] - box["bw"] / 2) * w
    y1 = (box["yc"] - box["bh"] / 2) * h
    x2 = (box["xc"] + box["bw"] / 2) * w
    y2 = (box["yc"] + box["bh"] / 2) * h
    return x1, y1, x2, y2


def make_crop(img, labels, target):
    h, w = img.shape[:2]
    crop_size = int(min(w, h) * CROP_RATIO)
    crop_size = max(32, min(crop_size, w, h))

    tx = target["xc"] * w
    ty = target["yc"] * h

    x1 = int(tx - crop_size / 2)
    y1 = int(ty - crop_size / 2)
    x1 = max(0, min(x1, w - crop_size))
    y1 = max(0, min(y1, h - crop_size))
    x2 = x1 + crop_size
    y2 = y1 + crop_size

    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return None, []

    new_labels = []

    for box in labels:
        bx1, by1, bx2, by2 = box_to_pixels(box, w, h)

        ix1 = max(bx1, x1)
        iy1 = max(by1, y1)
        ix2 = min(bx2, x2)
        iy2 = min(by2, y2)

        if ix2 <= ix1 or iy2 <= iy1:
            continue

        cx = (bx1 + bx2) / 2
        cy = (by1 + by2) / 2

        if not (x1 <= cx <= x2 and y1 <= cy <= y2):
            continue

        nx1 = max(0.0, ix1 - x1)
        ny1 = max(0.0, iy1 - y1)
        nx2 = min(float(crop_size), ix2 - x1)
        ny2 = min(float(crop_size), iy2 - y1)

        nw = nx2 - nx1
        nh = ny2 - ny1
        if nw <= 1 or nh <= 1:
            continue

        nxc = (nx1 + nx2) / 2 / crop_size
        nyc = (ny1 + ny2) / 2 / crop_size
        nwb = nw / crop_size
        nhb = nh / crop_size

        new_labels.append(
            f"{box['cls']} {nxc:.8f} {nyc:.8f} {nwb:.8f} {nhb:.8f}"
        )

    return crop, new_labels


print("=" * 70)
print("Building v2_local_crop_aug")
print("=" * 70)

if OUT_ROOT.exists():
    print(f"输出目录已存在，将删除旧版本：{OUT_ROOT}")

# Validates OUT_ROOT against SRC_ROOT even when it does not exist yet, so a
# mistyped constant can never delete the source dataset.
safe_rmtree(OUT_ROOT, SRC_ROOT, what="output dataset")

for split in ["train", "valid", "test"]:
    (OUT_ROOT / split / "images").mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / split / "labels").mkdir(parents=True, exist_ok=True)

print("\n[1/3] Copying original v1_clean dataset...")

for split in ["train", "valid", "test"]:
    src_img_dir = SRC_ROOT / split / "images"
    src_lab_dir = SRC_ROOT / split / "labels"
    dst_img_dir = OUT_ROOT / split / "images"
    dst_lab_dir = OUT_ROOT / split / "labels"

    image_files = list(src_img_dir.glob("*"))

    for image_file in image_files:
        shutil.copy2(image_file, dst_img_dir / image_file.name)
        label_file = src_lab_dir / f"{image_file.stem}.txt"
        if label_file.exists():
            shutil.copy2(label_file, dst_lab_dir / label_file.name)

    print(f"{split}: {len(image_files)} images copied")

print("\n[2/3] Finding small-cracked training images...")

candidates = []

for image_file in sorted(TRAIN_IMG.glob("*")):
    if image_file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        continue

    label_file = TRAIN_LAB / f"{image_file.stem}.txt"
    labels = read_labels(label_file)
    small_cracks = []

    for box in labels:
        if box["cls"] != 1:
            continue
        area = box["bw"] * box["bh"]
        if area < SMALL_AREA_THRESHOLD:
            small_cracks.append(box)

    if small_cracks:
        candidates.append((image_file, label_file, labels, small_cracks))

print(f"Small-cracked candidate images: {len(candidates)}")

selected_count = round(len(candidates) * CROP_FRACTION)
selected = random.sample(candidates, selected_count)

print(f"Selected for local crop augmentation: {selected_count}")

print("\n[3/3] Generating local crop images...")

manifest_path = OUT_ROOT / "local_crop_aug_manifest.csv"
manifest_rows = []
generated = 0
skipped = 0

for index, (image_file, label_file, labels, small_cracks) in enumerate(selected, start=1):
    img = imread_unicode(image_file)
    if img is None:
        skipped += 1
        continue

    target = random.choice(small_cracks)
    crop, new_labels = make_crop(img, labels, target)

    if crop is None or not new_labels:
        skipped += 1
        continue

    crop = cv2.resize(crop, (640, 640), interpolation=cv2.INTER_LINEAR)

    output_name = f"{image_file.stem}_localcrop_{index:04d}.jpg"
    output_image = OUT_ROOT / "train" / "images" / output_name
    output_label = OUT_ROOT / "train" / "labels" / f"{Path(output_name).stem}.txt"

    imwrite_unicode(output_image, crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
    output_label.write_text("\n".join(new_labels) + "\n", encoding="utf-8")

    target_area = target["bw"] * target["bh"]

    manifest_rows.append({
        "source_image": image_file.name,
        "augmented_image": output_name,
        "target_class": target["cls"],
        "target_area_ratio_original": target_area,
        "crop_ratio": CROP_RATIO,
        "small_area_threshold": SMALL_AREA_THRESHOLD,
    })

    generated += 1

    if generated % 100 == 0:
        print(f"generated {generated}/{selected_count}")

with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "source_image",
            "augmented_image",
            "target_class",
            "target_area_ratio_original",
            "crop_ratio",
            "small_area_threshold",
        ],
    )
    writer.writeheader()
    writer.writerows(manifest_rows)

data_yaml = f"""path: {OUT_ROOT.as_posix()}
train: train/images
val: valid/images
test: test/images
nc: 4
names: ['bird_drop', 'cracked', 'dusty', 'panel']
"""

(OUT_ROOT / "data.yaml").write_text(data_yaml, encoding="utf-8")

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)
print(f"Candidate images : {len(candidates)}")
print(f"Selected images  : {selected_count}")
print(f"Generated crops  : {generated}")
print(f"Skipped          : {skipped}")
print(f"\nDataset: {OUT_ROOT}")
print(f"Manifest: {manifest_path}")
print(f"data.yaml: {OUT_ROOT / 'data.yaml'}")
