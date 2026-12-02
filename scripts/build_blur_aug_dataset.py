from pathlib import Path
import csv
import random
import shutil

import cv2

from _imageio import imread_unicode, imwrite_unicode


SEED = 42
AUG_FRACTION = 0.30
BLUR_KERNELS = (3, 5)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dataset" / "processed" / "v1_clean"
DST = ROOT / "dataset" / "processed" / "v2_blur_aug"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def has_class_1(label_path: Path) -> bool:
    if not label_path.exists():
        return False
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if parts and parts[0] == "1":
            return True
    return False


def main() -> None:
    if not SRC.exists():
        raise FileNotFoundError(f"Source dataset not found: {SRC}")

    if DST.exists():
        raise FileExistsError(
            f"Output already exists: {DST}\n"
            "Delete it manually if you want to rebuild the dataset."
        )

    random.seed(SEED)

    for split in ("train", "valid", "test"):
        for subdir in ("images", "labels"):
            (DST / split / subdir).mkdir(parents=True, exist_ok=True)

    # Copy the complete clean dataset first. This keeps valid/test identical
    # to v1_clean and makes v2_blur_aug independently auditable.
    for split in ("train", "valid", "test"):
        src_img_dir = SRC / split / "images"
        src_lbl_dir = SRC / split / "labels"
        dst_img_dir = DST / split / "images"
        dst_lbl_dir = DST / split / "labels"

        for img_path in sorted(src_img_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                shutil.copy2(img_path, dst_img_dir / img_path.name)

        for lbl_path in sorted(src_lbl_dir.glob("*.txt")):
            shutil.copy2(lbl_path, dst_lbl_dir / lbl_path.name)

    train_img_dir = SRC / "train" / "images"
    train_lbl_dir = SRC / "train" / "labels"
    candidates = [
        p for p in sorted(train_img_dir.iterdir())
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTS
        and has_class_1(train_lbl_dir / f"{p.stem}.txt")
    ]

    n_aug = int(round(len(candidates) * AUG_FRACTION))
    selected = random.sample(candidates, n_aug)

    manifest_path = DST / "blur_aug_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["source_image", "augmented_image", "transform", "seed"])

        for idx, src_path in enumerate(selected, start=1):
            image = imread_unicode(src_path)
            if image is None:
                raise RuntimeError(f"Failed to read image: {src_path}")

            kernel = random.choice(BLUR_KERNELS)
            augmented = cv2.GaussianBlur(image, (kernel, kernel), 0)

            aug_name = f"exp2_blur_{idx:05d}_{src_path.name}"
            dst_path = DST / "train" / "images" / aug_name

            if not imwrite_unicode(dst_path, augmented):
                raise RuntimeError(f"Failed to write image: {dst_path}")

            src_label = train_lbl_dir / f"{src_path.stem}.txt"
            dst_label = DST / "train" / "labels" / f"{Path(aug_name).stem}.txt"
            shutil.copy2(src_label, dst_label)
            writer.writerow([src_path.name, aug_name, f"gaussian_blur_{kernel}x{kernel}", SEED])

    yaml_text = f"""path: {DST.as_posix()}\n\ntrain: train/images\nval: valid/images\ntest: test/images\n\nnc: 4\nnames: ['bird_drop', 'cracked', 'dusty', 'panel']\n"""
    (DST / "data.yaml").write_text(yaml_text, encoding="utf-8")

    print(f"Source: {SRC}")
    print(f"Output: {DST}")
    print(f"Cracked-containing train images: {len(candidates)}")
    print(f"Augmented images added: {n_aug} ({AUG_FRACTION:.0%})")
    print("Transformation: Gaussian blur only")
    print(f"Random seed: {SEED}")
    print("Valid/test splits copied unchanged from v1_clean")
    print(f"Manifest: {manifest_path}")
    print(f"Data YAML: {DST / 'data.yaml'}")


if __name__ == "__main__":
    main()
