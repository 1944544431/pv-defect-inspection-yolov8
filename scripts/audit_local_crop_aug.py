from pathlib import Path
import hashlib
from collections import Counter

ROOT = Path(__file__).resolve().parents[1] / "dataset" / "processed" / "v2_local_crop_aug"
_local_crop_aug")


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


print("=" * 70)
print("v2_local_crop_aug audit")
print("=" * 70)

all_hashes = {}
duplicate_groups = []

for split in ["train", "valid", "test"]:

    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    images = sorted(
        p for p in image_dir.iterdir()
        if p.is_file()
    )

    labels = sorted(
        p for p in label_dir.glob("*.txt")
        if p.is_file()
    )

    print(f"\n[{split}]")
    print("images:", len(images))
    print("labels:", len(labels))

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = image_stems - label_stems
    orphan_labels = label_stems - image_stems

    print("missing labels:", len(missing_labels))
    print("orphan labels:", len(orphan_labels))

    class_counts = Counter()
    invalid = []

    for label_file in labels:

        for line_no, line in enumerate(
            label_file.read_text(encoding="utf-8").splitlines(),
            start=1
        ):

            parts = line.split()

            if len(parts) != 5:
                invalid.append(
                    f"{label_file.name}: line {line_no}: column_count={len(parts)}"
                )
                continue

            try:
                cls, xc, yc, bw, bh = map(float, parts)
            except ValueError:
                invalid.append(
                    f"{label_file.name}: line {line_no}: non_numeric"
                )
                continue

            if cls != int(cls) or not 0 <= int(cls) <= 3:
                invalid.append(
                    f"{label_file.name}: line {line_no}: invalid_class={cls}"
                )
                continue

            if not (
                0 <= xc <= 1
                and 0 <= yc <= 1
                and 0 < bw <= 1
                and 0 < bh <= 1
            ):
                invalid.append(
                    f"{label_file.name}: line {line_no}: "
                    f"{xc} {yc} {bw} {bh}"
                )
                continue

            # 检查框是否越界
            x1 = xc - bw / 2
            y1 = yc - bh / 2
            x2 = xc + bw / 2
            y2 = yc + bh / 2

            if x1 < 0 or y1 < 0 or x2 > 1 or y2 > 1:
                invalid.append(
                    f"{label_file.name}: line {line_no}: box_out_of_bounds"
                )
                continue

            class_counts[int(cls)] += 1

    print(
        "class counts:",
        dict(sorted(class_counts.items()))
    )

    print("invalid annotations:", len(invalid))

    if invalid:
        print("first invalid examples:")
        for x in invalid[:10]:
            print(" ", x)

    # 图片 hash
    for image_file in images:

        h = file_hash(image_file)

        if h in all_hashes:
            duplicate_groups.append(
                (
                    h,
                    all_hashes[h],
                    f"{split}/{image_file.name}",
                )
            )
        else:
            all_hashes[h] = f"{split}/{image_file.name}"


print("\n" + "=" * 70)
print("HASH AUDIT")
print("=" * 70)

print("unique image hashes:", len(all_hashes))
print("duplicate image pairs:", len(duplicate_groups))

if duplicate_groups:
    print("\nfirst duplicate examples:")
    for item in duplicate_groups[:20]:
        print(item)


print("\n" + "=" * 70)
print("EXPECTED CHECK")
print("=" * 70)

train_count = len(list((ROOT / "train" / "images").glob("*")))
valid_count = len(list((ROOT / "valid" / "images").glob("*")))
test_count = len(list((ROOT / "test" / "images").glob("*")))

print("train == 4838:", train_count == 4838)
print("valid == 950 :", valid_count == 950)
print("test == 921  :", test_count == 921)

print("\nAUDIT COMPLETE")