from pathlib import Path
from collections import defaultdict
import hashlib

ROOT = Path(__file__).resolve().parents[1] / "dataset" / "raw" / "v3"
SPLITS = ["train", "valid", "test"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def md5(path):
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


groups = defaultdict(list)

for split in SPLITS:
    image_dir = ROOT / split / "images"
    for p in image_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            groups[md5(p)].append((split, p))

cross_split = [
    group
    for group in groups.values()
    if len({split for split, _ in group}) > 1
]

same_labels = []
different_labels = []
missing_labels = []

for group in cross_split:
    label_contents = {}

    for split, image_path in group:
        label_path = ROOT / split / "labels" / f"{image_path.stem}.txt"

        if not label_path.exists():
            label_contents[split] = None
        else:
            label_contents[split] = label_path.read_text(
                encoding="utf-8"
            ).strip()

    values = list(label_contents.values())

    if None in values:
        missing_labels.append(group)
    elif len(set(values)) == 1:
        same_labels.append(group)
    else:
        different_labels.append(group)

print(f"Cross-split duplicate groups: {len(cross_split)}")
print(f"Same labels:                 {len(same_labels)}")
print(f"Different labels:            {len(different_labels)}")
print(f"Missing labels:              {len(missing_labels)}")

if different_labels:
    print("\nExamples with different labels:")
    for group in different_labels[:10]:
        print()
        for split, image_path in group:
            label_path = ROOT / split / "labels" / f"{image_path.stem}.txt"
            print(f"{split}: {image_path.name}")
            print(
                label_path.read_text(encoding="utf-8").strip()
                if label_path.exists()
                else "<missing>"
            )