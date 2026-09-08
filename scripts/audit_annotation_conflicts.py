from __future__ import annotations

"""Audit exact-duplicate images whose labels differ.

Read-only: this script never changes images or labels. It reports every exact
pixel-duplicate hash group with differing YOLO annotations, including the
source group, split, image path, and normalized label records.
"""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")
CLASS_NAMES = {0: "bird_drop", 1: "cracked", 2: "dusty", 3: "panel"}


def source_id(filename: str) -> str:
    return filename.split(".rf.", 1)[0] if ".rf." in filename else Path(filename).stem


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_label(path: Path):
    if not path.exists():
        return ("<MISSING>",)
    rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line:
            rows.append(tuple(line.split()))
    return tuple(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    by_hash = defaultdict(list)

    for split in SPLITS:
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        if not image_dir.exists():
            raise FileNotFoundError(f"Missing image directory: {image_dir}")
        if not label_dir.exists():
            raise FileNotFoundError(f"Missing label directory: {label_dir}")

        for image_path in sorted(image_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTS:
                continue
            label_path = label_dir / f"{image_path.stem}.txt"
            record = {
                "split": split,
                "path": image_path,
                "source": source_id(image_path.name),
                "label": read_label(label_path),
            }
            by_hash[file_sha256(image_path)].append(record)

    conflicts = []
    for image_hash, records in by_hash.items():
        if len(records) < 2:
            continue
        label_variants = {r["label"] for r in records}
        if len(label_variants) > 1:
            conflicts.append((image_hash, records))

    print(f"Exact duplicate groups with annotation conflicts: {len(conflicts)}")

    for idx, (image_hash, records) in enumerate(sorted(conflicts), start=1):
        print("\n" + "=" * 78)
        print(f"CONFLICT GROUP {idx}")
        print(f"SHA256: {image_hash}")
        print(f"Copies: {len(records)}")
        sources = sorted({r['source'] for r in records})
        print(f"Source groups: {', '.join(sources)}")

        for r in records:
            print("\n---")
            print(f"split:  {r['split']}")
            print(f"source: {r['source']}")
            print(f"image:  {r['path'].name}")
            print("labels:")
            if r["label"] == ("<MISSING>",):
                print("  <MISSING>")
            elif not r["label"]:
                print("  <EMPTY>")
            else:
                for row in r["label"]:
                    cls = row[0] if row else "?"
                    name = CLASS_NAMES.get(int(cls), "unknown") if cls.isdigit() else "unknown"
                    print(f"  {' '.join(row)}    # {name}")

    print("\nSTATUS:", "REVIEW REQUIRED" if conflicts else "CLEAN")


if __name__ == "__main__":
    main()
