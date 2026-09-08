from __future__ import annotations

"""Audit the final clean YOLO detection dataset without modifying it."""

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "valid", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {0: "bird_drop", 1: "cracked", 2: "dusty", 3: "panel"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source_id(filename: str) -> str:
    return filename.split(".rf.", 1)[0] if ".rf." in filename else Path(filename).stem


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    root = Path(args.root).expanduser().resolve()

    records = []
    class_counts = {s: Counter() for s in SPLITS}
    invalid_rows = []
    missing_labels = []
    duplicate_hashes = defaultdict(list)
    source_sets = {s: set() for s in SPLITS}

    for split in SPLITS:
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        if not image_dir.exists() or not label_dir.exists():
            raise FileNotFoundError(f"Missing split directory: {split}")

        images = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        labels = sorted(label_dir.glob("*.txt"))
        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}

        missing_for_images = sorted(image_stems - label_stems)
        orphan_labels = sorted(label_stems - image_stems)
        for stem in missing_for_images:
            missing_labels.append((split, stem))
        for stem in orphan_labels:
            invalid_rows.append((split, f"ORPHAN_LABEL:{stem}", 0, "label has no image"))

        for image in images:
            label = label_dir / f"{image.stem}.txt"
            if not label.exists():
                continue
            h = sha256(image)
            duplicate_hashes[h].append((split, image.name))
            source_sets[split].add(source_id(image.name))
            records.append((split, image, label))

            for line_no, raw in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    invalid_rows.append((split, label.name, line_no, f"{len(parts)} columns"))
                    continue
                try:
                    cls = int(parts[0])
                    vals = [float(x) for x in parts[1:]]
                except ValueError:
                    invalid_rows.append((split, label.name, line_no, "non-numeric"))
                    continue
                if cls not in CLASS_NAMES:
                    invalid_rows.append((split, label.name, line_no, f"invalid class {cls}"))
                    continue
                if not all(0.0 <= x <= 1.0 for x in vals):
                    invalid_rows.append((split, label.name, line_no, "coordinate outside [0,1]"))
                    continue
                class_counts[split][cls] += 1

    cross_split = {
        h: members for h, members in duplicate_hashes.items()
        if len({s for s, _ in members}) > 1
    }
    within_split = {
        h: members for h, members in duplicate_hashes.items()
        if len(members) > 1 and len({s for s, _ in members}) == 1
    }

    print(f"Root: {root}")
    print(f"Images: {len(records)}")
    print(f"Unique exact hashes: {len(duplicate_hashes)}")
    print(f"Cross-split exact duplicate groups: {len(cross_split)}")
    print(f"Within-split exact duplicate groups: {len(within_split)}")
    print(f"Missing labels: {len(missing_labels)}")
    print(f"Invalid/orphan annotation issues: {len(invalid_rows)}")

    print("\nCLASS COUNTS")
    for split in SPLITS:
        print(split, " | ".join(f"{c} {CLASS_NAMES[c]}={class_counts[split][c]}" for c in range(4)))

    print("\nSOURCE GROUP OVERLAP")
    ok_source = True
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            overlap = source_sets[left] & source_sets[right]
            print(f"{left} ∩ {right}: {len(overlap)}")
            ok_source &= not overlap

    print("\nEXACT HASH OVERLAP")
    ok_hash = True
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            left_hashes = {h for h, members in duplicate_hashes.items() if any(s == left for s, _ in members)}
            right_hashes = {h for h, members in duplicate_hashes.items() if any(s == right for s, _ in members)}
            overlap = left_hashes & right_hashes
            print(f"{left} ∩ {right}: {len(overlap)}")
            ok_hash &= not overlap

    if cross_split:
        print("\nCROSS-SPLIT DUPLICATES:")
        for h, members in list(cross_split.items())[:10]:
            print(h, members)
    if within_split:
        print("\nWITHIN-SPLIT DUPLICATES:")
        for h, members in list(within_split.items())[:10]:
            print(h, members)
    if missing_labels:
        print("\nMISSING LABELS:")
        for item in missing_labels[:10]:
            print(item)
    if invalid_rows:
        print("\nINVALID ISSUES:")
        for item in invalid_rows[:20]:
            print(item)

    status = "VALID — final clean dataset passes audit." if (
        len(cross_split) == 0 and len(within_split) == 0 and not missing_labels and not invalid_rows
    ) else "REVIEW REQUIRED — final clean dataset still has audit issues."
    print("\nSTATUS:", status)


if __name__ == "__main__":
    main()
