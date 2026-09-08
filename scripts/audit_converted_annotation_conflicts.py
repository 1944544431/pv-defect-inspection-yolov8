from __future__ import annotations

"""Audit exact-duplicate annotation conflicts after polygon-to-box conversion.

The source images are not modified. This compares the already converted
5-column YOLO detection labels and reports how much two annotations differ.
"""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")
CLASS_NAMES = {0: "bird_drop", 1: "cracked", 2: "dusty", 3: "panel"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_boxes(path: Path):
    rows = []
    if not path.exists():
        return rows
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = raw.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"Non-5-column row: {path}:{line_no}")
        rows.append((int(parts[0]), *map(float, parts[1:])))
    return rows


def box_iou(a, b):
    _, ax, ay, aw, ah = a
    _, bx, by, bw, bh = b
    al, ar = ax - aw / 2, ax + aw / 2
    at, ab = ay - ah / 2, ay + ah / 2
    bl, br = bx - bw / 2, bx + bw / 2
    bt, bb = by - bh / 2, by + bh / 2
    iw = max(0.0, min(ar, br) - max(al, bl))
    ih = max(0.0, min(ab, bb) - max(at, bt))
    inter = iw * ih
    ua = aw * ah + bw * bh - inter
    return inter / ua if ua > 0 else 0.0


def compare(a, b):
    """Greedy class-wise matching; return unmatched counts and matched IoUs."""
    used = set()
    matched = []
    for ia, box_a in enumerate(a):
        candidates = [
            (box_iou(box_a, box_b), ib)
            for ib, box_b in enumerate(b)
            if ib not in used and box_a[0] == box_b[0]
        ]
        if candidates:
            iou, ib = max(candidates)
            used.add(ib)
            matched.append((box_a[0], iou))
    unmatched_a = len(a) - len(matched)
    unmatched_b = len(b) - len(used)
    return matched, unmatched_a, unmatched_b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Converted 5-column dataset")
    parser.add_argument("--min-iou", type=float, default=0.90)
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()

    by_hash = defaultdict(list)
    total = 0
    for split in SPLITS:
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        for image in sorted(image_dir.iterdir()):
            if not image.is_file() or image.suffix.lower() not in IMAGE_EXTS:
                continue
            total += 1
            by_hash[sha256(image)].append(
                (split, image.name, read_boxes(label_dir / f"{image.stem}.txt"))
            )

    duplicate_groups = {h: items for h, items in by_hash.items() if len(items) > 1}
    conflicts = []
    for h, items in duplicate_groups.items():
        baseline = items[0][2]
        group_conflict = False
        pair_stats = []
        for item in items[1:]:
            matched, ua, ub = compare(baseline, item[2])
            low_iou = [x for x in matched if x[1] < args.min_iou]
            if ua or ub or low_iou:
                group_conflict = True
            pair_stats.append((item, matched, ua, ub, low_iou))
        if group_conflict:
            conflicts.append((h, items, pair_stats))

    print(f"Images: {total}")
    print(f"Exact duplicate groups: {len(duplicate_groups)}")
    print(f"Groups with post-conversion conflicts: {len(conflicts)}")
    print()

    for idx, (h, items, pair_stats) in enumerate(conflicts, 1):
        print("=" * 78)
        print(f"CONFLICT GROUP {idx}")
        print(f"SHA256: {h}")
        for split, name, boxes in items:
            print(f"{split:5} {name} boxes={len(boxes)}")
            for box in boxes:
                print("  ", CLASS_NAMES.get(box[0], str(box[0])), *(f"{v:.6f}" for v in box[1:]))
        for item, matched, ua, ub, low_iou in pair_stats:
            print(f"Compared with {item[0]} {item[1]}")
            print(f"  unmatched baseline boxes: {ua}")
            print(f"  unmatched compared boxes: {ub}")
            if low_iou:
                print("  low-IoU matches:", ", ".join(f"class={c}, IoU={iou:.3f}" for c, iou in low_iou))

    print()
    status = "PASS — no post-conversion annotation conflicts." if not conflicts else "REVIEW REQUIRED — post-conversion conflicts remain."
    print("STATUS:", status)


if __name__ == "__main__":
    main()
