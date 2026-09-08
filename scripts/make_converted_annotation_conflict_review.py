from __future__ import annotations

"""Create visual review sheets for post-conversion annotation conflicts.

Read-only: reads a Detection-format dataset and creates side-by-side PNGs for
exact-duplicate images whose converted annotations disagree.
"""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SPLITS = ("train", "valid", "test")
CLASS_NAMES = {0: "bird_drop", 1: "cracked", 2: "dusty", 3: "panel"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_boxes(label_path: Path):
    boxes = []
    if not label_path.exists():
        return boxes
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        p = raw.split()
        if len(p) != 5:
            continue
        try:
            cls, xc, yc, w, h = int(p[0]), *map(float, p[1:])
        except ValueError:
            continue
        boxes.append((cls, xc, yc, w, h))
    return boxes


def source_signature(path: Path, root: Path):
    for split in SPLITS:
        image_dir = root / split / "images"
        if path.parent == image_dir:
            return split, path.stem
    return "?", path.stem


def draw_box(draw, xy, cls):
    x1, y1, x2, y2 = xy
    width = max(2, int(min(draw.im.size) * 0.004))
    color = (255, 60, 60) if cls == 1 else (60, 180, 255) if cls == 3 else (80, 220, 100) if cls == 2 else (255, 180, 50)
    draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
    label = CLASS_NAMES.get(cls, str(cls))
    try:
        font = ImageFont.truetype("arial.ttf", max(14, int(min(draw.im.size) * 0.018)))
    except OSError:
        font = ImageFont.load_default()
    draw.text((x1 + 3, max(0, y1 - 16)), label, fill=color, font=font)


def annotate(path: Path, boxes):
    img = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(img)
    W, H = img.size
    for cls, xc, yc, w, h in boxes:
        x1 = (xc - w / 2) * W
        y1 = (yc - h / 2) * H
        x2 = (xc + w / 2) * W
        y2 = (yc + h / 2) * H
        draw_box(draw, (x1, y1, x2, y2), cls)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    by_hash = defaultdict(list)
    for split in SPLITS:
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        for image_path in sorted(image_dir.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTS:
                by_hash[file_sha256(image_path)].append((split, image_path, read_boxes(label_dir / f"{image_path.stem}.txt")))

    groups = []
    for h, records in by_hash.items():
        if len(records) < 2:
            continue
        signatures = {tuple(sorted((b[0], round(b[1], 5), round(b[2], 5), round(b[3], 5), round(b[4], 5)) for b in rec[2])) for rec in records}
        if len(signatures) > 1:
            groups.append((h, records))

    groups.sort(key=lambda x: x[0])
    print(f"Post-conversion conflict groups: {len(groups)}")

    for idx, (h, records) in enumerate(groups, 1):
        panels = []
        for split, path, boxes in records:
            img = annotate(path, boxes)
            max_w, max_h = 1000, 700
            img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
            header_h = 55
            canvas = Image.new("RGB", (img.width, img.height + header_h), "white")
            canvas.paste(img, (0, header_h))
            d = ImageDraw.Draw(canvas)
            title = f"{split} | {path.name} | boxes={len(boxes)}"
            d.text((8, 8), title, fill="black")
            panels.append(canvas)

        total_w = sum(p.width for p in panels)
        total_h = max(p.height for p in panels)
        sheet = Image.new("RGB", (total_w, total_h), "white")
        x = 0
        for panel in panels:
            sheet.paste(panel, (x, 0))
            x += panel.width
        path = out / f"conflict_{idx:02d}.png"
        sheet.save(path)
        print(f"Created: {path}")
        print(f"  SHA256: {h}")

    print("STATUS: CONVERTED CONFLICT VISUAL REVIEW CREATED")


if __name__ == "__main__":
    main()
