from __future__ import annotations

"""Create visual review sheets for exact-duplicate annotation conflicts.

The script is read-only with respect to the source dataset. It finds exact
pixel duplicates, keeps only groups whose annotations differ, and creates a
PNG sheet showing every copy with its YOLO boxes overlaid. 5-column detection
rows are drawn as rectangles; polygon rows are drawn as polygons.
"""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SPLITS = ("train", "valid", "test")
CLASS_NAMES = {0: "bird_drop", 1: "cracked", 2: "dusty", 3: "panel"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_label(path: Path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if not p:
            continue
        try:
            cls = int(p[0])
            vals = [float(x) for x in p[1:]]
        except ValueError:
            continue
        rows.append((cls, vals))
    return rows


def source_id(name: str) -> str:
    return name.split(".rf.", 1)[0] if ".rf." in name else Path(name).stem


def canonical_rows(rows):
    out = []
    for cls, vals in rows:
        out.append((cls, tuple(round(v, 8) for v in vals)))
    return tuple(sorted(out))


def draw_annotation(draw, size, cls, vals, scale_x, scale_y, offset_x, offset_y):
    w, h = size
    label = CLASS_NAMES.get(cls, str(cls))
    if len(vals) == 4:
        xc, yc, bw, bh = vals
        x1 = (xc - bw / 2) * w * scale_x + offset_x
        y1 = (yc - bh / 2) * h * scale_y + offset_y
        x2 = (xc + bw / 2) * w * scale_x + offset_x
        y2 = (yc + bh / 2) * h * scale_y + offset_y
        draw.rectangle((x1, y1, x2, y2), outline="red", width=3)
        draw.text((x1 + 3, max(offset_y, y1 - 15)), label, fill="red")
    elif len(vals) >= 6 and len(vals) % 2 == 0:
        pts = []
        for i in range(0, len(vals), 2):
            x = vals[i] * w * scale_x + offset_x
            y = vals[i + 1] * h * scale_y + offset_y
            pts.append((x, y))
        if len(pts) >= 3:
            draw.line(pts + [pts[0]], fill="red", width=3, joint="curve")
            draw.text((pts[0][0] + 3, pts[0][1] + 3), label, fill="red")


def load_records(root: Path):
    by_hash = defaultdict(list)
    for split in SPLITS:
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        for image_path in sorted(image_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTS:
                continue
            label_path = label_dir / f"{image_path.stem}.txt"
            rows = parse_label(label_path)
            by_hash[sha256(image_path)].append(
                {
                    "split": split,
                    "source": source_id(image_path.name),
                    "image": image_path,
                    "label": label_path,
                    "rows": rows,
                }
            )
    return by_hash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    root = Path(args.root).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    by_hash = load_records(root)
    conflicts = []
    for h, records in sorted(by_hash.items()):
        if len(records) < 2:
            continue
        schemas = {canonical_rows(r["rows"]) for r in records}
        if len(schemas) > 1:
            conflicts.append((h, records))

    font = ImageFont.load_default()
    created = 0
    for idx, (h, records) in enumerate(conflicts, 1):
        panels = []
        for r in records:
            im = Image.open(r["image"]).convert("RGB")
            im.thumbnail((720, 540))
            canvas = Image.new("RGB", (720, 600), "white")
            ox = (720 - im.width) // 2
            oy = 40
            canvas.paste(im, (ox, oy))
            d = ImageDraw.Draw(canvas)
            d.text((10, 10), f'{r["split"]} | {r["source"]} | {r["image"].name}', fill="black", font=font)
            sx = im.width / Image.open(r["image"]).size[0]
            sy = im.height / Image.open(r["image"]).size[1]
            for cls, vals in r["rows"]:
                draw_annotation(d, Image.open(r["image"]).size, cls, vals, sx, sy, ox, oy)
            panels.append(canvas)

        sheet = Image.new("RGB", (720 * len(panels), 600), "#dddddd")
        for j, p in enumerate(panels):
            sheet.paste(p, (720 * j, 0))
        path = out / f"conflict_{idx:02d}.png"
        sheet.save(path)
        created += 1
        print(f"Created: {path}")
        print(f"  SHA256: {h}")
        for r in records:
            print(f"  {r['split']} | {r['source']} | {r['image'].name}")

    print(f"\nConflict groups: {len(conflicts)}")
    print(f"Review images created: {created}")
    print("STATUS: VISUAL REVIEW REPORT CREATED")


if __name__ == "__main__":
    main()
