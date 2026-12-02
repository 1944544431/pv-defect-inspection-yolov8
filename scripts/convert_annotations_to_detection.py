from __future__ import annotations

"""Convert mixed YOLO detection/polygon annotations to 5-column detection boxes.

Read-only by default: writes a converted dataset to a separate output root.
Existing 5-column detection rows are preserved. Variable-length polygon rows
(class + x/y pairs) are converted to the tight axis-aligned bounding box of the
polygon. The source dataset is never modified.
"""

import argparse
import shutil
from collections import Counter
from pathlib import Path

from _safety import safe_rmtree

SPLITS = ("train", "valid", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {0: "bird_drop", 1: "cracked", 2: "dusty", 3: "panel"}


def polygon_to_box(parts: list[str]) -> list[str]:
    if len(parts) < 9 or (len(parts) - 1) % 2 != 0:
        raise ValueError("not a valid polygon row")
    cls = int(parts[0])
    coords = [float(x) for x in parts[1:]]
    xs = coords[0::2]
    ys = coords[1::2]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    xc = (xmin + xmax) / 2.0
    yc = (ymin + ymax) / 2.0
    w = xmax - xmin
    h = ymax - ymin
    return [str(cls), f"{xc:.10f}", f"{yc:.10f}", f"{w:.10f}", f"{h:.10f}"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Raw YOLO dataset root")
    parser.add_argument("--output", required=True, help="Separate output root")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {output}. Use --overwrite to replace it.")
    safe_rmtree(output, root)
    output.mkdir(parents=True)

    totals = Counter()
    split_totals = {s: Counter() for s in SPLITS}
    files = 0
    rows = 0

    for split in SPLITS:
        src_img = root / split / "images"
        src_lbl = root / split / "labels"
        dst_img = output / split / "images"
        dst_lbl = output / split / "labels"
        if not src_img.exists() or not src_lbl.exists():
            raise FileNotFoundError(f"Missing split directories under {root}: {split}")
        dst_img.mkdir(parents=True)
        dst_lbl.mkdir(parents=True)

        for image_path in sorted(src_img.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTS:
                continue
            files += 1
            shutil.copy2(image_path, dst_img / image_path.name)
            src_label = src_lbl / f"{image_path.stem}.txt"
            dst_label = dst_lbl / src_label.name
            out_lines = []
            for raw in src_label.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                rows += 1
                n = len(parts)
                if n == 5:
                    new_parts = parts
                    schema = "detection_5col"
                elif n >= 9 and (n - 1) % 2 == 0:
                    new_parts = polygon_to_box(parts)
                    schema = "polygon_to_box"
                else:
                    raise ValueError(f"Unexpected annotation format: {src_label}: {n} columns")

                cls = int(new_parts[0])
                if cls not in CLASS_NAMES:
                    raise ValueError(f"Invalid class {cls} in {src_label}")
                out_lines.append(" ".join(new_parts))
                totals[schema] += 1
                split_totals[split][schema] += 1

            dst_label.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")

    # Copy the dataset yaml when present and rewrite split paths for the new root.
    src_yaml = root / "data.yaml"
    if src_yaml.exists():
        text = src_yaml.read_text(encoding="utf-8")
        text = text.replace("train: ../train/images", "train: train/images")
        text = text.replace("val: ../valid/images", "val: valid/images")
        text = text.replace("test: ../test/images", "test: test/images")
        (output / "data.yaml").write_text(text, encoding="utf-8")

    print(f"Output: {output}")
    print(f"Images copied: {files}")
    print(f"Annotation rows: {rows}")
    print(f"Preserved 5-col rows: {totals['detection_5col']}")
    print(f"Converted polygon rows: {totals['polygon_to_box']}")
    for split in SPLITS:
        print(
            f"{split}: 5-col={split_totals[split]['detection_5col']} "
            f"polygon->box={split_totals[split]['polygon_to_box']}"
        )
    print("STATUS: CONVERTED — source dataset was not modified.")


if __name__ == "__main__":
    main()
