from __future__ import annotations

"""Audit YOLO annotation schema without modifying the dataset.

Supported row shapes:
- 5 columns: detection -> class + normalized xywh
- >= 7 odd columns: polygon/segmentation -> class + normalized x/y pairs

The source export contains variable-length polygons, so 9 columns is only one
valid polygon size, not a special format by itself.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "valid", "test")
CLASS_NAMES = {0: "bird_drop", 1: "cracked", 2: "dusty", 3: "panel"}


def classify(parts: list[str]):
    n = len(parts)
    try:
        cls = int(parts[0])
    except (ValueError, IndexError):
        cls = None

    if n == 5:
        schema = "detection_5col"
    elif n >= 7 and n % 2 == 1:
        schema = f"polygon_{n}col"
    else:
        schema = f"unexpected_{n}col"
    return schema, cls


def main():
    parser = argparse.ArgumentParser(description="Audit YOLO annotation row formats.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--examples", type=int, default=20)
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()

    overall = Counter()
    split_counts = {s: Counter() for s in SPLITS}
    class_schema = defaultdict(Counter)
    malformed = []
    total_lines = 0
    total_files = 0

    for split in SPLITS:
        label_dir = root / split / "labels"
        if not label_dir.exists():
            print(f"WARNING: missing {label_dir}")
            continue
        for path in sorted(label_dir.glob("*.txt")):
            total_files += 1
            for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                line = raw.strip()
                if not line:
                    continue
                total_lines += 1
                parts = line.split()
                schema, cls = classify(parts)
                overall[schema] += 1
                split_counts[split][schema] += 1
                if cls is not None:
                    class_schema[cls][schema] += 1
                if schema.startswith("unexpected_"):
                    if len(malformed) < args.examples:
                        malformed.append((split, path.name, line_no, schema, raw))

    print(f"Root: {root}")
    print(f"Label files: {total_files}")
    print(f"Annotation lines: {total_lines}")

    print("\nOVERALL SCHEMA COUNTS")
    print(f" detection_5col: {overall['detection_5col']}")
    polygon_total = sum(v for k, v in overall.items() if k.startswith("polygon_"))
    print(f" polygon rows:   {polygon_total}")
    for schema, count in sorted((k, v) for k, v in overall.items() if k.startswith("polygon_")):
        print(f"  {schema}: {count}")
    unexpected_total = sum(v for k, v in overall.items() if k.startswith("unexpected_"))
    print(f" unexpected rows: {unexpected_total}")
    for schema, count in sorted((k, v) for k, v in overall.items() if k.startswith("unexpected_")):
        print(f"  {schema}: {count}")

    print("\nBY SPLIT")
    for split in SPLITS:
        print(split, "|", " | ".join(f"{schema}={count}" for schema, count in sorted(split_counts[split].items())))

    print("\nBY CLASS")
    for cls in sorted(class_schema):
        name = CLASS_NAMES.get(cls, "UNKNOWN")
        print(f"{cls} {name}: " + " | ".join(f"{schema}={count}" for schema, count in sorted(class_schema[cls].items())))

    if malformed:
        print("\nUNEXPECTED FORMAT EXAMPLES")
        for split, name, line_no, schema, raw in malformed:
            print(f"{split} {name}:{line_no} -> {schema} | {raw}")
        if len(malformed) == args.examples:
            print(f"... showing first {args.examples} unexpected rows")

    if not overall:
        status = "REVIEW REQUIRED — no annotations found."
    elif unexpected_total:
        status = "REVIEW REQUIRED — unexpected annotation row shapes found."
    else:
        status = "VALID SCHEMA — rows are either 5-column detection or variable-length polygon annotations."
    print("\nSTATUS:", status)


if __name__ == "__main__":
    main()
