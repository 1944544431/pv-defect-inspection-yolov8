from __future__ import annotations

"""Audit YOLO annotation schema without modifying the dataset."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "valid", "test")
CLASS_NAMES = {0: "bird_drop", 1: "cracked", 2: "dusty", 3: "panel"}


def main():
    parser = argparse.ArgumentParser(description="Audit YOLO annotation column formats.")
    parser.add_argument("--root", required=True)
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
                n = len(parts)
                overall[n] += 1
                split_counts[split][n] += 1
                try:
                    cls = int(parts[0])
                except (ValueError, IndexError):
                    cls = None
                if cls is not None:
                    class_schema[cls][n] += 1
                expected = {5, 9}
                if n not in expected:
                    malformed.append((split, path.name, line_no, n, raw))

    print(f"Root: {root}")
    print(f"Label files: {total_files}")
    print(f"Annotation lines: {total_lines}")
    print("\nOVERALL COLUMN COUNTS")
    for n, count in sorted(overall.items()):
        kind = "YOLO detection (5)" if n == 5 else "YOLO OBB/polygon (9)" if n == 9 else "UNEXPECTED"
        print(f"{n:2d} columns: {count:6d}  {kind}")

    print("\nBY SPLIT")
    for split in SPLITS:
        print(split, "|", " | ".join(f"{n} cols={c}" for n, c in sorted(split_counts[split].items())))

    print("\nBY CLASS")
    for cls in sorted(class_schema):
        name = CLASS_NAMES.get(cls, "UNKNOWN")
        print(f"{cls} {name}: " + " | ".join(f"{n} cols={c}" for n, c in sorted(class_schema[cls].items())))

    print("\nUNEXPECTED FORMAT LINES:", len(malformed))
    for split, name, line_no, n, raw in malformed[:20]:
        print(f"{split} {name}:{line_no} -> {n} columns | {raw}")
    if len(malformed) > 20:
        print(f"... {len(malformed) - 20} more")

    if not overall:
        status = "REVIEW REQUIRED — no annotations found."
    elif malformed:
        status = "REVIEW REQUIRED — unexpected annotation column counts found."
    elif set(overall).issubset({5}):
        status = "VALID — all annotations use 5-column YOLO detection format."
    elif set(overall).issubset({9}):
        status = "VALID — all annotations use 9-column YOLO OBB/polygon format."
    else:
        status = "REVIEW REQUIRED — multiple annotation schemas are present."
    print("\nSTATUS:", status)


if __name__ == "__main__":
    main()
