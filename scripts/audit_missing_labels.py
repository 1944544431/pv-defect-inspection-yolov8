"""Audit image/label pairing across dataset roots.

A missing label is silently treated as "this image has no objects" by most
readers in this repository, which shrinks the recall denominator and can only
push the score up. This script makes the condition visible and can gate a
rebuild through its exit code.

Usage:

    python scripts/audit_missing_labels.py                  # dataset/processed/*
    python scripts/audit_missing_labels.py --root <dir> ... # explicit roots
    python scripts/audit_missing_labels.py --strict         # also fail on orphans

Exit codes: 0 clean, 1 missing labels (or orphans with --strict), 2 no dataset.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, NamedTuple

SPLITS = ("train", "valid", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class SplitAudit(NamedTuple):
    root: str
    split: str
    images: int
    labels: int
    missing: int
    orphan: int


def audit_split(root: Path, split: str) -> SplitAudit:
    image_dir = root / split / "images"
    label_dir = root / split / "labels"

    images = (
        sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if image_dir.is_dir()
        else []
    )
    labels = (
        sorted(p for p in label_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt")
        if label_dir.is_dir()
        else []
    )

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}
    return SplitAudit(
        root=root.name,
        split=split,
        images=len(images),
        labels=len(labels),
        missing=len(image_stems - label_stems),
        orphan=len(label_stems - image_stems),
    )


def audit_root(root: Path) -> List[SplitAudit]:
    return [audit_split(root, split) for split in SPLITS if (root / split).is_dir()]


def discover_roots(base: Path) -> List[Path]:
    return sorted(
        p for p in base.iterdir() if p.is_dir() and any((p / split).is_dir() for split in SPLITS)
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", action="append", type=Path,
                        help="dataset root (repeatable); default: every dataset/processed/*")
    parser.add_argument("--strict", action="store_true",
                        help="also fail when a label has no matching image")
    args = parser.parse_args(argv)

    base = Path(__file__).resolve().parent.parent / "dataset" / "processed"
    if args.root:
        roots = [Path(r).expanduser().resolve() for r in args.root]
    elif base.is_dir():
        roots = discover_roots(base)
    else:
        roots = []

    if not roots:
        print(f"No dataset roots found under {base}", file=sys.stderr)
        return 2

    rows: List[SplitAudit] = []
    for root in roots:
        if not root.is_dir():
            print(f"[SKIP] not a directory: {root}", file=sys.stderr)
            continue
        rows.extend(audit_root(root))

    if not rows:
        print("No train/valid/test splits found in the given roots", file=sys.stderr)
        return 2

    width = max(len(row.root) for row in rows)
    print(f"{'dataset':<{width}}  {'split':<5}  {'images':>7}  {'labels':>7}  {'missing':>7}  {'orphan':>6}")
    for row in rows:
        print(f"{row.root:<{width}}  {row.split:<5}  {row.images:>7}  {row.labels:>7}  "
              f"{row.missing:>7}  {row.orphan:>6}")

    total_images = sum(row.images for row in rows)
    total_missing = sum(row.missing for row in rows)
    total_orphan = sum(row.orphan for row in rows)
    print(f"\nimages={total_images}  missing_labels={total_missing}  orphan_labels={total_orphan}")

    if total_missing:
        print("FAIL: some images have no label. Readers that treat them as empty will inflate recall.",
              file=sys.stderr)
        return 1
    if args.strict and total_orphan:
        print("FAIL: some labels have no matching image (--strict).", file=sys.stderr)
        return 1
    print("OK: every image has a label file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
