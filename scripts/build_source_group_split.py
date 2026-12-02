from __future__ import annotations

"""Build processed/v1_clean from the source-group split optimizer.

This script copies images/labels from raw/v3 without modifying the raw dataset.
The split assignment is deterministic (seed 42, 5000 trials) and source-group
based, so augmented variants of one original source stay in one split.
"""

import argparse
import csv
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from _safety import safe_rmtree

from optimize_source_group_split import (
    IMAGE_EXTS,
    SPLITS,
    CLASS_NAMES,
    TARGET,
    collect_groups,
    evaluate,
    random,
)


def make_assignment(groups, total_images, total_instances, trials=5000, seed=42):
    rng = random.Random(seed)
    sids = list(groups)
    rare_groups = [sid for sid, g in groups.items() if g["instances"][0] > 0]
    best = None

    for _ in range(trials):
        rng.shuffle(sids)
        assignment = {}
        for i, sid in enumerate(rare_groups):
            assignment[sid] = SPLITS[i % 3]
        remaining = [sid for sid in sids if sid not in assignment]
        rng.shuffle(remaining)

        image_counts = Counter()
        inst_counts = {s: Counter() for s in SPLITS}
        for sid, split in assignment.items():
            image_counts[split] += groups[sid]["images"]
            inst_counts[split].update(groups[sid]["instances"])

        for sid in remaining:
            g = groups[sid]
            candidates = list(SPLITS)
            rng.shuffle(candidates)
            best_split = max(
                candidates,
                key=lambda sp: (
                    TARGET[sp] * total_images - image_counts[sp]
                    + 2.0 * sum(
                        TARGET[sp] * total_instances[c]
                        - inst_counts[sp][c]
                        for c in range(4)
                    )
                ),
            )
            assignment[sid] = best_split
            image_counts[best_split] += g["images"]
            inst_counts[best_split].update(g["instances"])

        result = evaluate(assignment, groups, total_images, total_instances)
        if best is None or result[0] < best[0]:
            best = (result[0], assignment.copy())

    return best[0], best[1]


def source_id(filename: str) -> str:
    return filename.split(".rf.", 1)[0] if ".rf." in filename else Path(filename).stem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Raw dataset root, e.g. dataset/raw/v3")
    parser.add_argument("--out", default=None, help="Output directory; default is sibling processed/v1_clean")
    parser.add_argument("--trials", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Delete an existing output directory first")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    if args.out:
        out = Path(args.out).expanduser().resolve()
    else:
        out = root.parent.parent / "processed" / "v1_clean"

    if not (root / "train" / "images").is_dir():
        raise SystemExit(f"Raw dataset not found: {root}")

    if out.exists() and not args.force:
        raise SystemExit(f"Output already exists: {out}\nUse --force only if you intentionally want to rebuild it.")
    safe_rmtree(out, root)

    groups = collect_groups(root)
    total_images = sum(g["images"] for g in groups.values())
    total_instances = Counter()
    for g in groups.values():
        total_instances.update(g["instances"])

    score, assignment = make_assignment(
        groups, total_images, total_instances, trials=args.trials, seed=args.seed
    )

    out.mkdir(parents=True, exist_ok=True)
    copied = Counter()
    manifest_rows = []
    for original_split in SPLITS:
        image_dir = root / original_split / "images"
        label_dir = root / original_split / "labels"
        for image_path in image_dir.iterdir():
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTS:
                continue
            sid = source_id(image_path.name)
            target_split = assignment[sid]
            dst_img = out / target_split / "images" / image_path.name
            dst_lbl = out / target_split / "labels" / f"{image_path.stem}.txt"
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            dst_lbl.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, dst_img)
            src_lbl = label_dir / f"{image_path.stem}.txt"
            if not src_lbl.exists():
                raise SystemExit(f"Missing label for image: {image_path}")
            shutil.copy2(src_lbl, dst_lbl)
            copied[target_split] += 1
            manifest_rows.append([image_path.name, sid, target_split, original_split])

    yaml = """train: ../train/images\nval: ../valid/images\ntest: ../test/images\n\nnc: 4\nnames: ['bird_drop', 'cracked', 'dusty', 'panel']\n"""
    (out / "data.yaml").write_text(yaml, encoding="utf-8")

    with (out / "source_group_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "source_group", "new_split", "original_split"])
        writer.writerows(sorted(manifest_rows))

    # Re-read the built dataset and report final counts.
    built_groups = collect_groups(out)
    built_total_images = sum(g["images"] for g in built_groups.values())
    built_total_instances = Counter()
    for g in built_groups.values():
        built_total_instances.update(g["instances"])

    group_sets = {s: set() for s in SPLITS}
    image_counts = Counter()
    inst_counts = {s: Counter() for s in SPLITS}
    for sid, split in assignment.items():
        group_sets[split].add(sid)
        image_counts[split] += groups[sid]["images"]
        inst_counts[split].update(groups[sid]["instances"])

    print(f"Created: {out}")
    print(f"Best score: {score:.6f}")
    print(f"Images: {built_total_images} (expected {total_images})")
    print("Instances:", ", ".join(f"{c}={built_total_instances[c]} {CLASS_NAMES[c]}" for c in range(4)))
    print()
    for split in SPLITS:
        print(f"{split}: groups={len(group_sets[split])} images={image_counts[split]} share={image_counts[split]/total_images:.1%}")
        print("  " + " | ".join(f"{c} {CLASS_NAMES[c]}={inst_counts[split][c]}" for c in range(4)))
    print()
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            print(f"{left} ∩ {right}: {len(group_sets[left] & group_sets[right])}")


if __name__ == "__main__":
    main()
