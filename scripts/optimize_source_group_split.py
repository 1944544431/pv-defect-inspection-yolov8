from __future__ import annotations

"""Search for a source-group-disjoint split with class-aware balance.

Read-only: this script never modifies the dataset. It treats every source image
family (everything before '.rf.') as an indivisible unit, so augmented variants
of the same source cannot cross train/valid/test.
"""

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")
CLASS_NAMES = {0: "bird_drop", 1: "cracked", 2: "dusty", 3: "panel"}
TARGET = {"train": 0.70, "valid": 0.15, "test": 0.15}


def source_id(filename: str) -> str:
    return filename.split(".rf.", 1)[0] if ".rf." in filename else Path(filename).stem


def collect_groups(root: Path):
    groups = defaultdict(lambda: {"images": 0, "instances": Counter()})
    for split in SPLITS:
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        for image_path in image_dir.iterdir():
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTS:
                continue
            sid = source_id(image_path.name)
            g = groups[sid]
            g["images"] += 1
            label_path = label_dir / f"{image_path.stem}.txt"
            if label_path.exists():
                for line in label_path.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if parts:
                        g["instances"][int(parts[0])] += 1
    return groups


def evaluate(assignment, groups, total_images, total_instances):
    image_counts = Counter()
    inst_counts = {s: Counter() for s in SPLITS}
    group_counts = Counter()
    for sid, split in assignment.items():
        group_counts[split] += 1
        image_counts[split] += groups[sid]["images"]
        inst_counts[split].update(groups[sid]["instances"])

    score = 0.0
    # Image balance matters, but class balance matters more.
    for split in SPLITS:
        score += 8.0 * ((image_counts[split] / total_images) - TARGET[split]) ** 2
        for cls in range(4):
            total_cls = total_instances[cls]
            if total_cls:
                observed = inst_counts[split][cls] / total_cls
                score += 25.0 * (observed - TARGET[split]) ** 2

    # Every split should contain every class. This is critical for a usable
    # four-class benchmark. Missing a class is heavily penalized.
    for split in SPLITS:
        for cls in range(4):
            if inst_counts[split][cls] == 0:
                score += 1000.0

    # The rarest class needs a minimum amount of evidence in validation/test.
    if inst_counts["valid"][0] < max(10, round(total_instances[0] * 0.10)):
        score += 100.0
    if inst_counts["test"][0] < max(10, round(total_instances[0] * 0.10)):
        score += 100.0

    return score, image_counts, inst_counts, group_counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--trials", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    groups = collect_groups(root)
    total_images = sum(g["images"] for g in groups.values())
    total_instances = Counter()
    for g in groups.values():
        total_instances.update(g["instances"])

    rare_groups = [sid for sid, g in groups.items() if g["instances"][0] > 0]
    print(f"Source groups: {len(groups)}")
    print(f"Images:        {total_images}")
    print("Total instances:", ", ".join(f"{i}={total_instances[i]}" for i in range(4)))
    print("Bird-drop source groups:", len(rare_groups))
    print()

    rng = random.Random(args.seed)
    sids = list(groups)

    best = None
    for _ in range(args.trials):
        rng.shuffle(sids)
        assignment = {}
        # First, guarantee all bird-drop source groups are spread across splits.
        for i, sid in enumerate(rare_groups):
            assignment[sid] = SPLITS[i % 3]
        remaining = [sid for sid in sids if sid not in assignment]
        rng.shuffle(remaining)

        # Assign remaining groups greedily to the currently most under-targeted split.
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
            best = (result[0], assignment.copy(), result[1], result[2], result[3])

    score, assignment, image_counts, inst_counts, group_counts = best
    print(f"Best score: {score:.6f}")
    print("\nSPLIT SUMMARY")
    for split in SPLITS:
        print(
            f"{split.upper():5} groups={group_counts[split]:3d} "
            f"images={image_counts[split]:4d} "
            f"share={image_counts[split]/total_images:.1%}"
        )
        print("  " + " | ".join(
            f"{cls} {CLASS_NAMES[cls]}: {inst_counts[split][cls]}"
            for cls in range(4)
        ))

    print("\nCLASS COVERAGE")
    for split in SPLITS:
        print(
            split,
            " | ".join(
                f"{CLASS_NAMES[c]}={inst_counts[split][c]}"
                for c in range(4)
            ),
        )

    print("\nBIRD-DROP SOURCE GROUP ASSIGNMENT")
    for sid in sorted(rare_groups):
        print(f"{sid} -> {assignment[sid]}")

    print("\nSOURCE GROUP OVERLAP")
    ok = True
    sets = {s: {sid for sid, sp in assignment.items() if sp == s} for s in SPLITS}
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            overlap = sorted(sets[left] & sets[right])
            print(f"{left} ∩ {right}: {len(overlap)}")
            ok &= not overlap

    print("\nSTATUS:", "VALID — source-group-disjoint candidate." if ok else "INVALID — overlap detected.")


if __name__ == "__main__":
    main()
