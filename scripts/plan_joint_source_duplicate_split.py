from __future__ import annotations

"""Plan a train/valid/test split using both source groups and exact duplicates.

Read-only: this script never modifies the dataset. Images are grouped by source
family, and whole source families are assigned to one split. Exact duplicate
hashes are then verified as a hard no-cross-split constraint. The planner is
class-aware and tries to keep the four classes near 70/15/15 while ensuring
bird_drop appears in all splits when possible.
"""

import argparse
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")
CLASS_NAMES = {0: "bird_drop", 1: "cracked", 2: "dusty", 3: "panel"}
TARGET = {"train": 0.70, "valid": 0.15, "test": 0.15}


def source_id(filename: str) -> str:
    return filename.split(".rf.", 1)[0] if ".rf." in filename else Path(filename).stem


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_instances(label_path: Path) -> Counter:
    counts = Counter()
    if not label_path.exists():
        return counts
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            counts[int(parts[0])] += 1
        except (ValueError, IndexError):
            continue
    return counts


def collect_records(root: Path):
    records = []
    for split in SPLITS:
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        if not image_dir.exists():
            raise FileNotFoundError(f"Missing image directory: {image_dir}")
        if not label_dir.exists():
            raise FileNotFoundError(f"Missing label directory: {label_dir}")
        for image_path in sorted(image_dir.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTS:
                records.append(
                    {
                        "split": split,
                        "path": image_path,
                        "source": source_id(image_path.name),
                        "hash": file_sha256(image_path),
                        "instances": read_instances(label_dir / f"{image_path.stem}.txt"),
                    }
                )
    return records


def build_source_groups(records):
    groups = defaultdict(list)
    for record in records:
        groups[record["source"]].append(record)
    return groups


def evaluate(source_assignment, source_groups, total_images, total_instances):
    image_counts = Counter()
    inst_counts = {s: Counter() for s in SPLITS}

    for sid, split in source_assignment.items():
        for record in source_groups[sid]:
            image_counts[split] += 1
            inst_counts[split].update(record["instances"])

    score = 0.0
    for split in SPLITS:
        score += 10.0 * ((image_counts[split] / total_images) - TARGET[split]) ** 2
        for cls in range(4):
            if total_instances[cls]:
                observed = inst_counts[split][cls] / total_instances[cls]
                score += 30.0 * (observed - TARGET[split]) ** 2

    for split in SPLITS:
        for cls in range(4):
            if inst_counts[split][cls] == 0:
                score += 1000.0

    bird_min = max(10, round(total_instances[0] * 0.10))
    if inst_counts["valid"][0] < bird_min:
        score += 150.0
    if inst_counts["test"][0] < bird_min:
        score += 150.0

    return score, image_counts, inst_counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--trials", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    records = collect_records(root)
    source_groups = build_source_groups(records)
    total_images = len(records)

    total_instances = Counter()
    for record in records:
        total_instances.update(record["instances"])

    hash_to_records = defaultdict(list)
    for record in records:
        hash_to_records[record["hash"]].append(record)
    duplicate_hashes = {h: rs for h, rs in hash_to_records.items() if len(rs) > 1}
    cross_split_duplicate_hashes = {
        h: rs for h, rs in duplicate_hashes.items() if len({r["split"] for r in rs}) > 1
    }

    # A valid joint split is possible only if an exact duplicate hash is not
    # found in multiple source groups. If it is, source-group and exact-hash
    # constraints conflict, so the data itself needs deduplication first.
    hash_sources = {
        h: {r["source"] for r in rs}
        for h, rs in duplicate_hashes.items()
    }
    conflicting_constraints = {
        h: sources for h, sources in hash_sources.items() if len(sources) > 1
    }

    print(f"Images: {total_images}")
    print(f"Unique source groups: {len(source_groups)}")
    print(f"Exact duplicate groups: {len(duplicate_hashes)}")
    print(f"Cross-split exact duplicate groups: {len(cross_split_duplicate_hashes)}")
    print(
        "Total instances:",
        ", ".join(f"{i}={total_instances[i]}" for i in range(4)),
    )
    print(f"Bird-drop source groups: {sum(1 for g in source_groups.values() if any(r['instances'][0] > 0 for r in g))}")

    if conflicting_constraints:
        print(
            f"WARNING: {len(conflicting_constraints)} exact-duplicate groups span multiple source groups."
        )
        print("A single split cannot satisfy both constraints for those groups.")

    # If exact duplicates stay within one source group, source-group assignment
    # automatically keeps them together. Those are the normal cases in this dataset.
    problematic_hashes = []
    for h, rs in cross_split_duplicate_hashes.items():
        label_signatures = {
            tuple(sorted(r["instances"].items())) for r in rs
        }
        if len(label_signatures) > 1:
            problematic_hashes.append(h)

    rng = random.Random(args.seed)
    source_ids = list(source_groups)
    rare_sources = sorted(
        sid for sid, group in source_groups.items()
        if any(r["instances"][0] > 0 for r in group)
    )

    best = None
    for _ in range(args.trials):
        rng.shuffle(source_ids)
        assignment = {}

        # Spread the rare bird_drop source groups first.
        for i, sid in enumerate(rare_sources):
            assignment[sid] = SPLITS[i % 3]

        remaining = [sid for sid in source_ids if sid not in assignment]
        rng.shuffle(remaining)

        image_counts = Counter()
        inst_counts = {s: Counter() for s in SPLITS}
        for sid, split in assignment.items():
            for record in source_groups[sid]:
                image_counts[split] += 1
                inst_counts[split].update(record["instances"])

        for sid in remaining:
            group = source_groups[sid]
            group_instances = Counter()
            for record in group:
                group_instances.update(record["instances"])
            group_images = len(group)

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
            image_counts[best_split] += group_images
            inst_counts[best_split].update(group_instances)

        result = evaluate(assignment, source_groups, total_images, total_instances)
        if best is None or result[0] < best[0]:
            best = (result[0], assignment.copy(), result[1], result[2])

    score, assignment, image_counts, inst_counts = best
    print(f"\nBest score: {score:.6f}")
    print("\nSPLIT SUMMARY")
    for split in SPLITS:
        print(
            f"{split.upper():5} groups={sum(1 for s in assignment.values() if s == split):3d} "
            f"images={image_counts[split]:4d} share={image_counts[split] / total_images:.1%}"
        )
        print(
            "  "
            + " | ".join(
                f"{cls} {CLASS_NAMES[cls]}: {inst_counts[split][cls]}"
                for cls in range(4)
            )
        )

    print("\nBIRD-DROP SOURCE GROUP ASSIGNMENT")
    for sid in rare_sources:
        print(f"{sid} -> {assignment[sid]}")

    print("\nSOURCE GROUP OVERLAP")
    source_sets = {
        split: {sid for sid, sp in assignment.items() if sp == split}
        for split in SPLITS
    }
    ok_source = True
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1 :]:
            overlap = source_sets[left] & source_sets[right]
            print(f"{left} ∩ {right}: {len(overlap)}")
            ok_source &= not overlap

    print("\nEXACT HASH OVERLAP")
    hash_sets = {split: set() for split in SPLITS}
    for record in records:
        hash_sets[assignment[record["source"]]].add(record["hash"])
    ok_hash = True
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1 :]:
            overlap = hash_sets[left] & hash_sets[right]
            print(f"{left} ∩ {right}: {len(overlap)}")
            ok_hash &= not overlap

    print(f"\nCross-split duplicate label-conflict groups: {len(problematic_hashes)}")
    if problematic_hashes:
        print("WARNING: manual annotation review is required for these groups.")

    if conflicting_constraints:
        print("STATUS: REVIEW REQUIRED — source-group and exact-hash constraints conflict in the raw data.")
    elif ok_source and ok_hash and not problematic_hashes:
        print("STATUS: VALID — joint source-group + exact-duplicate candidate.")
    else:
        print("STATUS: REVIEW REQUIRED — duplicate or annotation conflicts remain.")


if __name__ == "__main__":
    main()
