from __future__ import annotations

"""Plan a train/valid/test split using both source groups and exact duplicates.

Read-only: this script never modifies the dataset. Images are grouped by the
combination of source-group identity and exact pixel hash, so no source family
or exact duplicate image can cross splits. The planner is class-aware and
tries to keep the four classes near 70/15/15 while ensuring bird_drop appears
in all splits when possible.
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


def collect_units(root: Path):
    """Return units keyed by (source_id, image_hash).

    Keeping source_id in the key is intentional: source-group separation is a
    hard constraint, while exact duplicates are also prevented from crossing
    splits. Each unit may contain one or more files from the same source/hash.
    """
    image_records = []
    for split in SPLITS:
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        if not image_dir.exists():
            raise FileNotFoundError(f"Missing image directory: {image_dir}")
        if not label_dir.exists():
            raise FileNotFoundError(f"Missing label directory: {label_dir}")
        for image_path in sorted(image_dir.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTS:
                image_records.append(
                    {
                        "split": split,
                        "path": image_path,
                        "source": source_id(image_path.name),
                        "hash": file_sha256(image_path),
                        "instances": read_instances(label_dir / f"{image_path.stem}.txt"),
                    }
                )

    units = {}
    for r in image_records:
        key = (r["source"], r["hash"])
        u = units.setdefault(
            key,
            {"source": r["source"], "hash": r["hash"], "images": [], "instances": Counter()},
        )
        u["images"].append(r)
        u["instances"].update(r["instances"])
    return units, image_records


def evaluate(assignment, units, total_images, total_instances):
    image_counts = Counter()
    inst_counts = {s: Counter() for s in SPLITS}
    source_sets = {s: set() for s in SPLITS}
    hash_sets = {s: set() for s in SPLITS}

    for key, split in assignment.items():
        u = units[key]
        image_counts[split] += len(u["images"])
        inst_counts[split].update(u["instances"])
        source_sets[split].add(u["source"])
        hash_sets[split].add(u["hash"])

    score = 0.0
    for split in SPLITS:
        score += 10.0 * ((image_counts[split] / total_images) - TARGET[split]) ** 2
        for cls in range(4):
            total_cls = total_instances[cls]
            if total_cls:
                observed = inst_counts[split][cls] / total_cls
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

    # Defensive penalties: these should always be zero because of construction.
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1 :]:
            if source_sets[left] & source_sets[right]:
                score += 10000.0
            if hash_sets[left] & hash_sets[right]:
                score += 10000.0

    return score, image_counts, inst_counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--trials", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    units, records = collect_units(root)
    total_images = len(records)
    total_instances = Counter()
    for u in units.values():
        # Exact duplicates with different annotations are intentionally retained
        # as an annotation conflict; counts are aggregated for planning and are
        # reported so they can be manually resolved before final build.
        total_instances.update(u["instances"])

    source_to_keys = defaultdict(list)
    for key, u in units.items():
        source_to_keys[u["source"]].append(key)

    rare_keys = [key for key, u in units.items() if u["instances"][0] > 0]
    rare_sources = sorted({units[k]["source"] for k in rare_keys})

    exact_hash_to_records = defaultdict(list)
    for r in records:
        exact_hash_to_records[r["hash"]].append(r)
    duplicate_hashes = {
        h: rs for h, rs in exact_hash_to_records.items() if len(rs) > 1
    }
    cross_split_duplicate_hashes = {
        h: rs for h, rs in duplicate_hashes.items() if len({r["split"] for r in rs}) > 1
    }

    print(f"Images: {total_images}")
    print(f"Joint units (source + exact hash): {len(units)}")
    print(f"Unique source groups: {len(source_to_keys)}")
    print(f"Exact duplicate groups: {len(duplicate_hashes)}")
    print(f"Cross-split exact duplicate groups: {len(cross_split_duplicate_hashes)}")
    print("Total instances:", ", ".join(f"{i}={total_instances[i]}" for i in range(4)))
    print(f"Bird-drop source groups: {len(rare_sources)}")
    print()

    rng = random.Random(args.seed)
    keys = list(units)
    best = None

    for _ in range(args.trials):
        rng.shuffle(keys)
        assignment = {}

        # First place bird-drop units. Source groups are indivisible, so spread
        # distinct bird-drop source groups across splits whenever possible.
        for i, sid in enumerate(rare_sources):
            sid_keys = source_to_keys[sid]
            target_split = SPLITS[i % 3]
            for key in sid_keys:
                assignment[key] = target_split

        remaining_sources = [sid for sid in source_to_keys if sid not in rare_sources]
        rng.shuffle(remaining_sources)

        image_counts = Counter()
        inst_counts = {s: Counter() for s in SPLITS}
        for key, split in assignment.items():
            u = units[key]
            image_counts[split] += len(u["images"])
            inst_counts[split].update(u["instances"])

        # Assign whole source groups at a time; this guarantees source-group
        # disjointness. Exact duplicates are automatically kept together too.
        for sid in remaining_sources:
            sid_keys = source_to_keys[sid]
            group_images = sum(len(units[k]["images"]) for k in sid_keys)
            group_instances = Counter()
            for k in sid_keys:
                group_instances.update(units[k]["instances"])

            candidates = list(SPLITS)
            rng.shuffle(candidates)
            best_split = max(
                candidates,
                key=lambda sp: (
                    TARGET[sp] * total_images - image_counts[sp]
                    + 2.0
                    * sum(
                        TARGET[sp] * total_instances[c]\] 
                        - inst_counts[sp][c]
                        for c in range(4)
                    )
                ),
            )
            for key in sid_keys:
                assignment[key] = best_split
            image_counts[best_split] += group_images
            inst_counts[best_split].update(group_instances)

        result = evaluate(assignment, units, total_images, total_instances)
        if best is None or result[0] < best[0]:
            best = (result[0], assignment.copy(), result[1], result[2])

    score, assignment, image_counts, inst_counts = best
    print(f"Best score: {score:.6f}")
    print("\nSPLIT SUMMARY")
    for split in SPLITS:
        print(
            f"{split.upper():5} images={image_counts[split]:4d} "
            f"share={image_counts[split] / total_images:.1%}"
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
        assigned = sorted({assignment[k] for k in source_to_keys[sid]})
        print(f"{sid} -> {assigned[0] if len(assigned) == 1 else assigned}")

    print("\nSOURCE GROUP OVERLAP")
    sets = {
        s: {units[k]["source"] for k, sp in assignment.items() if sp == s}
        for s in SPLITS
    }
    ok_source = True
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1 :]:
            overlap = sorted(sets[left] & sets[right])
            print(f"{left} ∩ {right}: {len(overlap)}")
            ok_source &= not overlap

    print("\nEXACT HASH OVERLAP")
    hash_sets = {
        s: {units[k]["hash"] for k, sp in assignment.items() if sp == s}
        for s in SPLITS
    }
    ok_hash = True
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1 :]:
            overlap = sorted(hash_sets[left] & hash_sets[right])
            print(f"{left} ∩ {right}: {len(overlap)}")
            ok_hash &= not overlap

    conflict_hashes = []
    for h, rs in cross_split_duplicate_hashes.items():
        label_sets = []
        for r in rs:
            label_sets.append(tuple(sorted(r["instances"].items())))
        if len(set(label_sets)) > 1:
            conflict_hashes.append(h)

    print(f"\nCross-split duplicate label-conflict groups: {len(conflict_hashes)}")
    if conflict_hashes:
        print("WARNING: these groups need manual annotation review before final build.")

    status = ok_source and ok_hash and not conflict_hashes
    print("STATUS:", "VALID — joint split candidate." if status else "REVIEW REQUIRED — resolve annotation conflicts before final build.")


if __name__ == "__main__":
    main()
