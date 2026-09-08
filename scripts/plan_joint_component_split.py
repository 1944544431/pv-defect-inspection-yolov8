from __future__ import annotations

"""Plan a split using connected components of source groups and exact hashes.

This is the strict version of the joint split planner. A unit is formed by
unioning every image that shares either a source group or an exact image hash.
Therefore neither a source family nor an exact duplicate can cross train/valid/test.

Read-only: this script never modifies the dataset.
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


class DSU:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def collect_records(root: Path):
    records = []
    for split in SPLITS:
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        if not image_dir.exists() or not label_dir.exists():
            raise FileNotFoundError(f"Missing split directories under {root}: {split}")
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


def build_components(records):
    dsu = DSU(len(records))
    source_first = {}
    hash_first = {}
    for i, r in enumerate(records):
        if r["source"] in source_first:
            dsu.union(i, source_first[r["source"]])
        else:
            source_first[r["source"]] = i
        if r["hash"] in hash_first:
            dsu.union(i, hash_first[r["hash"]])
        else:
            hash_first[r["hash"]] = i

    components = defaultdict(list)
    for i, r in enumerate(records):
        components[dsu.find(i)].append(i)

    units = {}
    for uid, indices in enumerate(components.values()):
        sources = {records[i]["source"] for i in indices}
        hashes = {records[i]["hash"] for i in indices}
        instances = Counter()
        for i in indices:
            instances.update(records[i]["instances"])
        units[uid] = {
            "indices": indices,
            "images": len(indices),
            "sources": sources,
            "hashes": hashes,
            "instances": instances,
        }
    return units


def evaluate(assignment, units, total_images, total_instances):
    image_counts = Counter()
    inst_counts = {s: Counter() for s in SPLITS}
    source_sets = {s: set() for s in SPLITS}
    hash_sets = {s: set() for s in SPLITS}

    for uid, split in assignment.items():
        u = units[uid]
        image_counts[split] += u["images"]
        inst_counts[split].update(u["instances"])
        source_sets[split].update(u["sources"])
        hash_sets[split].update(u["hashes"])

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

    return score, image_counts, inst_counts, source_sets, hash_sets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--trials", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    records = collect_records(root)
    units = build_components(records)

    total_images = len(records)
    total_instances = Counter()
    for r in records:
        total_instances.update(r["instances"])

    source_to_indices = defaultdict(list)
    hash_to_indices = defaultdict(list)
    for i, r in enumerate(records):
        source_to_indices[r["source"]].append(i)
        hash_to_indices[r["hash"]].append(i)

    duplicate_hashes = {h: ids for h, ids in hash_to_indices.items() if len(ids) > 1}
    cross_split_duplicate_hashes = {
        h: ids for h, ids in duplicate_hashes.items()
        if len({records[i]["split"] for i in ids}) > 1
    }
    multi_source_duplicate_hashes = {
        h: ids for h, ids in duplicate_hashes.items()
        if len({records[i]["source"] for i in ids}) > 1
    }

    conflict_hashes = []
    for h, ids in duplicate_hashes.items():
        label_signatures = {
            tuple(sorted(records[i]["instances"].items())) for i in ids
        }
        if len(label_signatures) > 1:
            conflict_hashes.append(h)

    rare_sources = sorted({r["source"] for r in records if r["instances"][0] > 0})
    source_to_units = defaultdict(set)
    for uid, u in units.items():
        for sid in u["sources"]:
            source_to_units[sid].add(uid)

    print(f"Images: {total_images}")
    print(f"Unique source groups: {len(source_to_indices)}")
    print(f"Exact duplicate groups: {len(duplicate_hashes)}")
    print(f"Cross-split exact duplicate groups: {len(cross_split_duplicate_hashes)}")
    print(f"Cross-source exact duplicate groups: {len(multi_source_duplicate_hashes)}")
    print(f"Joint connected components: {len(units)}")
    print("Total instances:", ", ".join(f"{i}={total_instances[i]}" for i in range(4)))
    print(f"Bird-drop source groups: {len(rare_sources)}")
    print(f"Duplicate label-conflict groups: {len(conflict_hashes)}")
    print()

    rng = random.Random(args.seed)
    uids = list(units)
    best = None

    # Bird-drop source groups are kept intact. If a source is connected to another
    # source through an exact duplicate, the whole connected component follows it.
    bird_units = set()
    for sid in rare_sources:
        bird_units.update(source_to_units[sid])
    bird_units = sorted(bird_units)

    for _ in range(args.trials):
        rng.shuffle(uids)
        assignment = {}

        # Spread bird-drop components across the three splits as evenly as possible.
        for i, uid in enumerate(bird_units):
            assignment[uid] = SPLITS[i % 3]

        remaining = [uid for uid in uids if uid not in assignment]
        rng.shuffle(remaining)

        image_counts = Counter()
        inst_counts = {s: Counter() for s in SPLITS}
        for uid, split in assignment.items():
            u = units[uid]
            image_counts[split] += u["images"]
            inst_counts[split].update(u["instances"])

        for uid in remaining:
            u = units[uid]
            candidates = list(SPLITS)
            rng.shuffle(candidates)
            best_split = max(
                candidates,
                key=lambda sp: (
                    TARGET[sp] * total_images - image_counts[sp]
                    + 2.0 * sum(
                        TARGET[sp] * total_instances[c] - inst_counts[sp][c]
                        for c in range(4)
                    )
                ),
            )
            assignment[uid] = best_split
            image_counts[best_split] += u["images"]
            inst_counts[best_split].update(u["instances"])

        result = evaluate(assignment, units, total_images, total_instances)
        if best is None or result[0] < best[0]:
            best = (result[0], assignment.copy(), result[1], result[2], result[3], result[4])

    score, assignment, image_counts, inst_counts, source_sets, hash_sets = best
    print(f"Best score: {score:.6f}")
    print("\nSPLIT SUMMARY")
    for split in SPLITS:
        print(
            f"{split.upper():5} components={sum(1 for x in assignment.values() if x == split):3d} "
            f"images={image_counts[split]:4d} share={image_counts[split] / total_images:.1%}"
        )
        print("  " + " | ".join(
            f"{c} {CLASS_NAMES[c]}: {inst_counts[split][c]}" for c in range(4)
        ))

    print("\nBIRD-DROP SOURCE GROUP ASSIGNMENT")
    for sid in rare_sources:
        assigned = sorted({assignment[uid] for uid in source_to_units[sid]})
        print(f"{sid} -> {assigned[0] if len(assigned) == 1 else assigned}")

    print("\nSOURCE GROUP OVERLAP")
    ok_source = True
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            overlap = sorted(source_sets[left] & source_sets[right])
            print(f"{left} ∩ {right}: {len(overlap)}")
            ok_source &= not overlap

    print("\nEXACT HASH OVERLAP")
    ok_hash = True
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            overlap = sorted(hash_sets[left] & hash_sets[right])
            print(f"{left} ∩ {right}: {len(overlap)}")
            ok_hash &= not overlap

    print(f"\nCROSS-SOURCE EXACT DUPLICATE GROUPS: {len(multi_source_duplicate_hashes)}")
    print("These groups are intentionally merged into one connected component.")

    if conflict_hashes:
        print(f"ANNOTATION CONFLICTS: {len(conflict_hashes)}")
        print("Manual review is required before final dataset build.")

    status = ok_source and ok_hash
    if status and not conflict_hashes:
        print("STATUS: VALID — joint component split candidate.")
    else:
        print("STATUS: REVIEW REQUIRED — split itself is valid, but annotation conflicts remain.")


if __name__ == "__main__":
    main()
