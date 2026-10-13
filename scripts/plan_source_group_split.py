from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[1] / "dataset" / "raw" / "v3"
SPLITS = ["train", "valid", "test"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Target proportions at the SOURCE-GROUP level.
TARGET = {
    "train": 0.70,
    "valid": 0.15,
    "test": 0.15,
}

CLASS_NAMES = {
    0: "bird_drop",
    1: "cracked",
    2: "dusty",
    3: "panel",
}


def source_id(filename: str) -> str:
    if ".rf." in filename:
        return filename.split(".rf.")[0]
    return Path(filename).stem


def collect_groups():
    groups = defaultdict(lambda: {
        "splits": Counter(),
        "images": 0,
        "instances": Counter(),
    })

    for split in SPLITS:
        image_dir = ROOT / split / "images"
        label_dir = ROOT / split / "labels"

        for image_path in image_dir.iterdir():
            if not image_path.is_file():
                continue
            if image_path.suffix.lower() not in IMAGE_EXTS:
                continue

            sid = source_id(image_path.name)
            g = groups[sid]

            g["splits"][split] += 1
            g["images"] += 1

            label_path = label_dir / f"{image_path.stem}.txt"
            if label_path.exists():
                for line in label_path.read_text(
                    encoding="utf-8"
                ).splitlines():
                    parts = line.split()
                    if parts:
                        cls = int(parts[0])
                        g["instances"][cls] += 1

    return groups


def totals(group_ids, groups):
    images = 0
    instances = Counter()

    for sid in group_ids:
        images += groups[sid]["images"]
        instances.update(groups[sid]["instances"])

    return images, instances


def main():
    groups = collect_groups()

    total_images = sum(g["images"] for g in groups.values())

    print(f"Unique source groups: {len(groups)}")
    print(f"Exported images:      {total_images}")
    print()

    # Sort large groups first so large augmentation families are assigned first.
    ordered = sorted(
        groups,
        key=lambda sid: (
            -groups[sid]["images"],
            -sum(groups[sid]["instances"].values()),
            sid,
        ),
    )

    assigned = {
        "train": set(),
        "valid": set(),
        "test": set(),
    }

    current_images = Counter()
    current_instances = {
        split: Counter()
        for split in SPLITS
    }

    target_images = {
        split: total_images * TARGET[split]
        for split in SPLITS
    }

    # Greedy balancing:
    # choose the split whose current image count is furthest below target,
    # while also mildly rewarding class balancing.
    for sid in ordered:
        g = groups[sid]

        best_split = None
        best_score = None

        for split in SPLITS:
            image_gap = target_images[split] - current_images[split]

            # Main objective = image balance.
            score = image_gap

            # Secondary objective = class balance.
            for cls in range(4):
                score += 0.0001 * (
                    target_images[split] / 4
                    - current_instances[split][cls]
                )

            if best_score is None or score > best_score:
                best_score = score
                best_split = split

        assigned[best_split].add(sid)
        current_images[best_split] += g["images"]
        current_instances[best_split].update(g["instances"])

    print("GREEDY CANDIDATE")
    print("================")

    for split in SPLITS:
        images, instances = totals(assigned[split], groups)

        print(
            f"\n{split.upper()}: "
            f"{len(assigned[split])} source groups, "
            f"{images} images"
        )

        print(
            "Class instances:",
            " | ".join(
                f"{cls}={instances[cls]}"
                for cls in range(4)
            ),
        )

    print("\nCLASS COVERAGE")

    for split in SPLITS:
        _, instances = totals(assigned[split], groups)
        covered = [
            CLASS_NAMES[cls]
            for cls in range(4)
            if instances[cls] > 0
        ]
        print(f"{split}: {', '.join(covered)}")

    print("\nSOURCE GROUP OVERLAP")

    ok = True

    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            overlap = assigned[left] & assigned[right]

            print(
                f"{left} ∩ {right}: {len(overlap)}"
            )

            if overlap:
                ok = False
                print("  ", sorted(overlap)[:20])

    print()

    if ok:
        print("STATUS: VALID — no source-group overlap.")
    else:
        print("STATUS: INVALID — source-group overlap detected.")


if __name__ == "__main__":
    main()