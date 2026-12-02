from __future__ import annotations

"""Build the final YOLO detection dataset from the converted dataset.

Rules:
- exact duplicate images are represented once;
- source groups are kept as indivisible units for split assignment;
- exact duplicates and source groups are joined into connected components;
- the deterministic 70/15/15 class-aware component split is reused;
- the 13 manually reviewed conflict groups use explicit winning copies;
- all annotations are standard 5-column YOLO detection rows.

The input dataset is never modified. Existing output is replaced only after the
plan is built successfully.
"""

import argparse
import csv
import hashlib
import random
import shutil
from collections import Counter, defaultdict, deque
from pathlib import Path

SPLITS = ("train", "valid", "test")
CLASS_NAMES = {0: "bird_drop", 1: "cracked", 2: "dusty", 3: "panel"}
TARGET = {"train": 0.70, "valid": 0.15, "test": 0.15}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Conflicts were reviewed visually by the user. For each exact-hash conflict,
# choose the source/copy whose annotation is considered correct. "first" and
# "second" refer to the stable record order produced from sorted split/path.
# Two groups were judged effectively consistent, so the first copy is used.
KEEP_RULES = {
    "2e16f1d022e4bfd2aa283e199b3047a534bf777eef61d2118ffe4b6df838964e": "first",
    "35b55b799e5f7a6f3ca778078ed4aa9a7569e5fcbd09f222204e461be54aa476": "first",
    "48d8a1505f50241bb22ac16332af49adc004fa3b7462a78cb26a7d5e418e65ec": "first",
    "5fca60555c1dc460e440b3dd653d484a4e62ab8a53a45c5175bff6b52539b152": "first",
    "846e2a91974fa2b70a60bbb982341e4bfdb0869381e4d08f2c3f88b30bf3435b": "first",
    "8aefb78fd2ea1f8ef48e1a755b41c5c6e7cfd7a2bea817d82b29a1a0f1601348": "second",
    "8f6083f6b0ae669f68ec4c0fe12b3e40062af8f69719d555f477e53ced9e55f7": "first",
    "aa34c203bd866f6e0335e96ef4ae1f07f3409c6d560cf77735898181d7f373e1": "first",
    "b2e6d942b9d0b70df42f16a90f64d49f7608a2381276600b11f6e2000c2b8f9c": "first",
    "d05b65ccfc43d707f162eb386713308d758b2c9f4276a76c8632a67b089946d5": "first",
    "d559301265a30ab63e1f0a326ca433212a5d3fa824b618cc0e4d8c7f7467332a": "first",
    "d902b9e1b25fe3558d74a2b8013a2c35662559f15a65f55768c5782ebac29852": "second",
    "ef2cb2220f0cfe26f110fb5fc509e914bcc9634f0f5da6548855b8335edec850": "first",
}


DEFAULT_SOURCE_SEPARATOR = ".rf."


def source_id(filename: str, separator: str = DEFAULT_SOURCE_SEPARATOR) -> str:
    """Source group of a Roboflow-style filename.

    ``separator`` is configurable so a dataset that does not use the Roboflow
    ``.rf.`` suffix can still group images by source. With the default value
    the behaviour is exactly the same as before.
    """
    return filename.split(separator, 1)[0] if separator in filename else Path(filename).stem


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rows(path: Path):
    rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Non-5-column annotation in converted dataset: {path}: {line}")
        rows.append(line)
    return rows


def collect(root: Path, separator: str = DEFAULT_SOURCE_SEPARATOR):
    records = []
    for split in SPLITS:
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        if not image_dir.exists() or not label_dir.exists():
            raise FileNotFoundError(f"Missing split directories under {root}: {split}")
        for image in sorted(image_dir.iterdir()):
            if not image.is_file() or image.suffix.lower() not in IMAGE_EXTS:
                continue
            label = label_dir / f"{image.stem}.txt"
            if not label.exists():
                raise FileNotFoundError(f"Missing label: {label}")
            records.append({
                "split": split,
                "image": image,
                "label": label,
                "source": source_id(image.name, separator),
                "hash": sha256(image),
                "rows": read_rows(label),
            })
    return records


def make_components(records):
    # Connected components over source IDs and exact image hashes.
    n = len(records)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_source = defaultdict(list)
    by_hash = defaultdict(list)
    for i, r in enumerate(records):
        by_source[r["source"]].append(i)
        by_hash[r["hash"]].append(i)

    for members in by_source.values():
        for i in members[1:]:
            union(members[0], i)
    for members in by_hash.values():
        for i in members[1:]:
            union(members[0], i)

    comps = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)
    return list(comps.values()), by_source, by_hash


def plan_components(records, components, by_source, seed=42, trials=5000):
    # Reproduce the class-aware component planner deterministically.
    units = {i: components[i] for i in range(len(components))}
    total_images = len(records)
    total_instances = Counter()
    comp_sources = {}
    comp_stats = {}
    source_components = defaultdict(list)
    for ci, members in units.items():
        inst = Counter()
        sources = set()
        for idx in members:
            rows = records[idx]["rows"]
            for row in rows:
                inst[int(row.split()[0])] += 1
            sources.add(records[idx]["source"])
        total_instances.update(inst)
        comp_sources[ci] = sources
        comp_stats[ci] = (len(members), inst)
        for s in sources:
            source_components[s].append(ci)

    rare_sources = sorted({records[i]["source"] for i in range(len(records)) if 0 in {int(x.split()[0]) for x in records[i]["rows"]}})

    # Bird-drop source groups need spreading; their connected components follow them.
    rare_components = []
    for s in rare_sources:
        rare_components.extend(source_components[s])
    rare_components = sorted(set(rare_components))

    rng = random.Random(seed)
    comp_ids = list(units)
    best = None

    for _ in range(trials):
        rng.shuffle(comp_ids)
        assignment = {}
        # Put bird components across splits first, avoiding duplicate assignment.
        for i, ci in enumerate(rare_components):
            if ci not in assignment:
                assignment[ci] = SPLITS[i % 3]
        remaining = [ci for ci in comp_ids if ci not in assignment]
        rng.shuffle(remaining)

        image_counts = Counter()
        inst_counts = {s: Counter() for s in SPLITS}
        for ci, split in assignment.items():
            nimg, inst = comp_stats[ci]
            image_counts[split] += nimg
            inst_counts[split].update(inst)

        for ci in remaining:
            nimg, inst = comp_stats[ci]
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
            assignment[ci] = best_split
            image_counts[best_split] += nimg
            inst_counts[best_split].update(inst)

        score = 0.0
        for sp in SPLITS:
            score += 10 * ((image_counts[sp] / total_images) - TARGET[sp]) ** 2
            for c in range(4):
                if total_instances[c]:
                    score += 30 * ((inst_counts[sp][c] / total_instances[c]) - TARGET[sp]) ** 2
                if inst_counts[sp][c] == 0:
                    score += 1000
        bird_min = max(10, round(total_instances[0] * 0.10))
        if inst_counts["valid"][0] < bird_min:
            score += 150
        if inst_counts["test"][0] < bird_min:
            score += 150
        if best is None or score < best[0]:
            best = (score, assignment.copy(), image_counts.copy(), {s: c.copy() for s, c in inst_counts.items()})

    return best, total_instances


def load_keep_manifest(path: Path) -> dict:
    """Read ``sha256,chosen`` rows from a previous cleanup_manifest.csv."""
    decisions = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            h = (row.get("sha256") or "").strip()
            chosen = (row.get("chosen") or "").strip()
            if h and chosen:
                decisions[h] = chosen
    return decisions


def choose_representatives(records, by_hash, keep_manifest=None):
    """Pick one copy per exact hash.

    Without ``keep_manifest`` the historical ``KEEP_RULES`` (first/second by
    sorted position) apply unchanged. With a manifest, decisions are keyed by
    the chosen filename instead, so the outcome does not depend on sort order.
    """
    selected = []
    decisions = []
    for h, members in sorted(by_hash.items()):
        members = sorted(members, key=lambda i: (records[i]["split"], records[i]["source"], records[i]["image"].name))
        choice = 0
        if keep_manifest is not None:
            if h in keep_manifest:
                wanted = keep_manifest[h]
                matches = [i for i, m in enumerate(members) if records[m]["image"].name == wanted]
                if not matches:
                    raise ValueError(
                        f"Manifest wants '{wanted}' for hash {h}, but that copy is not present"
                    )
                choice = matches[0]
        elif h in KEEP_RULES:
            choice = 0 if KEEP_RULES[h] == "first" else 1
            if choice >= len(members):
                raise ValueError(f"KEEP_RULES requests second copy but hash has {len(members)} copies: {h}")
        chosen = members[choice]
        selected.append(chosen)
        decisions.append((h, [records[i]["image"].name for i in members], records[chosen]["image"].name))
    return selected, decisions


def prepare_output(out: Path, root: Path, force: bool) -> None:
    """Validate the output location, then delete an existing directory safely.

    The original script called ``shutil.rmtree(out)`` unconditionally before any
    validation, so a mistyped ``--output`` (the source dataset, a parent folder,
    or a drive root) would be destroyed with no recovery.
    """
    # Path-relationship checks run whether or not the directory already exists,
    # because writing into the input tree is unsafe even on a first build.
    if out == root:
        raise SystemExit(f"Refusing to use the input dataset as output: {out}")
    if out in root.parents:
        raise SystemExit(f"Refusing to delete a parent of the input dataset: {out}")
    if root in out.parents:
        raise SystemExit(
            f"Refusing to write inside the input dataset: {out}\n"
            "Choose an output directory outside --root."
        )
    if len(out.parts) <= 2:
        raise SystemExit(f"Refusing to use a drive or top-level directory: {out}")
    home = Path.home().resolve()
    if out == home or out.parent == home:
        raise SystemExit(f"Refusing to use a home or desktop-level directory: {out}")

    if not out.exists():
        return
    if not out.is_dir():
        raise SystemExit(f"Output exists and is not a directory: {out}")
    looks_built = any((out / split).is_dir() for split in SPLITS)
    if not looks_built and not force:
        raise SystemExit(
            f"Output directory exists but does not look like a built dataset: {out}\n"
            "Re-run with --force only if you are certain its contents can be deleted."
        )
    shutil.rmtree(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Converted 5-column dataset root")
    ap.add_argument("--output", required=True, help="Final clean dataset output")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trials", type=int, default=5000)
    ap.add_argument("--source-separator", default=DEFAULT_SOURCE_SEPARATOR,
                    help=f"Filename separator that marks the Roboflow suffix (default: '{DEFAULT_SOURCE_SEPARATOR}')")
    ap.add_argument("--keep-manifest", type=Path,
                    help="CSV with sha256,chosen columns; overrides positional KEEP_RULES")
    ap.add_argument("--force", action="store_true",
                    help="Allow replacing an existing output directory that is not a built dataset")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Input dataset root does not exist: {root}")
    prepare_output(out, root, args.force)

    records = collect(root, args.source_separator)
    components, by_source, by_hash = make_components(records)
    best, total_instances = plan_components(records, components, by_source, seed=args.seed, trials=args.trials)
    score, assignment, image_counts, inst_counts = best

    # Select exactly one file per exact hash, then route it by its connected component.
    keep_manifest = load_keep_manifest(args.keep_manifest) if args.keep_manifest else None
    selected, decisions = choose_representatives(records, by_hash, keep_manifest)
    record_to_component = {}
    for ci, members in enumerate(components):
        for idx in members:
            record_to_component[idx] = ci

    counts = Counter()
    output_rows = []
    for idx in selected:
        sp = assignment[record_to_component[idx]]
        output_rows.append((sp, records[idx]))
        counts[sp] += 1

    # inst_counts from the planner counts every source record, including exact
    # duplicates that are dropped below. Report instance counts from the files
    # actually written, so image counts and class counts describe the same set.
    final_inst_counts = {sp: Counter() for sp in SPLITS}
    for sp, r in output_rows:
        for row in r["rows"]:
            final_inst_counts[sp][int(row.split()[0])] += 1

    for sp, r in output_rows:
        img_out = out / sp / "images" / r["image"].name
        lab_out = out / sp / "labels" / r["label"].name
        img_out.parent.mkdir(parents=True, exist_ok=True)
        lab_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r["image"], img_out)
        shutil.copy2(r["label"], lab_out)

    (out / "data.yaml").write_text(
        # No ``path:`` line on purpose: Ultralytics then resolves the dataset
        # root from the yaml file's own directory. A relative ``path: .`` is
        # resolved against the CWD (or DATASETS_DIR), which breaks as soon as
        # the command is run from anywhere else.
        "train: train/images\nval: valid/images\ntest: test/images\n\nnc: 4\nnames: ['bird_drop', 'cracked', 'dusty', 'panel']\n",
        encoding="utf-8",
    )

    manifest = out / "cleanup_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        # csv.writer instead of manual quoting: a filename containing a comma or a
        # double quote would otherwise produce a malformed row.
        writer = csv.writer(f)
        writer.writerow(["sha256", "copies", "chosen"])
        for h, copies, chosen in decisions:
            writer.writerow([h, "|".join(copies), chosen])

    print(f"Output: {out}")
    print(f"Input images: {len(records)}")
    print(f"Exact hashes: {len(by_hash)}")
    print(f"Connected components: {len(components)}")
    print(f"Planner score: {score:.6f}")
    print("FINAL IMAGE COUNTS (after deduplication)")
    for sp in SPLITS:
        print(f"{sp}: {counts[sp]}")
        print("  " + " | ".join(
            f"{c} {CLASS_NAMES[c]}={final_inst_counts[sp][c]}" for c in range(4)
        ))
    print("Selected one representative per exact hash.")
    print("STATUS: FINAL CLEAN DATASET BUILT")


if __name__ == "__main__":
    main()
