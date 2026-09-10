from pathlib import Path
import math

ROOT = Path(r"D:\Other\pv-defect-inspection-yolov8") / "dataset" / "processed" / "v2_local_crop_aug"

BAD = []
COUNTS = {
    "train": {0: 0, 1: 0, 2: 0, 3: 0},
    "valid": {0: 0, 1: 0, 2: 0, 3: 0},
    "test": {0: 0, 1: 0, 2: 0, 3: 0},
}

for split in ["train", "valid", "test"]:
    label_dir = ROOT / split / "labels"

    for label_file in sorted(label_dir.glob("*.txt")):
        lines = label_file.read_text(encoding="utf-8").splitlines()

        for line_no, line in enumerate(lines, start=1):
            parts = line.split()

            if len(parts) != 5:
                BAD.append((split, label_file.name, line_no, line, "format"))
                continue

            try:
                cls = float(parts[0])
                xc = float(parts[1])
                yc = float(parts[2])
                bw = float(parts[3])
                bh = float(parts[4])
            except ValueError:
                BAD.append((split, label_file.name, line_no, line, "non_numeric"))
                continue

            values = [cls, xc, yc, bw, bh]

            if not all(math.isfinite(x) for x in values):
                BAD.append((split, label_file.name, line_no, line, "nan_or_inf"))
                continue

            if cls != int(cls) or not 0 <= int(cls) <= 3:
                BAD.append((split, label_file.name, line_no, line, "class"))
                continue

            if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                BAD.append((split, label_file.name, line_no, line, "value_range"))
                continue

            x1 = xc - bw / 2
            y1 = yc - bh / 2
            x2 = xc + bw / 2
            y2 = yc + bh / 2
            eps = 1e-8

            if x1 < -eps or y1 < -eps or x2 > 1 + eps or y2 > 1 + eps:
                BAD.append((split, label_file.name, line_no, line, "box_out_of_bounds"))
                continue

            COUNTS[split][int(cls)] += 1

print("=" * 70)
print("v2_local_crop_aug strict audit")
print("=" * 70)

for split in ["train", "valid", "test"]:
    print(f"\n[{split}]")
    total = sum(COUNTS[split].values())
    print("instances:", total)
    print("class counts:", COUNTS[split])

print("\n" + "=" * 70)
print("INVALID ANNOTATIONS")
print("=" * 70)
print("total:", len(BAD))

for item in BAD[:30]:
    print(item)

print("\n" + "=" * 70)
print("RESULT")
print("=" * 70)
print("STATUS:", "INVALID" if BAD else "VALID")
