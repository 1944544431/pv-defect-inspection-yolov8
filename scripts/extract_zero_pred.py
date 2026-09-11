# extract_zero_pred.py
from pathlib import Path
import shutil
import csv

ROOT = Path(r"D:\Other\pv-defect-inspection-yolov8")

GT_DIR = ROOT / "dataset/processed/v1_clean/test/labels"
IMG_DIR = ROOT / "dataset/processed/v1_clean/test/images"
PRED_DIR = ROOT / "runs/detect/runs/exp5_error_analysis/labels"

OUT_DIR = ROOT / "runs/detect/zero_pred_samples"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 找出零预测的 GT 文件（含裂纹/灰尘且预测文件不存在）
missed_files = []
for gt_file in GT_DIR.glob("*.txt"):
    lines = [x.strip() for x in gt_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not lines:
        continue
    classes = {x.split()[0] for x in lines if x.split()[0] in {"1", "2"}}
    if not classes:
        continue
    if gt_file.stem in {p.stem for p in PRED_DIR.glob("*.txt")}:
        continue
    missed_files.append(gt_file)

report = []

for gt_file in missed_files:
    lines = [x.strip() for x in gt_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    target_lines = [x for x in lines if x.split()[0] in {"1", "2"}]
    if not target_lines:
        continue
    
    img_file = None
    for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
        candidate = IMG_DIR / (gt_file.stem + ext)
        if candidate.exists():
            img_file = candidate
            break
    if img_file is None:
        print(f"图片不存在: {gt_file.stem}")
        continue
    
    shutil.copy2(img_file, OUT_DIR / img_file.name)
    
    areas = []
    class_counts = {"1": 0, "2": 0}
    for line in target_lines:
        parts = line.split()
        cls = parts[0]
        class_counts[cls] += 1
        w, h = float(parts[3]), float(parts[4])
        areas.append(w * h)
    
    report.append({
        "filename": gt_file.stem,
        "cracked_count": class_counts["1"],
        "dusty_count": class_counts["2"],
        "min_area": min(areas) if areas else 0,
        "median_area": sorted(areas)[len(areas)//2] if areas else 0,
        "max_area": max(areas) if areas else 0,
        "total_instances": len(target_lines)
    })

with open(OUT_DIR / "report.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["filename", "cracked_count", "dusty_count", "min_area", "median_area", "max_area", "total_instances"])
    writer.writeheader()
    writer.writerows(report)

print(f"提取完成！共 {len(report)} 张图片")
print(f"输出目录: {OUT_DIR}")
print(f"报告: {OUT_DIR / 'report.csv'}")