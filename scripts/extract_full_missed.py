from pathlib import Path
import shutil

ROOT = Path(r"D:\Other\pv-defect-inspection-yolov8")

GT_DIR = ROOT / "dataset" / "processed" / "v1_clean" / "test" / "labels"
IMG_DIR = ROOT / "dataset" / "processed" / "v1_clean" / "test" / "images"
PRED_DIR = ROOT / "runs" / "detect" / "runs" / "exp5_error_analysis" / "labels"

OUT_DIR = ROOT / "runs" / "detect" / "exp5_full_missed_samples"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CLASSES = {"1", "2"}

# 已经有预测结果的图片
predicted_stems = {
    p.stem for p in PRED_DIR.glob("*.txt")
}

count = 0
cracked_images = 0
dusty_images = 0

for gt_file in sorted(GT_DIR.glob("*.txt")):

    lines = [
        x.strip()
        for x in gt_file.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]

    target_classes = {
        x.split()[0]
        for x in lines
        if x.split()[0] in TARGET_CLASSES
    }

    # GT 中没有 cracked/dusty，跳过
    if not target_classes:
        continue

    # 有预测文件，说明不是“完全无预测”
    if gt_file.stem in predicted_stems:
        continue

    # 找对应图片
    img_file = None

    for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
        candidate = IMG_DIR / (gt_file.stem + ext)
        if candidate.exists():
            img_file = candidate
            break

    if img_file is None:
        print("找不到图片:", gt_file.stem)
        continue

    shutil.copy2(img_file, OUT_DIR / img_file.name)

    count += 1

    if "1" in target_classes:
        cracked_images += 1

    if "2" in target_classes:
        dusty_images += 1

print("=" * 70)
print("完全漏检样本提取完成")
print("=" * 70)
print("预测目录中的 txt 数量:", len(predicted_stems))
print("完全漏检图片数:", count)
print("其中含 cracked:", cracked_images)
print("其中含 dusty:", dusty_images)
print("输出目录:", OUT_DIR)