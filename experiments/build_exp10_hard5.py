from pathlib import Path
import csv
import shutil
import yaml
import json


# ============================================================
# Exp10：Hard-case 5% Oversampling
#
# Baseline:
#   v1_clean/train = 4500 images
#
# Hard-case:
#   来自 Exp3 在 TRAIN 上实际漏检的 cracked
#   status == hard_miss
#
# 新增样本：
#   4500 × 5% = 225 images
#
# 策略：
#   109 个 hard-miss 图片全部复制 2 次 = 218
#   再给最困难的 7 张图片各增加 1 次 = 7
#   总计新增 = 225
#
# 不使用 copy-paste
# 不修改原始 v1_clean
# valid/test 完全保持不变
# ============================================================


ROOT = Path(
    str(Path(__file__).resolve().parent.parent)
)

SRC_ROOT = ROOT / r"dataset\processed\v1_clean"

SRC_TRAIN_IMAGES = SRC_ROOT / "train" / "images"
SRC_TRAIN_LABELS = SRC_ROOT / "train" / "labels"

SRC_VALID_IMAGES = SRC_ROOT / "valid" / "images"
SRC_TEST_IMAGES = SRC_ROOT / "test" / "images"

HARDCASE_CSV = (
    ROOT
    / r"analysis_hardcase_exp10\train_hardcase_images.csv"
)

OUT_ROOT = (
    ROOT
    / r"dataset\processed\v1_exp10_hard5"
)

OUT_TRAIN_IMAGES = OUT_ROOT / "train" / "images"
OUT_TRAIN_LABELS = OUT_ROOT / "train" / "labels"

OUT_VALID_IMAGES = OUT_ROOT / "valid" / "images"
OUT_VALID_LABELS = OUT_ROOT / "valid" / "labels"

OUT_TEST_IMAGES = OUT_ROOT / "test" / "images"
OUT_TEST_LABELS = OUT_ROOT / "test" / "labels"

OUT_YAML = OUT_ROOT / "data.yaml"

MANIFEST_CSV = OUT_ROOT / "hardcase_oversampling_manifest.csv"

SUMMARY_JSON = OUT_ROOT / "summary.json"


# ------------------------------------------------------------
# 基本参数
# ------------------------------------------------------------

ORIGINAL_TRAIN_COUNT = 4500
EXTRA_RATIO = 0.05
EXPECTED_EXTRA = int(ORIGINAL_TRAIN_COUNT * EXTRA_RATIO)

# 每个 hard-case 默认复制 2 次
BASE_REPEAT = 2

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


# ============================================================
# 工具
# ============================================================

def copy_tree_files(src_dir, dst_dir):
    """
    复制目录中的所有文件。
    """
    dst_dir.mkdir(parents=True, exist_ok=True)

    count = 0

    for p in sorted(src_dir.iterdir()):
        if not p.is_file():
            continue

        shutil.copy2(p, dst_dir / p.name)
        count += 1

    return count


def find_label(label_dir, stem):
    """
    根据图片 stem 找 label。
    """
    label = label_dir / f"{stem}.txt"

    if label.exists():
        return label

    return None


# ============================================================
# 开始
# ============================================================

print("=" * 72)
print("Exp10：Hard-case 5% Oversampling 数据集构建")
print("=" * 72)

print(f"原始数据集：{SRC_ROOT}")
print(f"Hard-case CSV：{HARDCASE_CSV}")
print(f"输出数据集：{OUT_ROOT}")
print()


# ------------------------------------------------------------
# 检查
# ------------------------------------------------------------

required_paths = [
    SRC_TRAIN_IMAGES,
    SRC_TRAIN_LABELS,
    SRC_VALID_IMAGES,
    SRC_TEST_IMAGES,
    HARDCASE_CSV,
]

for p in required_paths:
    if not p.exists():
        raise FileNotFoundError(f"找不到：{p}")


# ------------------------------------------------------------
# 如果输出目录已经存在，阻止覆盖
# ------------------------------------------------------------

if OUT_ROOT.exists():
    raise RuntimeError(
        f"\n输出目录已经存在：\n{OUT_ROOT}\n\n"
        "为避免误覆盖已有实验数据，本程序不会覆盖。\n"
        "请确认后手动删除该目录，再重新运行。"
    )


OUT_TRAIN_IMAGES.mkdir(parents=True, exist_ok=True)
OUT_TRAIN_LABELS.mkdir(parents=True, exist_ok=True)


# ============================================================
# 读取 Hard-case
# ============================================================

hardcases = []

with HARDCASE_CSV.open(
    "r",
    encoding="utf-8-sig",
    newline=""
) as f:

    reader = csv.DictReader(f)

    for row in reader:
        if row["status"] != "hard_miss":
            continue

        hardcases.append(row)


print(f"Hard-case 图片数量：{len(hardcases)}")


if len(hardcases) == 0:
    raise RuntimeError(
        "没有找到 status=hard_miss 的图片。"
    )


# ============================================================
# 检查原始训练集数量
# ============================================================

train_images = [
    p
    for p in SRC_TRAIN_IMAGES.iterdir()
    if p.is_file()
    and p.suffix.lower() in VALID_EXTENSIONS
]

print(f"原始训练图片实际数量：{len(train_images)}")

if len(train_images) != ORIGINAL_TRAIN_COUNT:
    print(
        f"警告：预期 4500 张，但实际为 "
        f"{len(train_images)} 张。"
    )

    actual_train_count = len(train_images)
else:
    actual_train_count = ORIGINAL_TRAIN_COUNT


expected_extra = int(
    round(actual_train_count * EXTRA_RATIO)
)

print(f"目标新增样本数：{expected_extra}")
print()


# ============================================================
# 复制完整原始训练集
# ============================================================

print("-" * 72)
print("复制原始训练集...")
print("-" * 72)

copied_images = 0

for img_path in train_images:

    dst_img = OUT_TRAIN_IMAGES / img_path.name

    shutil.copy2(
        img_path,
        dst_img
    )

    label_src = find_label(
        SRC_TRAIN_LABELS,
        img_path.stem
    )

    if label_src is None:
        raise FileNotFoundError(
            f"图片没有对应 label：{img_path.name}"
        )

    dst_label = (
        OUT_TRAIN_LABELS
        / label_src.name
    )

    shutil.copy2(
        label_src,
        dst_label
    )

    copied_images += 1

print(f"原始训练集复制完成：{copied_images}")
print()


# ============================================================
# 为 Hard-case 排序
#
# 优先：
# 1. miss_count 高
# 2. miss_ratio 高
# 3. 漏检裂纹更小
# ============================================================

def sort_key(row):

    try:
        miss_count = int(row["miss_count"])
    except Exception:
        miss_count = 0

    try:
        miss_ratio = float(row["miss_ratio"])
    except Exception:
        miss_ratio = 0.0

    try:
        min_area = float(
            row["min_missed_area_percent"]
        )
    except Exception:
        min_area = 999999.0

    return (
        -miss_count,
        -miss_ratio,
        min_area,
        row["image"],
    )


hardcases = sorted(
    hardcases,
    key=sort_key
)


# ============================================================
# 生成 225 个新增样本
#
# 109 × 2 = 218
# 再给前 7 个最困难样本增加第 3 份
# = 225
# ============================================================

repeat_plan = []

for row in hardcases:

    for repeat_id in range(1, BASE_REPEAT + 1):

        repeat_plan.append(
            (
                row,
                repeat_id
            )
        )


remaining = expected_extra - len(repeat_plan)

if remaining < 0:

    raise RuntimeError(
        f"Hard-case × {BASE_REPEAT} 已经超过目标新增数量。"
    )


for i in range(remaining):

    row = hardcases[
        i % len(hardcases)
    ]

    repeat_plan.append(
        (
            row,
            BASE_REPEAT + 1
        )
    )


print(
    f"Hard-case 基础复制数量："
    f"{len(hardcases) * BASE_REPEAT}"
)

print(
    f"额外强化复制数量：{remaining}"
)

print(
    f"最终新增训练样本："
    f"{len(repeat_plan)}"
)


if len(repeat_plan) != expected_extra:

    raise RuntimeError(
        "新增样本数量不正确。"
    )


# ============================================================
# 实际复制 Hard-case
# ============================================================

print()
print("-" * 72)
print("复制 Hard-case...")
print("-" * 72)

manifest_rows = []


for row, repeat_id in repeat_plan:

    src_name = row["image"]

    src_img = SRC_TRAIN_IMAGES / src_name

    src_label = find_label(
        SRC_TRAIN_LABELS,
        Path(src_name).stem
    )

    if not src_img.exists():
        raise FileNotFoundError(
            f"找不到 Hard-case 图片：{src_img}"
        )

    if src_label is None:
        raise FileNotFoundError(
            f"找不到 Hard-case label：{src_name}"
        )

    stem = Path(src_name).stem
    suffix = Path(src_name).suffix

    new_stem = (
        f"{stem}__hc{repeat_id:02d}"
    )

    new_img_name = (
        f"{new_stem}{suffix}"
    )

    new_label_name = (
        f"{new_stem}.txt"
    )

    dst_img = (
        OUT_TRAIN_IMAGES
        / new_img_name
    )

    dst_label = (
        OUT_TRAIN_LABELS
        / new_label_name
    )

    shutil.copy2(
        src_img,
        dst_img
    )

    shutil.copy2(
        src_label,
        dst_label
    )

    manifest_rows.append(
        {
            "source_image": src_name,
            "new_image": new_img_name,
            "repeat_id": repeat_id,
            "miss_count": row["miss_count"],
            "miss_ratio": row["miss_ratio"],
            "min_missed_area_percent": (
                row["min_missed_area_percent"]
            ),
            "mean_missed_area_percent": (
                row["mean_missed_area_percent"]
            ),
        }
    )


print("Hard-case 复制完成。")


# ============================================================
# 构造 Valid / Test
#
# 为保证完全独立：
# 这里复制原始 valid/test。
# ============================================================

print()
print("-" * 72)
print("复制 Valid / Test...")
print("-" * 72)


# valid images
valid_img_count = copy_tree_files(
    SRC_VALID_IMAGES,
    OUT_VALID_IMAGES
)

valid_label_src = (
    SRC_ROOT
    / "valid"
    / "labels"
)

valid_label_count = copy_tree_files(
    valid_label_src,
    OUT_VALID_LABELS
)


# test images
test_img_count = copy_tree_files(
    SRC_TEST_IMAGES,
    OUT_TEST_IMAGES
)

test_label_src = (
    SRC_ROOT
    / "test"
    / "labels"
)

test_label_count = copy_tree_files(
    test_label_src,
    OUT_TEST_LABELS
)


print(
    f"Valid images：{valid_img_count}"
)

print(
    f"Valid labels：{valid_label_count}"
)

print(
    f"Test images：{test_img_count}"
)

print(
    f"Test labels：{test_label_count}"
)


# ============================================================
# data.yaml
# ============================================================

yaml_data = {
    "path": str(
        OUT_ROOT
    ).replace("\\", "/"),

    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",

    "names": [
        "bird_drop",
        "cracked",
        "dusty",
        "panel",
    ],
}


with OUT_YAML.open(
    "w",
    encoding="utf-8"
) as f:

    yaml.safe_dump(
        yaml_data,
        f,
        allow_unicode=True,
        sort_keys=False
    )


# ============================================================
# 写 manifest
# ============================================================

with MANIFEST_CSV.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    fieldnames = [
        "source_image",
        "new_image",
        "repeat_id",
        "miss_count",
        "miss_ratio",
        "min_missed_area_percent",
        "mean_missed_area_percent",
    ]

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(manifest_rows)


# ============================================================
# 最终统计
# ============================================================

final_train_images = [
    p
    for p in OUT_TRAIN_IMAGES.iterdir()
    if p.is_file()
    and p.suffix.lower()
    in VALID_EXTENSIONS
]

final_train_count = len(
    final_train_images
)

actual_extra = (
    final_train_count
    - copied_images
)

actual_ratio = (
    actual_extra / copied_images
    if copied_images > 0
    else 0
)


summary = {
    "baseline_train_images": copied_images,
    "hardcase_images": len(hardcases),
    "target_extra_images": expected_extra,
    "actual_extra_images": actual_extra,
    "final_train_images": final_train_count,
    "extra_ratio": actual_ratio,
    "oversampling_strategy": (
        "all hard-miss images x2, "
        "top hardest 7 images x3"
    ),
    "copy_paste": False,
    "original_dataset_modified": False,
    "valid_modified": False,
    "test_modified": False,
}


with SUMMARY_JSON.open(
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        ensure_ascii=False,
        indent=2
    )


# ============================================================
# 完成报告
# ============================================================

print()
print("=" * 72)
print("Exp10 Hard-case 数据集构建完成")
print("=" * 72)

print(
    f"原始训练集：       "
    f"{copied_images}"
)

print(
    f"Hard-case 图片：    "
    f"{len(hardcases)}"
)

print(
    f"新增训练样本：     "
    f"{actual_extra}"
)

print(
    f"最终训练集：       "
    f"{final_train_count}"
)

print(
    f"新增比例：         "
    f"{actual_ratio * 100:.2f}%"
)

print()
print("输出：")
print(
    f"  data.yaml:\n"
    f"  {OUT_YAML}"
)

print(
    f"\n  manifest:\n"
    f"  {MANIFEST_CSV}"
)

print(
    f"\n  summary:\n"
    f"  {SUMMARY_JSON}"
)

print()
print("原始 v1_clean 未修改。")
print("Valid / Test 保持原始内容。")
print("本步骤尚未进行模型训练。")
print("=" * 72)