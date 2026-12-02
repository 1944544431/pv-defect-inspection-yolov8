# -*- coding: utf-8 -*-
from _errors import note_swallowed

from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
import yaml
import statistics

# ============================================================
# 1. 路径
# ============================================================

PROJECT = Path(__file__).resolve().parent.parent

CSV_PATH = PROJECT / "analysis_exp3_vs_exp6" / "comparison.csv"
DATA_YAML = PROJECT / "dataset" / "processed" / "v1_clean" / "data.yaml"

OUT_DIR = PROJECT / "analysis_exp3_vs_exp6" / "size_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. 读取 data.yaml，自动寻找 cracked 的类别编号
# ============================================================

print("=" * 70)
print("读取 data.yaml")
print("=" * 70)

with open(DATA_YAML, "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

names = data.get("names")

print("类别 names =", names)

cracked_id = None

if isinstance(names, dict):
    for k, v in names.items():
        if str(v).strip().lower() == "cracked":
            cracked_id = int(k)
            break

elif isinstance(names, list):
    for i, v in enumerate(names):
        if str(v).strip().lower() == "cracked":
            cracked_id = i
            break

if cracked_id is None:
    raise RuntimeError(
        "没有在 data.yaml 中找到 cracked 类别，请检查 names 配置。"
    )

print("cracked 类别 ID =", cracked_id)

# ============================================================
# 3. 读取 comparison.csv
# ============================================================

print()
print("=" * 70)
print("读取 comparison.csv")
print("=" * 70)

df = pd.read_csv(CSV_PATH)

print("CSV 行数 =", len(df))
print()
print("四组图片数量：")
print(df["category"].value_counts())

required_columns = [
    "image",
    "category",
    "gt_cracked",
]

for col in required_columns:
    if col not in df.columns:
        raise RuntimeError(f"CSV 缺少字段：{col}")

# ============================================================
# 4. 根据图片路径自动找到对应 label
#
# D:\...\valid\images\xxx.jpg
# ->
# D:\...\valid\labels\xxx.txt
# ============================================================

def image_to_label_path(image_path):
    p = Path(str(image_path))

    s = str(p)

    if "\\images\\" in s:
        s = s.replace("\\images\\", "\\labels\\")

    elif "/images/" in s:
        s = s.replace("/images/", "/labels/")

    else:
        # 如果 images 目录没有识别到，使用同目录替换
        raise RuntimeError(
            f"无法从图片路径识别 images 目录：\n{image_path}"
        )

    p2 = Path(s)
    return p2.with_suffix(".txt")


# ============================================================
# 5. 读取 cracked GT
# ============================================================

def read_cracked_gt(label_path, img_w, img_h):

    results = []

    if not label_path.exists():
        return results

    with open(label_path, "r", encoding="utf-8") as f:

        for line_no, line in enumerate(f, 1):

            parts = line.strip().split()

            if len(parts) < 5:
                continue

            try:
                cls = int(float(parts[0]))

                cx = float(parts[1])
                cy = float(parts[2])
                w = float(parts[3])
                h = float(parts[4])

            except Exception as exc:
                note_swallowed("analyze_gt_size.bad_label_row", exc)
                continue

            if cls != cracked_id:
                continue

            # YOLO normalized -> pixel
            w_px = w * img_w
            h_px = h * img_h

            area_px = w_px * h_px

            area_frac = area_px / (img_w * img_h)

            # GT 框短边占图片尺寸比例
            short_side_frac = min(
                w_px / img_w,
                h_px / img_h
            )

            # GT 框长边占图片尺寸比例
            long_side_frac = max(
                w_px / img_w,
                h_px / img_h
            )

            # 宽高比
            aspect_ratio = max(w_px, h_px) / max(
                min(w_px, h_px),
                1e-9
            )

            results.append({

                "cx": cx,
                "cy": cy,

                "w_px": w_px,
                "h_px": h_px,

                "area_px": area_px,
                "area_frac": area_frac,

                "short_side_frac": short_side_frac,
                "long_side_frac": long_side_frac,

                "aspect_ratio": aspect_ratio,

            })

    return results


# ============================================================
# 6. 尺寸分类
#
# 按 GT 框面积 / 整张图面积
# ============================================================

def size_bin(area_frac):

    if area_frac < 0.001:
        return "<0.1%"

    elif area_frac < 0.005:
        return "0.1%-0.5%"

    elif area_frac < 0.02:
        return "0.5%-2%"

    elif area_frac < 0.05:
        return "2%-5%"

    else:
        return ">=5%"


# ============================================================
# 7. 开始逐图片分析
# ============================================================

print()
print("=" * 70)
print("开始读取 553 张 cracked 验证图片的 GT")
print("=" * 70)

rows = []

missing_images = []
missing_labels = []

for idx, row in df.iterrows():

    image_path = Path(str(row["image"]))

    if not image_path.exists():

        missing_images.append(str(image_path))
        continue

    label_path = image_to_label_path(image_path)

    if not label_path.exists():

        missing_labels.append(str(label_path))
        continue

    # 读取图像尺寸
    try:
        with Image.open(image_path) as im:
            img_w, img_h = im.size
    except Exception as e:

        print("读取图片失败：", image_path)
        print("错误：", e)
        continue

    gts = read_cracked_gt(
        label_path,
        img_w,
        img_h
    )

    # 只分析 cracked
    for gt_index, gt in enumerate(gts):

        rows.append({

            "image": str(image_path),

            "category": row["category"],

            "gt_cracked_image": int(row["gt_cracked"]),

            "gt_index": gt_index,

            "img_w": img_w,
            "img_h": img_h,

            "gt_w_px": gt["w_px"],
            "gt_h_px": gt["h_px"],

            "gt_area_px": gt["area_px"],

            "gt_area_frac": gt["area_frac"],

            "short_side_frac": gt["short_side_frac"],

            "long_side_frac": gt["long_side_frac"],

            "aspect_ratio": gt["aspect_ratio"],

            "size_bin": size_bin(
                gt["area_frac"]
            ),
        })


# ============================================================
# 8. DataFrame
# ============================================================

obj_df = pd.DataFrame(rows)

if len(obj_df) == 0:

    raise RuntimeError(
        "没有读取到任何 cracked GT。\n"
        "请检查 images / labels 路径和 data.yaml 的 cracked 类别 ID。"
    )

print()
print("=" * 70)
print("GT 读取完成")
print("=" * 70)

print("读取到的 cracked GT 数量 =", len(obj_df))

print("包含 cracked GT 的图片数量 =",
      obj_df["image"].nunique())

print("CSV 中 cracked 图片数量 =",
      len(df))

print()
print("缺失图片 =", len(missing_images))
print("缺失标签 =", len(missing_labels))


# ============================================================
# 9. 保存每一个 GT 的原始统计
# ============================================================

obj_path = OUT_DIR / "gt_size_per_object.csv"

obj_df.to_csv(
    obj_path,
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 10. 按四组比较 GT 尺寸
# ============================================================

print()
print("=" * 70)
print("四组 GT 尺寸比较")
print("=" * 70)

category_summary = (
    obj_df
    .groupby("category")
    .agg(

        GT数量=("gt_index", "count"),

        图片数量=("image", "nunique"),

        平均面积比例=(
            "gt_area_frac",
            "mean"
        ),

        中位面积比例=(
            "gt_area_frac",
            "median"
        ),

        P25面积比例=(
            "gt_area_frac",
            lambda x: x.quantile(0.25)
        ),

        P75面积比例=(
            "gt_area_frac",
            lambda x: x.quantile(0.75)
        ),

        平均宽度像素=(
            "gt_w_px",
            "mean"
        ),

        平均高度像素=(
            "gt_h_px",
            "mean"
        ),

        平均长宽比=(
            "aspect_ratio",
            "mean"
        ),

    )
    .reset_index()
)

print(
    category_summary.to_string(
        index=False
    )
)

category_summary.to_csv(
    OUT_DIR / "gt_size_by_category.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 11. 按尺寸区间统计四组
# ============================================================

print()
print("=" * 70)
print("按 GT 面积分层")
print("=" * 70)

size_summary = (
    obj_df
    .groupby(
        ["category", "size_bin"]
    )
    .agg(

        GT数量=("gt_index", "count"),

        图片数量=("image", "nunique"),

        平均面积比例=(
            "gt_area_frac",
            "mean"
        ),

        中位面积比例=(
            "gt_area_frac",
            "median"
        ),

    )
    .reset_index()
)

print(
    size_summary.to_string(
        index=False
    )
)

size_summary.to_csv(
    OUT_DIR / "gt_size_by_category_and_bin.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 12. 更关键：
#    每一个组中，小裂纹占多少
# ============================================================

print()
print("=" * 70)
print("四组的小裂纹比例")
print("=" * 70)

bins = [
    "<0.1%",
    "0.1%-0.5%",
    "0.5%-2%",
    "2%-5%",
    ">=5%",
]

cross = pd.crosstab(
    obj_df["category"],
    obj_df["size_bin"]
)

for b in bins:
    if b not in cross.columns:
        cross[b] = 0

cross = cross[bins]

cross["总GT"] = cross.sum(axis=1)

for b in bins:
    cross[b + "_比例"] = (
        cross[b] / cross["总GT"] * 100
    )

print(
    cross.to_string()
)

cross.to_csv(
    OUT_DIR / "size_distribution_by_category.csv",
    encoding="utf-8-sig"
)


# ============================================================
# 13. 分析 recovered 的 11 张
# ============================================================

print()
print("=" * 70)
print("重点分析：recovered_by_exp6")
print("=" * 70)

recovered = obj_df[
    obj_df["category"] == "recovered_by_exp6"
].copy()

print(
    "recovered 图片：",
    recovered["image"].nunique()
)

print(
    "recovered GT：",
    len(recovered)
)

print()
print(
    recovered["size_bin"]
    .value_counts()
    .sort_index()
)

print()
print(
    "recovered 平均 GT 面积比例：",
    recovered["gt_area_frac"].mean()
)

print(
    "recovered 中位 GT 面积比例：",
    recovered["gt_area_frac"].median()
)


# ============================================================
# 14. 分析 lost 的 45 张
# ============================================================

print()
print("=" * 70)
print("重点分析：lost_by_exp6")
print("=" * 70)

lost = obj_df[
    obj_df["category"] == "lost_by_exp6"
].copy()

print(
    "lost 图片：",
    lost["image"].nunique()
)

print(
    "lost GT：",
    len(lost)
)

print()
print(
    lost["size_bin"]
    .value_counts()
    .sort_index()
)

print()
print(
    "lost 平均 GT 面积比例：",
    lost["gt_area_frac"].mean()
)

print(
    "lost 中位 GT 面积比例：",
    lost["gt_area_frac"].median()
)


# ============================================================
# 15. 分析 missed
# ============================================================

print()
print("=" * 70)
print("重点分析：missed_by_both")
print("=" * 70)

missed = obj_df[
    obj_df["category"] == "missed_by_both"
].copy()

print(
    "missed 图片：",
    missed["image"].nunique()
)

print(
    "missed GT：",
    len(missed)
)

print()
print(
    missed["size_bin"]
    .value_counts()
    .sort_index()
)

print()
print(
    "missed 平均 GT 面积比例：",
    missed["gt_area_frac"].mean()
)

print(
    "missed 中位 GT 面积比例：",
    missed["gt_area_frac"].median()
)


# ============================================================
# 16. 找出最小 / 最大 cracked GT
# ============================================================

print()
print("=" * 70)
print("最小的 20 个 cracked GT")
print("=" * 70)

smallest = (
    obj_df
    .sort_values("gt_area_frac")
    .head(20)
)

print(
    smallest[
        [
            "category",
            "image",
            "gt_w_px",
            "gt_h_px",
            "gt_area_frac",
            "size_bin",
        ]
    ].to_string(index=False)
)


print()
print("=" * 70)
print("最大的 20 个 cracked GT")
print("=" * 70)

largest = (
    obj_df
    .sort_values(
        "gt_area_frac",
        ascending=False
    )
    .head(20)
)

print(
    largest[
        [
            "category",
            "image",
            "gt_w_px",
            "gt_h_px",
            "gt_area_frac",
            "size_bin",
        ]
    ].to_string(index=False)
)


# ============================================================
# 17. 最终提示
# ============================================================

print()
print("=" * 70)
print("分析完成")
print("=" * 70)

print()
print("生成的 CSV：")

print(
    OUT_DIR /
    "gt_size_per_object.csv"
)

print(
    OUT_DIR /
    "gt_size_by_category.csv"
)

print(
    OUT_DIR /
    "gt_size_by_category_and_bin.csv"
)

print(
    OUT_DIR /
    "size_distribution_by_category.csv"
)

print()
print("下一步把下面这些终端输出直接复制给我：")
print()
print("1. 四组 GT 尺寸比较")
print("2. 按 GT 面积分层")
print("3. 四组的小裂纹比例")
print("4. recovered_by_exp6")
print("5. lost_by_exp6")
print("6. missed_by_both")