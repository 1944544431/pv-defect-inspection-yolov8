# -*- coding: utf-8 -*-
"""
Exp10 Hard-case 类别构成分析

目的：
1. 分析 Exp3 真正漏检的 109 张 Hard-case 图片
2. 统计这些图片中的全部 GT 类别构成
3. 与整个训练集的类别构成进行比较
4. 判断：
   - Hard-case 是否同时富集 dusty
   - Hard-case 整图过采样是否可能导致 dusty 被过度放大
   - 下一轮是否应该继续简单增加 Hard-case，还是改成更精确的采样策略

本脚本：
- 不训练模型
- 不修改 v1_clean
- 不修改 v1_exp10_hard5
- 只读取分析数据
"""

from pathlib import Path
from collections import Counter
import csv
import pandas as pd


# ============================================================
# 路径
# ============================================================

ROOT = Path(
    str(Path(__file__).resolve().parent.parent)
)

SRC_ROOT = (
    ROOT
    / r"dataset\processed\v1_clean"
)

TRAIN_LABELS = (
    SRC_ROOT
    / "train"
    / "labels"
)

HARDCASE_CSV = (
    ROOT
    / r"analysis_hardcase_exp10\train_hardcase_images.csv"
)

OUT_DIR = (
    ROOT
    / "analysis_exp10_hardcase_composition"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 类别
# ============================================================

CLASS_NAMES = {
    0: "bird_drop",
    1: "cracked",
    2: "dusty",
    3: "panel",
}


# ============================================================
# 主程序
# ============================================================

def main():

    print("=" * 80)
    print("Exp10 Hard-case 类别构成分析")
    print("=" * 80)

    # --------------------------------------------------------
    # 检查路径
    # --------------------------------------------------------

    for p in [
        TRAIN_LABELS,
        HARDCASE_CSV,
    ]:

        if not p.exists():

            raise FileNotFoundError(
                f"找不到：{p}"
            )

    # --------------------------------------------------------
    # 读取 Hard-case 图片
    # --------------------------------------------------------

    hardcase_images = []

    with HARDCASE_CSV.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            if row["status"] == "hard_miss":

                hardcase_images.append(
                    row["image"]
                )

    # 去重
    hardcase_images = sorted(
        set(hardcase_images)
    )

    print()
    print(
        f"Hard-case 图片数量："
        f"{len(hardcase_images)}"
    )

    if len(hardcase_images) == 0:

        raise RuntimeError(
            "没有找到 Hard-case 图片。"
        )

    # --------------------------------------------------------
    # Hard-case GT 统计
    # --------------------------------------------------------

    hard_gt_counter = Counter()

    hard_image_presence = Counter()

    detail_rows = []

    # ========================================================
    # 遍历 Hard-case
    # ========================================================

    for image_name in hardcase_images:

        label_path = (
            TRAIN_LABELS
            / f"{Path(image_name).stem}.txt"
        )

        if not label_path.exists():

            print(
                f"警告：找不到标签 "
                f"{label_path}"
            )

            continue

        image_counter = Counter()

        with label_path.open(
            "r",
            encoding="utf-8"
        ) as f:

            for line in f:

                parts = (
                    line.strip().split()
                )

                if len(parts) < 5:
                    continue

                try:
                    cls = int(
                        float(parts[0])
                    )
                except ValueError:
                    continue

                if cls not in CLASS_NAMES:
                    continue

                hard_gt_counter[cls] += 1
                image_counter[cls] += 1

        # 统计该类别出现在多少张 Hard-case 图片中
        for cls_id in CLASS_NAMES:

            if image_counter[cls_id] > 0:

                hard_image_presence[
                    cls_id
                ] += 1

        detail_rows.append(
            {
                "image": image_name,
                "bird_drop":
                    image_counter[0],
                "cracked":
                    image_counter[1],
                "dusty":
                    image_counter[2],
                "panel":
                    image_counter[3],
            }
        )

    # ========================================================
    # 整个训练集 GT 统计
    # ========================================================

    train_gt_counter = Counter()

    train_image_presence = Counter()

    train_label_files = sorted(
        TRAIN_LABELS.glob("*.txt")
    )

    for label_path in train_label_files:

        image_counter = Counter()

        with label_path.open(
            "r",
            encoding="utf-8"
        ) as f:

            for line in f:

                parts = (
                    line.strip().split()
                )

                if len(parts) < 5:
                    continue

                try:
                    cls = int(
                        float(parts[0])
                    )
                except ValueError:
                    continue

                if cls not in CLASS_NAMES:
                    continue

                train_gt_counter[
                    cls
                ] += 1

                image_counter[
                    cls
                ] += 1

        for cls_id in CLASS_NAMES:

            if image_counter[cls_id] > 0:

                train_image_presence[
                    cls_id
                ] += 1

    # ========================================================
    # GT 构成计算
    # ========================================================

    total_hard_gt = sum(
        hard_gt_counter.values()
    )

    total_train_gt = sum(
        train_gt_counter.values()
    )

    rows = []

    for cls_id, cls_name in (
        CLASS_NAMES.items()
    ):

        hard_gt = (
            hard_gt_counter[cls_id]
        )

        train_gt = (
            train_gt_counter[cls_id]
        )

        # 在 Hard-case 所有 GT 中的占比
        hard_gt_percent = (
            hard_gt / total_hard_gt
            if total_hard_gt > 0
            else 0.0
        )

        # 在整个训练集所有 GT 中的占比
        train_gt_percent = (
            train_gt / total_train_gt
            if total_train_gt > 0
            else 0.0
        )

        # 相对富集倍数
        relative_factor = (
            hard_gt_percent
            /
            train_gt_percent
            if train_gt_percent > 0
            else 0.0
        )

        # Hard-case 图片中出现比例
        hard_image_percent = (
            hard_image_presence[cls_id]
            /
            len(hardcase_images)
            if hardcase_images
            else 0.0
        )

        # 整个训练集中图片出现比例
        train_image_percent = (
            train_image_presence[cls_id]
            /
            len(train_label_files)
            if train_label_files
            else 0.0
        )

        rows.append(
            {
                "class": cls_name,

                "hardcase_gt":
                    hard_gt,

                "hardcase_gt_percent":
                    hard_gt_percent,

                "train_gt":
                    train_gt,

                "train_gt_percent":
                    train_gt_percent,

                "relative_factor":
                    relative_factor,

                "hardcase_image_count":
                    hard_image_presence[
                        cls_id
                    ],

                "hardcase_image_percent":
                    hard_image_percent,

                "train_image_count":
                    train_image_presence[
                        cls_id
                    ],

                "train_image_percent":
                    train_image_percent,
            }
        )

    summary_df = pd.DataFrame(
        rows
    )

    # ========================================================
    # 每张 Hard-case 图片的类别统计
    # ========================================================

    detail_df = pd.DataFrame(
        detail_rows
    )

    # ========================================================
    # 保存
    # ========================================================

    summary_path = (
        OUT_DIR
        / "hardcase_class_composition.csv"
    )

    detail_path = (
        OUT_DIR
        / "hardcase_image_class_counts.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    detail_df.to_csv(
        detail_path,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 控制台输出
    # ========================================================

    print()
    print("=" * 80)
    print("一、GT 构成比较")
    print("=" * 80)

    print()

    print(
        summary_df.to_string(
            index=False,
            formatters={
                "hardcase_gt_percent":
                    "{:.4%}".format,

                "train_gt_percent":
                    "{:.4%}".format,

                "relative_factor":
                    "{:.3f}".format,

                "hardcase_image_percent":
                    "{:.4%}".format,

                "train_image_percent":
                    "{:.4%}".format,
            }
        )
    )

    # --------------------------------------------------------
    # Hard-case 图片出现比例
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("二、Hard-case 图片中各类别出现比例")
    print("=" * 80)

    for cls_id, cls_name in (
        CLASS_NAMES.items()
    ):

        count = (
            hard_image_presence[cls_id]
        )

        percent = (
            count
            /
            len(hardcase_images)
            *
            100
        )

        print(
            f"{cls_name:12s}: "
            f"{count:4d} / "
            f"{len(hardcase_images):4d} "
            f"({percent:6.2f}%)"
        )

    # --------------------------------------------------------
    # 整个训练集图片出现比例
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("三、整个训练集各类别图片出现比例")
    print("=" * 80)

    for cls_id, cls_name in (
        CLASS_NAMES.items()
    ):

        count = (
            train_image_presence[cls_id]
        )

        percent = (
            count
            /
            len(train_label_files)
            *
            100
        )

        print(
            f"{cls_name:12s}: "
            f"{count:4d} / "
            f"{len(train_label_files):4d} "
            f"({percent:6.2f}%)"
        )

    # --------------------------------------------------------
    # 最终重点
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("四、重点判断")
    print("=" * 80)

    for _, row in summary_df.iterrows():

        cls_name = row["class"]
        factor = row["relative_factor"]

        print(
            f"{cls_name:12s}: "
            f"Hard-case 相对富集倍数 "
            f"= {factor:.3f}"
        )

    print()
    print("=" * 80)
    print("输出文件")
    print("=" * 80)

    print(
        summary_path
    )

    print(
        detail_path
    )

    print()
    print(
        "relative_factor > 1："
        "该类别在 Hard-case 中相对训练集更集中。"
    )

    print(
        "relative_factor < 1："
        "该类别在 Hard-case 中相对训练集更少。"
    )

    print()
    print(
        "本脚本没有修改任何原始数据。"
    )

    print("=" * 80)


if __name__ == "__main__":
    main()