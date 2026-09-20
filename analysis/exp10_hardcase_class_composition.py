# -*- coding: utf-8 -*-
"""
Exp10 Hard-case 构成分析

目的：
检查 109 张 Hard-miss 图片本身的类别组成，回答：
1. Hard-case 中 dusty 是否明显过多？
2. Hard-case 中 panel / bird_drop / cracked 的比例如何？
3. Exp10 的 5% 整图过采样是否同时把 dusty 等类别过采样？
4. 下一轮是否应该改成“cracked-focused hard-case”而不是继续简单扩大 10%。

不修改任何数据。
"""

from pathlib import Path
from collections import Counter

import csv
import pandas as pd


ROOT = Path(r"D:\Other\pv-defect-inspection-yolov8")

SRC_ROOT = ROOT / r"dataset\processed\v1_clean"
TRAIN_LABELS = SRC_ROOT / "train" / "labels"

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

CLASS_NAMES = {
    0: "bird_drop",
    1: "cracked",
    2: "dusty",
    3: "panel",
}


def main():

    print("=" * 80)
    print("Exp10 Hard-case 类别构成分析")
    print("=" * 80)

    # --------------------------------------------------------
    # 读取 hard-case 图片
    # --------------------------------------------------------

    hardcase_rows = []

    with HARDCASE_CSV.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            if row["status"] == "hard_miss":
                hardcase_rows.append(row)

    hardcase_images = [
        row["image"]
        for row in hardcase_rows
    ]

    print(
        f"Hard-case 图片数："
        f"{len(hardcase_images)}"
    )

    # --------------------------------------------------------
    # 统计 Hard-case 内全部 GT
    # --------------------------------------------------------

    hard_gt_counter = Counter()

    hard_image_presence = Counter()

    detail_rows = []

    for image_name in hardcase_images:

        label_path = (
            TRAIN_LABELS
            / f"{Path(image_name).stem}.txt"
        )

        if not label_path.exists():
            continue

        image_counter = Counter()

        with label_path.open(
            "r",
            encoding="utf-8"
        ) as f:

            for line in f:

                p = line.strip().split()

                if len(p) < 5:
                    continue

                cls = int(
                    float(p[0])
                )

                if cls not in CLASS_NAMES:
                    continue

                hard_gt_counter[cls] += 1
                image_counter[cls] += 1

        for cls in CLASS_NAMES:

            if image_counter[cls] > 0:
                hard_image_presence[cls] += 1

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

    # --------------------------------------------------------
    # 全训练集 GT 数量
    # --------------------------------------------------------

    train_gt_counter = Counter()

    train_image_presence = Counter()

    label_files = sorted(
        TRAIN_LABELS.glob("*.txt")
    )

    for label_path in label_files:

        image_counter = Counter()

        with label_path.open(
            "r",
            encoding="utf-8"
        ) as f:

            for line in f:

                p = line.strip().split()

                if len(p) < 5:
                    continue

                cls = int(
                    float(p[0])
                )

                if cls not in CLASS_NAMES:
                    continue

                train_gt_counter[cls] += 1
                image_counter[cls] += 1

        for cls in CLASS_NAMES:

            if image_counter[cls] > 0:
                train_image_presence[cls] += 1

    # --------------------------------------------------------
    # 输出 GT 统计
    # --------------------------------------------------------

    rows = []

    total_hard_gt = sum(
        hard_gt_counter.values()
    )

    total_train_gt = sum(
        train_gt_counter.values()
    )

    for cls_id, cls_name in CLASS_NAMES.items():

        hard_gt = hard_gt_counter[cls_id]
        train_gt = train_gt_counter[cls_id]

        hard_gt_pct = (
            hard_gt / total_hard_gt
            if total_hard_gt
            else 0.0
        )

        train_gt_pct = (
            train_gt / total_train_gt
            if total_train_gt
            else 0.0
        )

        oversampling_factor = (
            hard_gt_pct / train_gt_pct
            if train_gt_pct > 0
            else 0.0
        )

        hard_image_pct = (
            hard_image_presence[cls_id]
            / len(hardcase_images)
            if hardcase_images
            else 0.0
        )

        train_image_pct = (
            train_image_presence[cls_id]
            / len(label_files)
            if label_files
            else 0.0
        )

        rows.append(
            {
                "class": cls_name,
                "hardcase_gt": hard_gt,
                "hardcase_gt_percent":
                    hard_gt_pct,
                "train_gt": train_gt,
                "train_gt_percent":
                    train_gt_pct,
                "gt_relative_factor":
                    oversampling_factor,
                "hardcase_image_count":
                    hard_image_presence[cls_id],
                "hardcase_image_percent":
                    hard_image_pct,
                "train_image_count":
                    train_image_presence[cls_id],
                "train_image_percent":
                    train_image_pct,
            }
        )

    df = pd.DataFrame(rows)

    # --------------------------------------------------------
    # 保存
    # --------------------------------------------------------

    summary_path = (
        OUT_DIR
        / "hardcase_class_composition.csv"
    )

    image_path = (
        OUT_DIR
        / "hardcase_image_class_counts.csv"
    )

    df.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(
        detail_rows
    ).to_csv(
        image_path,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 打印
    # --------------------------------------------------------

    print()
    print("-" * 80)
    print("GT 构成")
    print("-" * 80)

    print(
        df.to_string(
            index=False,
            formatters={
                "hardcase_gt_percent":
                    "{:.4f}".format,
                "train_gt_percent":
                    "{:.4f}".format,
                "gt_relative_factor":
                    "{:.3f}".format,
                "hardcase_image_percent":
                    "{:.4f}".format,
                "train_image_percent":
                    "{:.4f}".format,
            }
        )
    )

    print()
    print("-" * 80)
    print("Hard-case 图片中各类别出现比例")
    print("-" * 80)

    for cls_id, cls_name in CLASS_NAMES.items():

        print(
            f"{cls_name:12s}: "
            f"{hard_image_presence[cls_id]}/"
            f"{len(hardcase_images)} "
            f"("
            f"{hard_image_presence[cls_id] / len(hardcase_images) * 100:.2f}%"
            f")"
        )

    print()
    print("-" * 80)
    print("训练集各类别图片出现比例")
    print("-" * 80)

    for cls_id, cls_name in CLASS_NAMES.items():

        print(
            f"{cls_name:12s}: "
            f"{train_image_presence[cls_id]}/"
            f"{len(label_files)} "
            f"("
            f"{train_image_presence[cls_id] / len(label_files) * 100:.2f}%"
            f")"
        )

    print()
    print("=" * 80)
    print("输出文件")
    print("=" * 80)

    print(summary_path)
    print(image_path)

    print()
    print(
        "relative_factor > 1 表示该类别在 Hard-case "
        "中的占比高于整个训练集；越高说明整图过采样对该类别的额外权重越大。"
    )

    print("=" * 80)


if __name__ == "__main__":
    main()
