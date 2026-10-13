# -*- coding: utf-8 -*-

from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# 1. 路径
# ============================================================

PROJECT = Path(
    str(Path(__file__).resolve().parent.parent)
)

INPUT = (
    PROJECT
    / "analysis_exp3_vs_exp6"
    / "gt_iou_analysis"
    / "per_gt_one_to_one_exp3_exp6.csv"
)

OUT_DIR = (
    PROJECT
    / "analysis_exp3_vs_exp6"
    / "gt_iou_analysis"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. 读取
# ============================================================

print("=" * 70)
print("Exp3 vs Exp6 机制分析")
print("=" * 70)

print()
print("读取：")
print(INPUT)

if not INPUT.exists():

    raise FileNotFoundError(
        f"\n找不到文件：\n{INPUT}"
    )


df = pd.read_csv(
    INPUT
)

print()
print(
    "GT 数量：",
    len(df)
)


# ============================================================
# 3. 尺寸顺序
# ============================================================

SIZE_ORDER = [
    "<0.1%",
    "0.1%-0.5%",
    "0.5%-2%",
    "2%-5%",
    ">=5%"
]


# ============================================================
# 4. 检查字段
# ============================================================

required = [
    "image",
    "gt_index",
    "gt_w_px",
    "gt_h_px",
    "gt_area_frac",
    "size_bin",
    "exp3_best_iou",
    "exp6_best_iou",
    "exp3_best_conf",
    "exp6_best_conf",
    "exp3_candidate",
    "exp6_candidate",
    "exp3_hit",
    "exp6_hit",
    "gt_group"
]


missing = [
    x for x in required
    if x not in df.columns
]

if missing:

    raise RuntimeError(
        "CSV 缺少字段："
        + str(missing)
    )


# ============================================================
# 5. 基础统计
# ============================================================

print()
print("=" * 70)
print("一、总体机制")
print("=" * 70)


group_order = [
    "both_found",
    "recovered_by_exp6",
    "lost_by_exp6",
    "missed_by_both"
]


group = (
    df["gt_group"]
    .value_counts()
    .reindex(
        group_order,
        fill_value=0
    )
)


print()

for name in group_order:

    print(
        f"{name:22s}: "
        f"{int(group[name])}"
    )


# ============================================================
# 6. 每个尺寸的 recovered / lost / net
# ============================================================

print()
print("=" * 70)
print("二、不同尺寸的净收益")
print("=" * 70)


rows = []


for size in SIZE_ORDER:

    sub = df[
        df["size_bin"]
        == size
    ]

    total = len(sub)

    rec = (
        sub["gt_group"]
        ==
        "recovered_by_exp6"
    ).sum()

    lost = (
        sub["gt_group"]
        ==
        "lost_by_exp6"
    ).sum()

    both = (
        sub["gt_group"]
        ==
        "both_found"
    ).sum()

    missed = (
        sub["gt_group"]
        ==
        "missed_by_both"
    ).sum()

    net = rec - lost

    rows.append({

        "size_bin":
            size,

        "GT":
            total,

        "both_found":
            both,

        "recovered":
            rec,

        "lost":
            lost,

        "missed":
            missed,

        "net":
            net,

        "net_percent":
            net / total * 100

    })


size_df = pd.DataFrame(
    rows
)

print()

print(
    size_df.to_string(
        index=False
    )
)


size_df.to_csv(
    OUT_DIR
    / "mechanism_size_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 7. recovered / lost 的 IoU
# ============================================================

print()
print("=" * 70)
print("三、Recovered / Lost 的 IoU 变化")
print("=" * 70)


for name in [
    "recovered_by_exp6",
    "lost_by_exp6"
]:

    sub = df[
        df["gt_group"]
        ==
        name
    ]

    if len(sub) == 0:
        continue

    print()
    print(
        name
    )

    print(
        "GT 数量 =",
        len(sub)
    )

    print(
        "Exp3 mean IoU =",
        f"{sub['exp3_best_iou'].mean():.4f}"
    )

    print(
        "Exp6 mean IoU =",
        f"{sub['exp6_best_iou'].mean():.4f}"
    )

    print(
        "IoU 变化 =",
        f"{(sub['exp6_best_iou'] - sub['exp3_best_iou']).mean():+.4f}"
    )

    print(
        "Exp3 median IoU =",
        f"{sub['exp3_best_iou'].median():.4f}"
    )

    print(
        "Exp6 median IoU =",
        f"{sub['exp6_best_iou'].median():.4f}"
    )


# ============================================================
# 8. confidence
# ============================================================

print()
print("=" * 70)
print("四、Recovered / Lost 的置信度")
print("=" * 70)


for name in [
    "recovered_by_exp6",
    "lost_by_exp6"
]:

    sub = df[
        df["gt_group"]
        ==
        name
    ]

    if len(sub) == 0:
        continue

    print()
    print(
        name
    )

    print(
        "Exp3 candidate conf：",
        f"{sub['exp3_best_conf'].mean():.4f}"
    )

    print(
        "Exp6 candidate conf：",
        f"{sub['exp6_best_conf'].mean():.4f}"
    )

    print(
        "Exp3 median conf：",
        f"{sub['exp3_best_conf'].median():.4f}"
    )

    print(
        "Exp6 median conf：",
        f"{sub['exp6_best_conf'].median():.4f}"
    )


# ============================================================
# 9. 按尺寸看 confidence
# ============================================================

print()
print("=" * 70)
print("五、不同尺寸的 Confidence")
print("=" * 70)


conf_rows = []


for size in SIZE_ORDER:

    sub = df[
        df["size_bin"]
        ==
        size
    ]

    if len(sub) == 0:
        continue

    conf_rows.append({

        "size_bin":
            size,

        "GT":
            len(sub),

        "Exp3_mean_conf":
            sub["exp3_best_conf"].mean(),

        "Exp6_mean_conf":
            sub["exp6_best_conf"].mean(),

        "Exp3_median_conf":
            sub["exp3_best_conf"].median(),

        "Exp6_median_conf":
            sub["exp6_best_conf"].median()

    })


conf_df = pd.DataFrame(
    conf_rows
)

print()

print(
    conf_df.to_string(
        index=False
    )
)


conf_df.to_csv(
    OUT_DIR
    / "mechanism_confidence_by_size.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 10. 找出最明显的 recovered
# ============================================================

print()
print("=" * 70)
print("六、最强 recovered 样本")
print("=" * 70)


recovered = df[
    df["gt_group"]
    ==
    "recovered_by_exp6"
].copy()


if len(recovered) > 0:

    recovered[
        "iou_gain"
    ] = (
        recovered["exp6_best_iou"]
        -
        recovered["exp3_best_iou"]
    )


    print()

    print(
        recovered[
            [
                "image",
                "gt_index",
                "size_bin",
                "gt_w_px",
                "gt_h_px",
                "gt_area_frac",
                "exp3_best_iou",
                "exp6_best_iou",
                "iou_gain",
                "exp6_best_conf"
            ]
        ]
        .sort_values(
            "iou_gain",
            ascending=False
        )
        .head(30)
        .to_string(
            index=False
        )
    )


# ============================================================
# 11. 找出最明显的 lost
# ============================================================

print()
print("=" * 70)
print("七、最强 lost 样本")
print("=" * 70)


lost = df[
    df["gt_group"]
    ==
    "lost_by_exp6"
].copy()


if len(lost) > 0:

    lost[
        "iou_drop"
    ] = (
        lost["exp6_best_iou"]
        -
        lost["exp3_best_iou"]
    )


    print()

    print(
        lost[
            [
                "image",
                "gt_index",
                "size_bin",
                "gt_w_px",
                "gt_h_px",
                "gt_area_frac",
                "exp3_best_iou",
                "exp6_best_iou",
                "iou_drop",
                "exp3_best_conf",
                "exp6_best_conf"
            ]
        ]
        .sort_values(
            "iou_drop"
        )
        .head(30)
        .to_string(
            index=False
        )
    )


# ============================================================
# 12. 小目标专门分析
# ============================================================

print()
print("=" * 70)
print("八、小目标机制")
print("=" * 70)


small = df[
    df["gt_area_frac"]
    < 0.005
].copy()


print()
print(
    "GT <0.5%：",
    len(small)
)


small_rec = (
    small["gt_group"]
    ==
    "recovered_by_exp6"
).sum()

small_lost = (
    small["gt_group"]
    ==
    "lost_by_exp6"
).sum()

small_both = (
    small["gt_group"]
    ==
    "both_found"
).sum()

small_missed = (
    small["gt_group"]
    ==
    "missed_by_both"
).sum()


print(
    "recovered =",
    small_rec
)

print(
    "lost =",
    small_lost
)

print(
    "both_found =",
    small_both
)

print(
    "missed =",
    small_missed
)

print()

print(
    "净收益 =",
    small_rec - small_lost
)


# ============================================================
# 13. 极小目标 <0.1%
# ============================================================

print()
print("=" * 70)
print("九、极小目标 <0.1%")
print("=" * 70)


tiny = df[
    df["size_bin"]
    ==
    "<0.1%"
].copy()


print()

print(
    "GT 数量 =",
    len(tiny)
)

print(
    "Exp3 Recall =",
    f"{tiny['exp3_hit'].mean() * 100:.2f}%"
)

print(
    "Exp6 Recall =",
    f"{tiny['exp6_hit'].mean() * 100:.2f}%"
)

print()

print(
    "Recovered =",
    (
        tiny["gt_group"]
        ==
        "recovered_by_exp6"
    ).sum()
)

print(
    "Lost =",
    (
        tiny["gt_group"]
        ==
        "lost_by_exp6"
    ).sum()
)

print(
    "Missed =",
    (
        tiny["gt_group"]
        ==
        "missed_by_both"
    ).sum()
)


# ============================================================
# 14. 来源图片簇
#
# IMG_0418_jpg.rf.xxxxx.jpg
# ↓
# IMG_0418_jpg
#
# Crack_223_jpg.rf.xxxxx.jpg
# ↓
# Crack_223_jpg
# ============================================================

def get_source_name(
    image_path
):

    name = Path(
        str(image_path)
    ).name

    # 去掉 .jpg
    stem = Path(name).stem

    # .rf.xxxxxxxx
    if ".rf." in stem:

        stem = stem.split(
            ".rf.",
            1
        )[0]

    return stem


df["source_group"] = (
    df["image"]
    .apply(
        get_source_name
    )
)


# ============================================================
# 15. 来源簇统计
# ============================================================

print()
print("=" * 70)
print("十、来源图片簇")
print("=" * 70)


source_rows = []


for source, sub in df.groupby(
    "source_group"
):

    total = len(sub)

    if total < 2:
        continue


    rec = (
        sub["gt_group"]
        ==
        "recovered_by_exp6"
    ).sum()

    lost_count = (
        sub["gt_group"]
        ==
        "lost_by_exp6"
    ).sum()

    both = (
        sub["gt_group"]
        ==
        "both_found"
    ).sum()

    missed = (
        sub["gt_group"]
        ==
        "missed_by_both"
    ).sum()


    source_rows.append({

        "source_group":
            source,

        "GT":
            total,

        "both_found":
            both,

        "recovered":
            rec,

        "lost":
            lost_count,

        "missed":
            missed,

        "net":
            rec - lost_count,

        "net_percent":
            (
                (rec - lost_count)
                /
                total
                *
                100
            )

    })


source_df = pd.DataFrame(
    source_rows
)


if len(source_df) > 0:

    source_df = (
        source_df
        .sort_values(
            [
                "net_percent",
                "GT"
            ],
            ascending=[
                False,
                False
            ]
        )
    )


    print()

    print(
        "最有利于 Exp6 的来源簇："
    )

    print(
        source_df
        .head(20)
        .to_string(
            index=False
        )
    )


    print()

    print(
        "最不利于 Exp6 的来源簇："
    )

    print(
        source_df
        .sort_values(
            [
                "net_percent",
                "GT"
            ],
            ascending=[
                True,
                False
            ]
        )
        .head(20)
        .to_string(
            index=False
        )
    )


    source_df.to_csv(
        OUT_DIR
        / "mechanism_source_groups.csv",
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 16. 来源簇 + 尺寸组合
# ============================================================

print()
print("=" * 70)
print("十一、来源簇 × 尺寸")
print("=" * 70)


combo = (
    df
    .groupby(
        [
            "source_group",
            "size_bin"
        ],
        observed=True
    )
    .agg(

        GT=(
            "gt_index",
            "count"
        ),

        recovered=(
            "gt_group",
            lambda x: (
                x
                ==
                "recovered_by_exp6"
            ).sum()
        ),

        lost=(
            "gt_group",
            lambda x: (
                x
                ==
                "lost_by_exp6"
            ).sum()
        )

    )
    .reset_index()
)


combo[
    "net"
] = (
    combo["recovered"]
    -
    combo["lost"]
)


combo = combo[
    combo["GT"] >= 2
]


print()

print(
    combo
    .sort_values(
        "net",
        ascending=False
    )
    .head(30)
    .to_string(
        index=False
    )
)


combo.to_csv(
    OUT_DIR
    / "mechanism_source_by_size.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 17. 最后结论自动汇总
# ============================================================

print()
print("=" * 70)
print("十二、自动汇总")
print("=" * 70)


overall_exp3 = (
    df["exp3_hit"]
    .mean()
)

overall_exp6 = (
    df["exp6_hit"]
    .mean()
)


print()

print(
    "总体："
)

print(
    f"Exp3 = {overall_exp3 * 100:.2f}%"
)

print(
    f"Exp6 = {overall_exp6 * 100:.2f}%"
)

print(
    f"Delta = {(overall_exp6 - overall_exp3) * 100:+.2f} pp"
)


print()

print(
    "各尺寸 Delta："
)

for size in SIZE_ORDER:

    sub = df[
        df["size_bin"]
        ==
        size
    ]

    if len(sub) == 0:
        continue

    delta = (
        sub["exp6_hit"].mean()
        -
        sub["exp3_hit"].mean()
    ) * 100

    print(
        f"{size:12s}: "
        f"{delta:+.2f} pp"
    )


print()
print(
    "分析完成。"
)

print()

print(
    "结果文件："
)

print(
    OUT_DIR
    / "mechanism_size_summary.csv"
)

print(
    OUT_DIR
    / "mechanism_confidence_by_size.csv"
)

print(
    OUT_DIR
    / "mechanism_source_groups.csv"
)

print(
    OUT_DIR
    / "mechanism_source_by_size.csv"
)