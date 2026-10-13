# -*- coding: utf-8 -*-

from pathlib import Path
import math
import pandas as pd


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


SIZE_ORDER = [
    "<0.1%",
    "0.1%-0.5%",
    "0.5%-2%",
    "2%-5%",
    ">=5%"
]


# ============================================================
# Exact McNemar test
# ============================================================

def mcnemar_exact(
    recovered,
    lost
):

    n = recovered + lost

    if n == 0:

        return 1.0

    k = min(
        recovered,
        lost
    )

    cumulative = sum(
        math.comb(n, i)
        for i in range(k + 1)
    )

    p = (
        2
        *
        cumulative
        /
        (2 ** n)
    )

    return min(
        1.0,
        p
    )


# ============================================================
# 读取
# ============================================================

df = pd.read_csv(
    INPUT
)


# ============================================================
# 分析
# ============================================================

rows = []


for size in SIZE_ORDER:

    sub = df[
        df["size_bin"]
        ==
        size
    ]

    recovered = (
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


    p = mcnemar_exact(
        recovered,
        lost
    )


    rows.append({

        "size_bin":
            size,

        "GT":
            len(sub),

        "both_found":
            both,

        "recovered_Exp6":
            recovered,

        "lost_Exp6":
            lost,

        "missed_both":
            missed,

        "net":
            recovered - lost,

        "delta_percentage_points":
            (
                recovered - lost
            )
            /
            max(len(sub), 1)
            *
            100,

        "McNemar_exact_p":
            p,

        "significant_0.05":
            p < 0.05,

        "significant_0.01":
            p < 0.01

    })


result = pd.DataFrame(
    rows
)


print("=" * 70)
print("McNemar 配对显著性检验")
print("=" * 70)

print()

print(
    result.to_string(
        index=False
    )
)


result.to_csv(
    OUT_DIR
    /
    "mcnemar_by_size.csv",
    index=False,
    encoding="utf-8-sig"
)


print()
print("=" * 70)
print("重点解释")
print("=" * 70)


for _, r in result.iterrows():

    size = r["size_bin"]
    rec = int(r["recovered_Exp6"])
    lost = int(r["lost_Exp6"])
    p = float(r["McNemar_exact_p"])

    if p < 0.01:

        conclusion = "高度显著"

    elif p < 0.05:

        conclusion = "显著"

    elif p < 0.10:

        conclusion = "存在趋势，但未达到 0.05"

    else:

        conclusion = "无显著差异"


    print()

    print(
        f"{size}: "
        f"recovered={rec}, "
        f"lost={lost}, "
        f"p={p:.6f}, "
        f"{conclusion}"
    )


print()
print(
    "结果已保存："
)

print(
    OUT_DIR
    /
    "mcnemar_by_size.csv"
)