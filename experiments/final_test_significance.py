import math
import pandas as pd


CSV = r"runs\final_test_evaluation\per_gt_final_test.csv"


SIZE_ORDER = [
    "<0.1%",
    "0.1%-0.5%",
    "0.5%-2%",
    "2%-5%",
    ">=5%",
]


def exact_mcnemar_p(a_only, b_only):
    """
    Exact two-sided McNemar test.

    discordant pairs:
        a_only = A hit, B miss
        b_only = A miss, B hit

    Under H0:
        X ~ Binomial(n, 0.5)
    """
    n = a_only + b_only

    if n == 0:
        return 1.0

    k = min(a_only, b_only)

    # two-sided exact binomial probability
    p = 0.0

    for i in range(k + 1):
        p += (
            math.comb(n, i)
            * (0.5 ** n)
        )

    p *= 2.0

    return min(1.0, p)


def test_pair(data, a, b):

    aa = data[a].astype(int)
    bb = data[b].astype(int)

    both_hit = (
        (aa == 1) &
        (bb == 1)
    ).sum()

    a_only = (
        (aa == 1) &
        (bb == 0)
    ).sum()

    b_only = (
        (aa == 0) &
        (bb == 1)
    ).sum()

    both_miss = (
        (aa == 0) &
        (bb == 0)
    ).sum()

    p = exact_mcnemar_p(
        int(a_only),
        int(b_only)
    )

    return {
        "both_hit": int(both_hit),
        "a_only": int(a_only),
        "b_only": int(b_only),
        "both_miss": int(both_miss),
        "p": p,
    }


# ============================================================
# 读取
# ============================================================

df = pd.read_csv(
    CSV,
    encoding="utf-8-sig"
)


# ============================================================
# 一个 GT 一行
# ============================================================

df = (
    df.pivot_table(
        index=[
            "image",
            "gt_index",
            "size_bin"
        ],
        columns="method",
        values="hit",
        aggfunc="first",
    )
    .reset_index()
)


print("=" * 80)
print("FINAL TEST McNemar EXACT TEST")
print("=" * 80)


# ============================================================
# 总体
# ============================================================

print()
print("总体比较")
print("-" * 80)

for a, b in [
    ("Exp3", "Exp8"),
    ("Exp6", "Exp8"),
]:

    r = test_pair(
        df,
        a,
        b
    )

    print(
        f"{a} vs {b}"
    )

    print(
        f"  {a}_only  = {r['a_only']}"
    )

    print(
        f"  {b}_only  = {r['b_only']}"
    )

    print(
        f"  both_hit  = {r['both_hit']}"
    )

    print(
        f"  both_miss = {r['both_miss']}"
    )

    print(
        f"  p-value   = {r['p']:.10g}"
    )

    if r["p"] < 0.05:
        print(
            "  结论     = 显著"
        )
    else:
        print(
            "  结论     = 不显著"
        )

    print()


# ============================================================
# 按尺寸
# ============================================================

print()
print("按裂纹尺寸")
print("=" * 80)

for size in SIZE_ORDER:

    g = df[
        df["size_bin"] == size
    ]

    print()
    print(
        f"{size} "
        f"(GT={len(g)})"
    )

    # --------------------------------------------------------
    # Exp3 vs Exp8
    # --------------------------------------------------------

    r38 = test_pair(
        g,
        "Exp3",
        "Exp8"
    )

    print(
        f"  Exp3 vs Exp8: "
        f"recovered={r38['b_only']}, "
        f"lost={r38['a_only']}, "
        f"p={r38['p']:.10g}"
    )

    # --------------------------------------------------------
    # Exp6 vs Exp8
    # --------------------------------------------------------

    r68 = test_pair(
        g,
        "Exp6",
        "Exp8"
    )

    print(
        f"  Exp6 vs Exp8: "
        f"recovered={r68['b_only']}, "
        f"lost={r68['a_only']}, "
        f"p={r68['p']:.10g}"
    )


print()
print("=" * 80)
print("完成")
print("=" * 80)