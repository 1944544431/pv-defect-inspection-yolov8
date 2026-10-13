from pathlib import Path
import math
import pandas as pd


CSV_PATH = (
    str(Path(__file__).resolve().parent.parent) +
    r"\analysis_exp3_vs_exp6_vs_exp7_vs_exp8"
    r"\gt_iou_analysis"
    r"\per_gt_exp3_exp6_exp7_exp8.csv"
)


BINS = [
    "OVERALL",
    "<0.1%",
    "0.1%-0.5%",
    "0.5%-2%",
    "2%-5%",
    ">=5%",
]


def exact_mcnemar(a, b):
    """
    Exact two-sided McNemar test.

    a = baseline hit
    b = new model hit

    b_only: new model hit, baseline miss
    a_only: baseline hit, new model miss
    """

    a = a.astype(bool)
    b = b.astype(bool)

    b_only = int(((~a) & b).sum())
    a_only = int((a & (~b)).sum())

    discordant = b_only + a_only

    if discordant == 0:
        return 1.0, b_only, a_only

    k = min(
        b_only,
        a_only
    )

    prob = 0.0

    for i in range(k + 1):
        prob += (
            math.comb(
                discordant,
                i
            )
            * (0.5 ** discordant)
        )

    p_value = min(
        1.0,
        2.0 * prob
    )

    return (
        p_value,
        b_only,
        a_only
    )


def run_comparison(df, baseline_name, baseline_col):

    rows = []

    for size_bin in BINS:

        if size_bin == "OVERALL":
            sub = df
        else:
            sub = df[
                df["size_bin"] == size_bin
            ]

        p, new_only, baseline_only = exact_mcnemar(
            sub[baseline_col],
            sub["exp8_hit"]
        )

        rows.append({
            "comparison":
                f"{baseline_name} vs Exp8",

            "size_bin":
                size_bin,

            "n_gt":
                len(sub),

            "exp8_only":
                new_only,

            f"{baseline_name}_only":
                baseline_only,

            "net_gain_gt":
                new_only - baseline_only,

            "p_value":
                p,

            "significant_0.05":
                p < 0.05
        })

    return pd.DataFrame(rows)


def main():

    print("=" * 80)
    print("Exact McNemar Test: Exp3 / Exp6 vs Exp8")
    print("=" * 80)

    df = pd.read_csv(
        CSV_PATH
    )

    print(
        f"\n读取 GT：{len(df)}"
    )

    if len(df) != 1457:
        raise RuntimeError(
            f"GT 数量异常：{len(df)}，预期 1457"
        )

    exp3 = run_comparison(
        df,
        "Exp3",
        "exp3_hit"
    )

    exp6 = run_comparison(
        df,
        "Exp6",
        "exp6_hit"
    )

    result = pd.concat(
        [
            exp3,
            exp6
        ],
        ignore_index=True
    )

    print("\n")
    print("=" * 80)
    print("McNemar 结果")
    print("=" * 80)

    print(
        result.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # 保存
    # --------------------------------------------------------

    output_path = (
        str(Path(__file__).resolve().parent.parent) +
        r"\analysis_exp3_vs_exp6_vs_exp7_vs_exp8"
        r"\gt_iou_analysis"
        r"\mcnemar_exp3_exp6_vs_exp8.csv"
    )

    result.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n结果已保存：")
    print(output_path)


if __name__ == "__main__":
    main()