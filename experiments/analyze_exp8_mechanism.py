from pathlib import Path
import os
import pandas as pd


PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)

INPUT = os.path.join(
    PROJECT_ROOT,
    r"analysis_exp3_vs_exp6_vs_exp7_vs_exp8"
    r"\gt_iou_analysis"
    r"\per_gt_exp3_exp6_exp7_exp8.csv"
)

OUT_DIR = os.path.join(
    PROJECT_ROOT,
    r"analysis_exp3_vs_exp6_vs_exp7_vs_exp8"
    r"\gt_iou_analysis"
)

os.makedirs(OUT_DIR, exist_ok=True)


SIZE_ORDER = [
    "<0.1%",
    "0.1%-0.5%",
    "0.5%-2%",
    "2%-5%",
    ">=5%"
]


def summary_recovery(df, baseline_col, baseline_name):

    rows = []

    for size_bin in SIZE_ORDER:

        sub = df[
            df["size_bin"] == size_bin
        ]

        recovered = sub[
            (~sub[baseline_col])
            &
            (sub["exp8_hit"])
        ]

        lost = sub[
            (sub[baseline_col])
            &
            (~sub["exp8_hit"])
        ]

        rows.append({
            "baseline": baseline_name,
            "size_bin": size_bin,
            "recovered_count": len(recovered),
            "lost_count": len(lost),
            "net_gain": len(recovered) - len(lost),

            "recovered_full": int(
                (
                    recovered["exp8_match_source"]
                    == "full"
                ).sum()
            ),

            "recovered_tile": int(
                (
                    recovered["exp8_match_source"]
                    == "tile"
                ).sum()
            ),

            "lost_full": int(
                (
                    lost["exp8_match_source"]
                    == "full"
                ).sum()
            ),

            "lost_tile": int(
                (
                    lost["exp8_match_source"]
                    == "tile"
                ).sum()
            )
        })

    return pd.DataFrame(rows)


def unique_recovery(df):

    rows = []

    for size_bin in SIZE_ORDER:

        sub = df[
            df["size_bin"] == size_bin
        ]

        # Exp3 / Exp6都失败，Exp8成功
        unique = sub[
            (~sub["exp3_hit"])
            &
            (~sub["exp6_hit"])
            &
            (sub["exp8_hit"])
        ]

        rows.append({
            "size_bin": size_bin,
            "unique_exp8_recovery": len(unique),
            "from_full": int(
                (
                    unique["exp8_match_source"]
                    == "full"
                ).sum()
            ),
            "from_tile": int(
                (
                    unique["exp8_match_source"]
                    == "tile"
                ).sum()
            )
        })

    return pd.DataFrame(rows)


def main():

    df = pd.read_csv(INPUT)

    print("=" * 80)
    print("Exp8 Mechanism Analysis")
    print("=" * 80)

    print("\nGT:", len(df))

    print("\nExp8 hit source:")
    print(
        df[df["exp8_hit"]]
        ["exp8_match_source"]
        .value_counts()
        .to_string()
    )

    # --------------------------------------------------------
    # Exp3 -> Exp8
    # --------------------------------------------------------

    r3 = summary_recovery(
        df,
        "exp3_hit",
        "Exp3"
    )

    print("\n")
    print("=" * 80)
    print("Exp3 -> Exp8")
    print("=" * 80)

    print(
        r3.to_string(index=False)
    )

    # --------------------------------------------------------
    # Exp6 -> Exp8
    # --------------------------------------------------------

    r6 = summary_recovery(
        df,
        "exp6_hit",
        "Exp6"
    )

    print("\n")
    print("=" * 80)
    print("Exp6 -> Exp8")
    print("=" * 80)

    print(
        r6.to_string(index=False)
    )

    # --------------------------------------------------------
    # Exp3/Exp6都失败，Exp8成功
    # --------------------------------------------------------

    unique = unique_recovery(df)

    print("\n")
    print("=" * 80)
    print("Exp3 + Exp6 都失败，但 Exp8 成功")
    print("=" * 80)

    print(
        unique.to_string(index=False)
    )

    # --------------------------------------------------------
    # 四模型模式
    # --------------------------------------------------------

    patterns = (
        df["four_model_pattern"]
        if "four_model_pattern" in df.columns
        else None
    )

    if patterns is None:

        def make_pattern(row):

            return (
                f"{int(row['exp3_hit'])}"
                f"{int(row['exp6_hit'])}"
                f"{int(row['exp7_hit'])}"
                f"{int(row['exp8_hit'])}"
            )

        df["four_model_pattern"] = df.apply(
            make_pattern,
            axis=1
        )

    print("\n")
    print("=" * 80)
    print("四模型模式")
    print("=" * 80)

    print(
        df["four_model_pattern"]
        .value_counts()
        .rename_axis("pattern")
        .reset_index(name="count")
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # 保存
    # --------------------------------------------------------

    r3_path = os.path.join(
        OUT_DIR,
        "exp3_vs_exp8_recovery_by_size_source.csv"
    )

    r6_path = os.path.join(
        OUT_DIR,
        "exp6_vs_exp8_recovery_by_size_source.csv"
    )

    unique_path = os.path.join(
        OUT_DIR,
        "exp8_unique_recovery_by_size_source.csv"
    )

    r3.to_csv(
        r3_path,
        index=False,
        encoding="utf-8-sig"
    )

    r6.to_csv(
        r6_path,
        index=False,
        encoding="utf-8-sig"
    )

    unique.to_csv(
        unique_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n输出：")
    print(r3_path)
    print(r6_path)
    print(unique_path)


if __name__ == "__main__":
    main()