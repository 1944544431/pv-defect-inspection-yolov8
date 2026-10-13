from pathlib import Path
import os
import pandas as pd

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
INPUT = os.path.join(PROJECT_ROOT, r"analysis_exp3_vs_exp6_vs_exp7_vs_exp8\gt_iou_analysis\per_gt_exp3_exp6_exp7_exp8.csv")
OUT_DIR = os.path.join(PROJECT_ROOT, r"analysis_exp3_vs_exp6_vs_exp7_vs_exp8\gt_iou_analysis")
SIZE_ORDER = ["<0.1%", "0.1%-0.5%", "0.5%-2%", "2%-5%", ">=5%"]


def analyze(df, baseline_col, baseline_name):
    rows = []
    for size_bin in SIZE_ORDER:
        sub = df[df["size_bin"] == size_bin]
        recovered = sub[(~sub[baseline_col]) & sub["exp8_hit"]]
        lost = sub[sub[baseline_col] & (~sub["exp8_hit"])]
        rows.append({"baseline": baseline_name, "size_bin": size_bin, "recovered_count": len(recovered), "lost_count": len(lost), "net_gain": len(recovered) - len(lost), "recovered_full": int((recovered["exp8_match_source"] == "full").sum()), "recovered_tile": int((recovered["exp8_match_source"] == "tile").sum()), "lost_full": int((lost["exp8_match_source"] == "full").sum()), "lost_tile": int((lost["exp8_match_source"] == "tile").sum())})
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(INPUT)
    print("GT:", len(df))
    print("\nExp8 hit source:")
    print(df[df["exp8_hit"]]["exp8_match_source"].value_counts().to_string())
    r3 = analyze(df, "exp3_hit", "Exp3")
    r6 = analyze(df, "exp6_hit", "Exp6")
    unique = []
    for b in SIZE_ORDER:
        sub = df[(df["size_bin"] == b) & (~df["exp3_hit"]) & (~df["exp6_hit"]) & (df["exp8_hit"])]
        unique.append({"size_bin": b, "unique_exp8_recovery": len(sub), "from_full": int((sub["exp8_match_source"] == "full").sum()), "from_tile": int((sub["exp8_match_source"] == "tile").sum())})
    unique = pd.DataFrame(unique)
    print("\nExp3 -> Exp8\n", r3.to_string(index=False))
    print("\nExp6 -> Exp8\n", r6.to_string(index=False))
    print("\nExp3 + Exp6 missed, Exp8 hit\n", unique.to_string(index=False))
    r3.to_csv(os.path.join(OUT_DIR, "exp3_vs_exp8_recovery_by_size_source.csv"), index=False, encoding="utf-8-sig")
    r6.to_csv(os.path.join(OUT_DIR, "exp6_vs_exp8_recovery_by_size_source.csv"), index=False, encoding="utf-8-sig")
    unique.to_csv(os.path.join(OUT_DIR, "exp8_unique_recovery_by_size_source.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
