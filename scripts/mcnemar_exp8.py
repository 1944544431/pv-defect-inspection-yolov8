import math
import pandas as pd

CSV_PATH = (r"D:\Other\pv-defect-inspection-yolov8\analysis_exp3_vs_exp6_vs_exp7_vs_exp8\gt_iou_analysis\per_gt_exp3_exp6_exp7_exp8.csv")
BINS = ["OVERALL", "<0.1%", "0.1%-0.5%", "0.5%-2%", "2%-5%", ">=5%"]


def exact_mcnemar(a, b):
    a = a.astype(bool)
    b = b.astype(bool)
    b_only = int(((~a) & b).sum())
    a_only = int((a & (~b)).sum())
    n = b_only + a_only
    if n == 0:
        return 1.0, b_only, a_only
    k = min(b_only, a_only)
    tail = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return min(1.0, 2.0 * tail), b_only, a_only


def run(df, baseline_name, baseline_col):
    rows = []
    for size_bin in BINS:
        sub = df if size_bin == "OVERALL" else df[df["size_bin"] == size_bin]
        p, new_only, baseline_only = exact_mcnemar(sub[baseline_col], sub["exp8_hit"])
        rows.append({"comparison": f"{baseline_name} vs Exp8", "size_bin": size_bin, "n_gt": len(sub), "exp8_only": new_only, f"{baseline_name}_only": baseline_only, "net_gain_gt": new_only - baseline_only, "p_value": p, "significant_0.05": p < 0.05})
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(CSV_PATH)
    if len(df) != 1457:
        raise RuntimeError(f"Expected 1457 GTs, got {len(df)}")
    result = pd.concat([run(df, "Exp3", "exp3_hit"), run(df, "Exp6", "exp6_hit")], ignore_index=True)
    print(result.to_string(index=False))
    out = r"D:\Other\pv-defect-inspection-yolov8\analysis_exp3_vs_exp6_vs_exp7_vs_exp8\gt_iou_analysis\mcnemar_exp3_exp6_vs_exp8.csv"
    result.to_csv(out, index=False, encoding="utf-8-sig")
    print("Saved:", out)


if __name__ == "__main__":
    main()
