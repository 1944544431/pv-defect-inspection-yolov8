from pathlib import Path
import pandas as pd


ROOT = Path(r"D:\Other\pv-defect-inspection-yolov8")

SOURCE_CSV = (
    ROOT
    / "analysis_exp10_hardcase_cooccurrence"
    / "per_image_detail.csv"
)

FINAL_ROOT = (
    ROOT
    / "analysis_exp10_final_visualization"
)

RECOVERED_DIR = FINAL_ROOT / "recovered_13"
PERSISTENT_DIR = FINAL_ROOT / "persistent_9"

OUTPUT_CSV = FINAL_ROOT / "final_visualization_summary.csv"


# ============================================================
# 读取原始 hard-case 分析
# ============================================================

df = pd.read_csv(SOURCE_CSV)


# 严格使用正式标记
recovered = df[df["recovered_by_exp10"] == 1].copy()
persistent = df[df["missed_by_both"] == 1].copy()

if len(recovered) != 13:
    raise RuntimeError(
        f"Recovered 数量异常：{len(recovered)}，预期 13"
    )

if len(persistent) != 9:
    raise RuntimeError(
        f"Persistent 数量异常：{len(persistent)}，预期 9"
    )


# ============================================================
# 建立最终目录文件索引
# ============================================================

def index_files(folder):
    result = {}

    for p in folder.glob("*.jpg"):
        result[p.name.lower()] = p

    return result


recovered_files = index_files(RECOVERED_DIR)
persistent_files = index_files(PERSISTENT_DIR)


# ============================================================
# 根据 image_name 找最终可视化文件
# ============================================================

def find_output(image_name, file_index):
    stem = Path(image_name).stem.lower()

    matches = []

    for filename, path in file_index.items():
        if stem in filename:
            matches.append(path)

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        # 优先选择文件名完全包含原始 stem 的
        exact = [
            p for p in matches
            if stem in p.stem.lower()
        ]

        if len(exact) >= 1:
            return exact[0]

    return None


# ============================================================
# 生成最终记录
# ============================================================

records = []


# ------------------------------------------------------------
# Recovered 13
# ------------------------------------------------------------

for rank, (_, row) in enumerate(
    recovered.sort_values(["group", "image_name"]).iterrows(),
    start=1
):

    image_name = str(row["image_name"])

    output_path = find_output(
        image_name,
        recovered_files
    )

    if output_path is None:
        raise RuntimeError(
            f"Recovered 可视化文件找不到：{image_name}"
        )

    records.append({
        "case_type": "recovered",
        "rank": rank,
        "image_name": image_name,
        "visualization_file": output_path.name,
        "visualization_path": str(output_path),
        "split": row["split"],
        "group": row["group"],
        "cracked_gt": row["cracked_gt"],
        "exp3_cracked_correct": row["exp3_cracked_correct"],
        "exp3_cracked_missed": row["exp3_cracked_missed"],
        "exp3_cracked_found_image": row["exp3_cracked_found_image"],
        "exp10_cracked_correct": row["exp10_cracked_correct"],
        "exp10_cracked_missed": row["exp10_cracked_missed"],
        "exp10_cracked_found_image": row["exp10_cracked_found_image"],
        "exp3_cracked_recall": row["exp3_cracked_recall"],
        "exp10_cracked_recall": row["exp10_cracked_recall"],
        "recovered_by_exp10": row["recovered_by_exp10"],
        "missed_by_both": row["missed_by_both"],
    })


# ------------------------------------------------------------
# Persistent 9
# ------------------------------------------------------------

for rank, (_, row) in enumerate(
    persistent.sort_values(["group", "image_name"]).iterrows(),
    start=1
):

    image_name = str(row["image_name"])

    output_path = find_output(
        image_name,
        persistent_files
    )

    if output_path is None:
        raise RuntimeError(
            f"Persistent 可视化文件找不到：{image_name}"
        )

    records.append({
        "case_type": "persistent",
        "rank": rank,
        "image_name": image_name,
        "visualization_file": output_path.name,
        "visualization_path": str(output_path),
        "split": row["split"],
        "group": row["group"],
        "cracked_gt": row["cracked_gt"],
        "exp3_cracked_correct": row["exp3_cracked_correct"],
        "exp3_cracked_missed": row["exp3_cracked_missed"],
        "exp3_cracked_found_image": row["exp3_cracked_found_image"],
        "exp10_cracked_correct": row["exp10_cracked_correct"],
        "exp10_cracked_missed": row["exp10_cracked_missed"],
        "exp10_cracked_found_image": row["exp10_cracked_found_image"],
        "exp3_cracked_recall": row["exp3_cracked_recall"],
        "exp10_cracked_recall": row["exp10_cracked_recall"],
        "recovered_by_exp10": row["recovered_by_exp10"],
        "missed_by_both": row["missed_by_both"],
    })


# ============================================================
# 保存
# ============================================================

summary = pd.DataFrame(records)

summary["case_order"] = summary["case_type"].map({
    "recovered": 0,
    "persistent": 1
})

summary = (
    summary
    .sort_values(["case_order", "rank"])
    .drop(columns=["case_order"])
)

summary.to_csv(
    OUTPUT_CSV,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 最终验证
# ============================================================

recovered_count = len(summary[summary["case_type"] == "recovered"])
persistent_count = len(summary[summary["case_type"] == "persistent"])

print("=" * 80)
print("Exp10 最终可视化 Summary")
print("=" * 80)

print(f"Recovered：{recovered_count} / 13")
print(f"Persistent：{persistent_count} / 9")
print(f"Total：{len(summary)} / 22")

print("\nCSV：")
print(OUTPUT_CSV)

print("\n目录文件数量：")
print(
    f"recovered_13："
    f"{len(list(RECOVERED_DIR.glob('*.jpg')))}"
)

print(
    f"persistent_9："
    f"{len(list(PERSISTENT_DIR.glob('*.jpg')))}"
)

print("\n" + "=" * 80)
print("最终验证完成")
print("=" * 80)