from pathlib import Path
import pandas as pd
import shutil


# ============================================================
# 路径
# ============================================================

ROOT = Path(r"D:\Other\pv-defect-inspection-yolov8")

CSV_PATH = (
    ROOT
    / "analysis_exp10_hardcase_cooccurrence"
    / "per_image_detail.csv"
)

VIS_ROOT = (
    ROOT
    / "analysis_exp10_hardcase_visualization"
)

RECOVERED_SRC = VIS_ROOT / "recovered"
PERSISTENT_SRC = VIS_ROOT / "persistent"

FINAL_ROOT = ROOT / "analysis_exp10_final_visualization"

RECOVERED_DST = FINAL_ROOT / "recovered_13"
PERSISTENT_DST = FINAL_ROOT / "persistent_9"

SUMMARY_PATH = FINAL_ROOT / "final_visualization_summary.csv"


# ============================================================
# 工具函数
# ============================================================

def build_file_index(folder: Path):
    """
    递归建立：
        文件名 -> 文件路径
    """
    index = {}

    if not folder.exists():
        print(f"[警告] 目录不存在：{folder}")
        return index

    for p in folder.rglob("*"):
        if p.is_file():
            index[p.name.lower()] = p

    return index


def find_visualization(image_name, exact_index):
    """
    根据原始 image_name 找对应可视化文件。
    优先精确匹配文件名。
    """
    key = image_name.lower()

    # 精确文件名
    if key in exact_index:
        return exact_index[key]

    # stem 匹配，防止可视化脚本修改过扩展名
    stem = Path(image_name).stem.lower()

    candidates = []

    for name, path in exact_index.items():
        if Path(name).stem.lower() == stem:
            candidates.append(path)

    if len(candidates) == 1:
        return candidates[0]

    return None


def prepare_dir(folder):
    folder.mkdir(parents=True, exist_ok=True)

    # 清理已有文件
    for p in folder.iterdir():
        if p.is_file():
            try:
                p.unlink()
            except Exception as e:
                print(f"[警告] 无法删除：{p}")
                print(f"       {e}")


# ============================================================
# 主程序
# ============================================================

print("=" * 80)
print("Exp10 最终 Hard-case 可视化筛选")
print("=" * 80)


# ------------------------------------------------------------
# 读取 CSV
# ------------------------------------------------------------

print("\n读取：")
print(CSV_PATH)

if not CSV_PATH.exists():
    raise FileNotFoundError(f"找不到 CSV：{CSV_PATH}")

df = pd.read_csv(CSV_PATH)

print(f"\nCSV 总行数：{len(df)}")


# ------------------------------------------------------------
# 检查必要字段
# ------------------------------------------------------------

required_columns = [
    "image_name",
    "split",
    "group",
    "cracked_gt",
    "exp3_cracked_correct",
    "exp3_cracked_missed",
    "exp3_cracked_found_image",
    "exp10_cracked_correct",
    "exp10_cracked_missed",
    "exp10_cracked_found_image",
    "recovered_by_exp10",
    "lost_by_exp10",
    "both_found",
    "missed_by_both",
]

missing_columns = [
    c for c in required_columns
    if c not in df.columns
]

if missing_columns:
    raise ValueError(
        "CSV 缺少必要字段：\n"
        + "\n".join(missing_columns)
    )


# ============================================================
# 严格筛选最终案例
# ============================================================

recovered_df = df[df["recovered_by_exp10"] == 1].copy()
persistent_df = df[df["missed_by_both"] == 1].copy()

recovered_df = recovered_df.sort_values(
    by=["group", "image_name"]
).reset_index(drop=True)

persistent_df = persistent_df.sort_values(
    by=["group", "image_name"]
).reset_index(drop=True)


print("\n" + "=" * 80)
print("最终案例数量")
print("=" * 80)

print(f"Recovered：{len(recovered_df)}")
print(f"Persistent：{len(persistent_df)}")


# ------------------------------------------------------------
# 严格检查
# ------------------------------------------------------------

if len(recovered_df) != 13:
    raise RuntimeError(
        f"Recovered 数量不是预期的 13，而是 {len(recovered_df)}。"
    )

if len(persistent_df) != 9:
    raise RuntimeError(
        f"Persistent 数量不是预期的 9，而是 {len(persistent_df)}。"
    )

print("\n数量检查通过：13 + 9")


# ============================================================
# 建立现有可视化文件索引
# ============================================================

print("\n" + "=" * 80)
print("建立现有可视化文件索引")
print("=" * 80)

print(f"\nRecovered 源目录：")
print(RECOVERED_SRC)

recovered_index = build_file_index(RECOVERED_SRC)

print(f"找到可视化文件：{len(recovered_index)}")

print(f"\nPersistent 源目录：")
print(PERSISTENT_SRC)

persistent_index = build_file_index(PERSISTENT_SRC)

print(f"找到可视化文件：{len(persistent_index)}")


# ============================================================
# 准备输出目录
# ============================================================

prepare_dir(RECOVERED_DST)
prepare_dir(PERSISTENT_DST)

FINAL_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 复制最终 Recovered 13
# ============================================================

print("\n" + "=" * 80)
print("筛选 Recovered 13")
print("=" * 80)

records = []

recovered_success = 0
recovered_failed = 0

for idx, row in recovered_df.iterrows():

    image_name = str(row["image_name"])

    src = find_visualization(
        image_name,
        recovered_index
    )

    if src is None:
        src = find_visualization(
              image_name,
              recovered_index
    )
    dst_name = f"{idx + 1:02d}_{image_name}"
    dst = RECOVERED_DST / dst_name

    shutil.copy2(src, dst)

    recovered_success += 1

    records.append({
        "case_type": "recovered",
        "rank": idx + 1,
        "image_name": image_name,
        "visualization_file": dst_name,
        "split": row["split"],
        "group": row["group"],
        "cracked_gt": row["cracked_gt"],
        "exp3_cracked_correct": row["exp3_cracked_correct"],
        "exp3_cracked_missed": row["exp3_cracked_missed"],
        "exp3_cracked_found_image": row["exp3_cracked_found_image"],
        "exp10_cracked_correct": row["exp10_cracked_correct"],
        "exp10_cracked_missed": row["exp10_cracked_missed"],
        "exp10_cracked_found_image": row["exp10_cracked_found_image"],
        "recovered_by_exp10": row["recovered_by_exp10"],
        "missed_by_both": row["missed_by_both"],
    })

    print(
        f"[{idx + 1:02d}/13] "
        f"{image_name}"
    )


print(
    f"\nRecovered 完成："
    f"成功 {recovered_success}，"
    f"缺失 {recovered_failed}"
)


# ============================================================
# 复制最终 Persistent 9
# ============================================================

print("\n" + "=" * 80)
print("筛选 Persistent 9")
print("=" * 80)

persistent_success = 0
persistent_failed = 0

for idx, row in persistent_df.iterrows():

    image_name = str(row["image_name"])

    src = find_visualization(
        image_name,
        persistent_index
    )

    if src is None:
        print(f"[缺失] {image_name}")
        persistent_failed += 1
        continue

    dst_name = f"{idx + 1:02d}_{image_name}"
    dst = PERSISTENT_DST / dst_name

    shutil.copy2(src, dst)

    persistent_success += 1

    records.append({
        "case_type": "persistent",
        "rank": idx + 1,
        "image_name": image_name,
        "visualization_file": dst_name,
        "split": row["split"],
        "group": row["group"],
        "cracked_gt": row["cracked_gt"],
        "exp3_cracked_correct": row["exp3_cracked_correct"],
        "exp3_cracked_missed": row["exp3_cracked_missed"],
        "exp3_cracked_found_image": row["exp3_cracked_found_image"],
        "exp10_cracked_correct": row["exp10_cracked_correct"],
        "exp10_cracked_missed": row["exp10_cracked_missed"],
        "exp10_cracked_found_image": row["exp10_cracked_found_image"],
        "recovered_by_exp10": row["recovered_by_exp10"],
        "missed_by_both": row["missed_by_both"],
    })

    print(
        f"[{idx + 1:02d}/9] "
        f"{image_name}"
    )


print(
    f"\nPersistent 完成："
    f"成功 {persistent_success}，"
    f"缺失 {persistent_failed}"
)


# ============================================================
# 保存最终 Summary
# ============================================================

summary_df = pd.DataFrame(records)

# 固定顺序
summary_df["case_order"] = summary_df["case_type"].map({
    "recovered": 0,
    "persistent": 1
})

summary_df = (
    summary_df
    .sort_values(["case_order", "rank"])
    .drop(columns=["case_order"])
)

summary_df.to_csv(
    SUMMARY_PATH,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 最终检查
# ============================================================

actual_recovered = len(
    list(RECOVERED_DST.iterdir())
) if RECOVERED_DST.exists() else 0

actual_persistent = len(
    list(PERSISTENT_DST.iterdir())
) if PERSISTENT_DST.exists() else 0


print("\n" + "=" * 80)
print("最终结果")
print("=" * 80)

print(f"Recovered：{actual_recovered} / 13")
print(f"Persistent：{actual_persistent} / 9")

print("\n输出目录：")
print(RECOVERED_DST)
print(PERSISTENT_DST)

print("\nSummary：")
print(SUMMARY_PATH)

print("\n" + "=" * 80)
print("完成")
print("=" * 80)