from pathlib import Path
import re

ROOT = Path.cwd()

TARGET_FILES = [
    "experiments/analyze_exp8_gt_size.py",
    "experiments/analyze_exp8_mechanism.py",
    "experiments/compare_exp3_exp6_exp7.py",
    "experiments/compare_exp3_exp6_exp7_exp8.py",
    "experiments/diagnose_exp8_predictions.py",
    "experiments/exp7_tiled_predict.py",
    "experiments/exp8_hybrid_predict.py",
    "experiments/mcnemar_exp8.py",
    "experiments/plot_exp8_pr_curve.py",
    "scripts/analyze_exp8_mechanism.py",
    "scripts/exp7_tiled_predict.py",
    "scripts/exp8_hybrid_predict.py",
]

IMPORT_LINE = "from pathlib import Path"

for rel in TARGET_FILES:
    p = ROOT / rel
    if not p.exists():
        print(f"[skip] not found: {rel}")
        continue

    text = p.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)

    # 已有导入，跳过
    if any(IMPORT_LINE in line for line in lines):
        print(f"[skip] already has import: {rel}")
        continue

    # 找到第一个 import 或 from ... import 的位置
    insert_idx = None
    for i, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            insert_idx = i
            break

    if insert_idx is None:
        # 没有 import，插到文件开头（跳过 shebang 和 coding）
        insert_idx = 0
        for i, line in enumerate(lines):
            if line.startswith("#"):
                insert_idx = i + 1
            else:
                break

    lines.insert(insert_idx, IMPORT_LINE + "\n")
    p.write_text("".join(lines), encoding="utf-8")
    print(f"[updated] {rel}")

print("\nDone.")