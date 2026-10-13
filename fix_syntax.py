from pathlib import Path

ROOT = Path.cwd()

TARGET_FILES = [
    "experiments/analyze_exp8_gt_size.py",
    "experiments/diagnose_exp8_predictions.py",
    "experiments/mcnemar_exp8.py",
    "experiments/plot_exp8_pr_curve.py",
]

TARGET = "str(Path(__file__).resolve().parent.parent)"

for rel in TARGET_FILES:
    p = ROOT / rel
    if not p.exists():
        print(f"[skip] {rel}")
        continue

    lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
    changed = False
    for i, line in enumerate(lines):
        stripped = line.rstrip()
        # 当前行以 str(Path(...)) 结尾（可能带空白）
        if stripped.endswith(TARGET):
            # 检查下一行是否以字符串字面量开头
            if i + 1 < len(lines):
                nxt = lines[i + 1].lstrip()
                if nxt.startswith('r"') or nxt.startswith('"') or nxt.startswith("r'") or nxt.startswith("'"):
                    # 在当前行末尾（换行前）添加 " +"
                    if line.endswith("\n"):
                        lines[i] = line.rstrip("\n").rstrip() + " +\n"
                    else:
                        lines[i] = line.rstrip() + " +"
                    changed = True

    if changed:
        p.write_text("".join(lines), encoding="utf-8")
        print(f"[updated] {rel}")
    else:
        print(f"[no change] {rel}")

print("\nDone.")