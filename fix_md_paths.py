from pathlib import Path

ROOT = Path.cwd()
OLD = r"D:\Other\pv-defect-inspection-yolov8" + "\\"

TARGET_FILES = [
    "analysis/exp10_test_result_2026-09-20.md",
    "analysis/exp10_training_plan_2026-09-20.md",
    "analysis/final_model_inference_2026-09-17.md",
]

updated = 0
for rel in TARGET_FILES:
    p = ROOT / rel
    if not p.exists():
        print(f"[skip] not found: {rel}")
        continue
    text = p.read_text(encoding="utf-8")
    new = text.replace(OLD, "")
    if new != text:
        p.write_text(new, encoding="utf-8")
        updated += 1
        print(f"[updated] {rel}")

print(f"\nDone. Updated {updated}/{len(TARGET_FILES)} files.")