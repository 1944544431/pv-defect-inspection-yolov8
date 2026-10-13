import json
from pathlib import Path

ROOT = Path.cwd()

FILES = [
    "results/analysis_exp10_hardcase_cooccurrence/predictions_cache.json",
    "results/analysis_hardcase_exp10/summary.json",
]

OLD_WIN = r"D:\Other\pv-defect-inspection-yolov8" + "\\"
OLD_POSIX = "D:/Other/pv-defect-inspection-yolov8/"

def clean(obj):
    if isinstance(obj, str):
        return obj.replace(OLD_WIN, "").replace(OLD_POSIX, "")
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(x) for x in obj]
    return obj

for rel in FILES:
    p = ROOT / rel
    if not p.exists():
        print(f"[skip] {rel}")
        continue
    data = json.loads(p.read_text(encoding="utf-8"))
    data = clean(data)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[updated] {rel}")

print("Done.")