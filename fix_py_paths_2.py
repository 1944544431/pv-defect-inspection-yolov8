from pathlib import Path

ROOT = Path.cwd()
OLD = r'r"D:\Other\pv-defect-inspection-yolov8"'

TARGET_DIRS = ['experiments', 'analysis', 'scripts']

targets = []
for d in TARGET_DIRS:
    p = ROOT / d
    if not p.exists():
        continue
    for f in p.rglob('*.py'):
        if OLD in f.read_text(encoding='utf-8', errors='ignore'):
            targets.append(f)

print(f"Found {len(targets)} files still containing the old pattern.\n")

updated = 0
for f in targets:
    text = f.read_text(encoding='utf-8')
    new = text.replace(OLD, 'str(Path(__file__).resolve().parent.parent)')
    if new != text:
        f.write_text(new, encoding='utf-8')
        updated += 1
        print(f"[updated] {f.relative_to(ROOT)}")

print(f"\nDone. Updated {updated}/{len(targets)} files.")