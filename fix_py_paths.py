from pathlib import Path

ROOT = Path.cwd()
OLD = r'D:\Other\pv-defect-inspection-yolov8'

TARGET_DIRS = ['experiments', 'analysis', 'scripts']

# 扫描
targets = []
for d in TARGET_DIRS:
    p = ROOT / d
    if not p.exists():
        continue
    for f in p.rglob('*.py'):
        if OLD in f.read_text(encoding='utf-8', errors='ignore'):
            targets.append(f)

print(f"Found {len(targets)} files with hardcoded path.\n")

# 替换
updated = 0
for f in targets:
    text = f.read_text(encoding='utf-8')
    new = text.replace(
        f'Path(r"{OLD}")',
        'Path(__file__).resolve().parent.parent'
    )
    if new != text:
        f.write_text(new, encoding='utf-8')
        updated += 1
        print(f"[updated] {f.relative_to(ROOT)}")
    else:
        print(f"[skipped] {f.relative_to(ROOT)} — format not matched")

print(f"\nDone. Updated {updated}/{len(targets)} files.")