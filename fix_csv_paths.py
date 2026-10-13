from pathlib import Path

ROOT = Path.cwd()

TARGET_FILES = [
    "analysis_exp10_final_visualization/final_visualization_summary.csv",
    "analysis_exp10_hardcase_visualization/visualization_summary.csv",
    "analysis_exp3_vs_exp6/comparison.csv",
    "analysis_exp3_vs_exp6/gt_iou_analysis/lost_GT_one_to_one.csv",
    "analysis_exp3_vs_exp6/gt_iou_analysis/missed_GT_one_to_one.csv",
    "analysis_exp3_vs_exp6/gt_iou_analysis/per_gt_one_to_one_exp3_exp6.csv",
    "analysis_exp3_vs_exp6/gt_iou_analysis/per_gt_true_exp3_exp6.csv",
    "analysis_exp3_vs_exp6/gt_iou_analysis/recovered_GT_one_to_one.csv",
    "analysis_exp3_vs_exp6/size_analysis/gt_size_per_object.csv",
    "analysis_exp3_vs_exp6_vs_exp7/gt_iou_analysis/lost_exp7_vs_exp3.csv",
    "analysis_exp3_vs_exp6_vs_exp7/gt_iou_analysis/lost_exp7_vs_exp6.csv",
    "analysis_exp3_vs_exp6_vs_exp7/gt_iou_analysis/per_gt_one_to_one_exp3_exp6_exp7.csv",
    "analysis_exp3_vs_exp6_vs_exp7/gt_iou_analysis/recovered_exp7_vs_exp3.csv",
    "analysis_exp3_vs_exp6_vs_exp7/gt_iou_analysis/recovered_exp7_vs_exp6.csv",
    "analysis_exp3_vs_exp6_vs_exp7_vs_exp8/gt_iou_analysis/per_gt_exp3_exp6_exp7_exp8.csv",
]

OLD_PATTERNS = [
    r"D:\Other\pv-defect-inspection-yolov8" + "\\",
    r"D:\Other\pv-defect-inspection-yolov8" + "/",
    "D:/Other/pv-defect-inspection-yolov8/",
    "D://Other//pv-defect-inspection-yolov8//",
]

updated = 0
for rel in TARGET_FILES:
    p = ROOT / rel
    if not p.exists():
        print(f"[skip] not found: {rel}")
        continue
    text = p.read_text(encoding="utf-8-sig")
    new = text
    for old in OLD_PATTERNS:
        new = new.replace(old, "")
    if new != text:
        p.write_text(new, encoding="utf-8-sig")
        print(f"[updated] {rel}")
        updated += 1
    else:
        print(f"[clean]   {rel}")

print(f"\nDone. Updated {updated} files.")