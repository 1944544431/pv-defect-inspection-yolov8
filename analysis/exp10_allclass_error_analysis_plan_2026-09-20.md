# Exp3 vs Exp10 — Full-class FP/FN analysis plan (2026-09-20)

Purpose: identify which classes and error types explain the overall Precision drop in Exp10 while cracked recall improves.

Protocol:
- Same independent Test set: v1_clean/test, 921 images
- Classes: bird_drop, cracked, dusty, panel
- IoU >= 0.50
- Primary operating point: conf=0.25 for deployment-like error analysis
- Secondary candidate diagnostic: conf=0.001 to check whether candidate generation changed
- Class-aware one-to-one matching for TP/FP/FN
- Also record class-confusion candidates where a prediction overlaps a GT of another class at IoU >= 0.50

The analysis is diagnostic and should not replace official Ultralytics mAP metrics.

Next: run compare_exp3_exp10_allclass.py and inspect:
- per-class TP/FP/FN/precision/recall
- delta FP/FN
- cross-class overlaps/confusions
- image-level error counts
