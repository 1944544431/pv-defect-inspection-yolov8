# Exp3 vs Exp10 Test paired cracked analysis

本脚本用于比较 Exp3 与 Exp10 在同一独立 Test 集上的 cracked GT-level 命中情况。

- Test: v1_clean/test
- IoU >= 0.50 算命中
- prediction conf=0.001，仅用于取得候选
- 两个模型均为 640 full-image
- 输出：both / recovered by Exp10 / lost by Exp10 / missed by both
- 按 GT 面积分段统计
- Exact McNemar paired test

脚本建议保存为 `compare_exp3_exp10_test.py`.
