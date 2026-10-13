from pathlib import Path
import os
import math
import numpy as np
import pandas as pd


# ============================================================
# 路径
# ============================================================

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)

OLD_RESULT = os.path.join(
    PROJECT_ROOT,
    r"analysis_exp3_vs_exp6\gt_iou_analysis\per_gt_one_to_one_exp3_exp6.csv"
)

EXP7_PRED = os.path.join(
    PROJECT_ROOT,
    r"runs\detect\runs\yolov8s_exp7_tiled_320\predictions.csv"
)

LABEL_DIR = os.path.join(
    PROJECT_ROOT,
    r"dataset\processed\v1_clean\valid\labels"
)

OUT_DIR = os.path.join(
    PROJECT_ROOT,
    r"analysis_exp3_vs_exp6_vs_exp7\gt_iou_analysis"
)

os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================
# 参数
# ============================================================

CRACKED_CLASS_ID = 1

IOU_THRESHOLD = 0.50

# Exp7 已经在生成 predictions.csv 时使用 conf=0.001
CONF_THRESHOLD = 0.001


# ============================================================
# IoU
# ============================================================

def box_iou(gt_box, pred_boxes):
    """
    gt_box:
        [x1, y1, x2, y2]

    pred_boxes:
        N x 4
    """

    if len(pred_boxes) == 0:
        return np.empty((0,), dtype=np.float32)

    gt = np.asarray(gt_box, dtype=np.float32)

    boxes = np.asarray(pred_boxes, dtype=np.float32)

    xx1 = np.maximum(gt[0], boxes[:, 0])
    yy1 = np.maximum(gt[1], boxes[:, 1])

    xx2 = np.minimum(gt[2], boxes[:, 2])
    yy2 = np.minimum(gt[3], boxes[:, 3])

    inter_w = np.maximum(0.0, xx2 - xx1)
    inter_h = np.maximum(0.0, yy2 - yy1)

    inter = inter_w * inter_h

    gt_area = max(
        0.0,
        gt[2] - gt[0]
    ) * max(
        0.0,
        gt[3] - gt[1]
    )

    pred_area = np.maximum(
        0.0,
        boxes[:, 2] - boxes[:, 0]
    ) * np.maximum(
        0.0,
        boxes[:, 3] - boxes[:, 1]
    )

    union = gt_area + pred_area - inter

    iou = np.zeros_like(inter)

    valid = union > 0

    iou[valid] = (
        inter[valid] /
        union[valid]
    )

    return iou


# ============================================================
# GT label读取
# ============================================================

def read_cracked_gts(label_path, image_width=640, image_height=640):

    if not os.path.exists(label_path):
        raise FileNotFoundError(
            f"找不到标签文件：{label_path}"
        )

    cracked = []

    with open(
        label_path,
        "r",
        encoding="utf-8"
    ) as f:

        for line_no, line in enumerate(f):

            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if len(parts) < 5:
                continue

            cls_id = int(float(parts[0]))

            if cls_id != CRACKED_CLASS_ID:
                continue

            cx = float(parts[1]) * image_width
            cy = float(parts[2]) * image_height

            w = float(parts[3]) * image_width
            h = float(parts[4]) * image_height

            x1 = cx - w / 2
            y1 = cy - h / 2

            x2 = cx + w / 2
            y2 = cy + h / 2

            cracked.append({
                "gt_order": len(cracked),
                "line_no": line_no,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "w": w,
                "h": h
            })

    return cracked


# ============================================================
# One-to-one matching
# ============================================================

def one_to_one_match(gt_boxes, pred_boxes):

    """
    对同一张图片做全局一对一匹配。

    规则：
    1. 计算所有 GT-预测框 IoU
    2. 将所有候选 pair 按 IoU 从大到小排序
    3. 一个 GT 和一个 prediction 最多只能匹配一次
    4. 最终 IoU >= 0.5 才算 hit
    """

    n_gt = len(gt_boxes)
    n_pred = len(pred_boxes)

    assigned_gt = set()
    assigned_pred = set()

    matches = {}

    if n_gt == 0 or n_pred == 0:
        return matches

    # 所有候选 pair
    pairs = []

    for gi, gt in enumerate(gt_boxes):

        gt_box = np.array([
            gt["x1"],
            gt["y1"],
            gt["x2"],
            gt["y2"]
        ], dtype=np.float32)

        pred_xyxy = np.array([
            [
                p["x1"],
                p["y1"],
                p["x2"],
                p["y2"]
            ]
            for p in pred_boxes
        ], dtype=np.float32)

        ious = box_iou(
            gt_box,
            pred_xyxy
        )

        for pi, iou in enumerate(ious):

            pairs.append(
                (
                    float(iou),
                    gi,
                    pi
                )
            )

    # IoU从高到低
    pairs.sort(
        key=lambda x: x[0],
        reverse=True
    )

    for iou, gi, pi in pairs:

        if gi in assigned_gt:
            continue

        if pi in assigned_pred:
            continue

        assigned_gt.add(gi)
        assigned_pred.add(pi)

        matches[gi] = {
            "pred_index": pi,
            "iou": iou
        }

    return matches


# ============================================================
# 图片名
# ============================================================

def image_stem_from_path(path):

    name = os.path.basename(path)

    return os.path.splitext(name)[0]


# ============================================================
# 主程序
# ============================================================

def main():

    print("=" * 80)
    print("Exp3 vs Exp6 vs Exp7：GT-level one-to-one comparison")
    print("=" * 80)

    print("\n读取旧的 Exp3/Exp6 GT 分析...")

    df = pd.read_csv(
        OLD_RESULT
    )

    print(
        f"旧结果 GT 数量：{len(df)}"
    )

    if len(df) != 1457:
        raise RuntimeError(
            f"预期 1457 个 GT，但实际是 {len(df)}"
        )

    print("\n读取 Exp7 predictions...")

    exp7 = pd.read_csv(
        EXP7_PRED
    )

    print(
        f"Exp7 predictions：{len(exp7)}"
    )

    # --------------------------------------------------------
    # 只保留 cracked
    # --------------------------------------------------------

    exp7 = exp7[
        (exp7["class_id"] == CRACKED_CLASS_ID)
        &
        (exp7["confidence"] >= CONF_THRESHOLD)
    ].copy()

    print(
        f"Exp7 cracked predictions：{len(exp7)}"
    )

    # --------------------------------------------------------
    # image basename
    # --------------------------------------------------------

    df["image_name"] = df["image"].apply(
        lambda x: os.path.basename(x)
    )

    exp7["image_name"] = exp7["image_name"].astype(str)

    # --------------------------------------------------------
    # 输出字段
    # --------------------------------------------------------

    df["exp7_best_iou"] = np.nan
    df["exp7_best_conf"] = np.nan
    df["exp7_candidate"] = False
    df["exp7_hit"] = False
    df["exp7_match_iou"] = np.nan
    df["exp7_match_conf"] = np.nan
    df["exp7_match_pred_index"] = np.nan

    # --------------------------------------------------------
    # 按图片处理
    # --------------------------------------------------------

    image_names = df["image_name"].unique()

    print(
        f"\n需要处理图片：{len(image_names)}"
    )

    total_gt = 0
    total_hit = 0

    for image_idx, image_name in enumerate(
        image_names,
        start=1
    ):

        # ====================================================
        # GT
        # ====================================================

        gt_rows = df[
            df["image_name"] == image_name
        ]

        image_path = gt_rows.iloc[0]["image"]

        label_name = (
            os.path.splitext(image_name)[0]
            + ".txt"
        )

        label_path = os.path.join(
            LABEL_DIR,
            label_name
        )

        gts = read_cracked_gts(
            label_path
        )

        # ====================================================
        # 校验 GT 数量
        # ====================================================

        if len(gts) != len(gt_rows):

            raise RuntimeError(
                "\nGT数量不一致！\n"
                f"图片：{image_name}\n"
                f"旧CSV：{len(gt_rows)}\n"
                f"label中cracked：{len(gts)}\n"
            )

        # ====================================================
        # 校验 GT 顺序 / 尺寸
        # ====================================================

        gt_rows_sorted = gt_rows.sort_values(
            "gt_index"
        )

        for _, row in gt_rows_sorted.iterrows():

            gi = int(row["gt_index"])

            gt = gts[gi]

            # 检查尺寸
            old_w = float(
                row["gt_w_px"]
            )

            old_h = float(
                row["gt_h_px"]
            )

            if (
                abs(old_w - gt["w"]) > 1.0
                or
                abs(old_h - gt["h"]) > 1.0
            ):
                raise RuntimeError(
                    "\nGT尺寸校验失败！\n"
                    f"图片：{image_name}\n"
                    f"gt_index：{gi}\n"
                    f"旧CSV：w={old_w}, h={old_h}\n"
                    f"重新读取：w={gt['w']}, h={gt['h']}\n"
                )

        # ====================================================
        # Exp7 prediction
        # ====================================================

        pred_rows = exp7[
            exp7["image_name"] == image_name
        ]

        pred_boxes = []

        for pred_index, (_, p) in enumerate(
            pred_rows.iterrows()
        ):

            pred_boxes.append({
                "x1": float(p["x1"]),
                "y1": float(p["y1"]),
                "x2": float(p["x2"]),
                "y2": float(p["y2"]),
                "conf": float(p["confidence"]),
                "pred_index": pred_index
            })

        # ====================================================
        # candidate + best IoU
        # ====================================================

        for _, row in gt_rows_sorted.iterrows():

            gi = int(
                row["gt_index"]
            )

            gt = gts[gi]

            gt_box = np.array([
                gt["x1"],
                gt["y1"],
                gt["x2"],
                gt["y2"]
            ], dtype=np.float32)

            if len(pred_boxes) > 0:

                pred_xyxy = np.array([
                    [
                        p["x1"],
                        p["y1"],
                        p["x2"],
                        p["y2"]
                    ]
                    for p in pred_boxes
                ], dtype=np.float32)

                ious = box_iou(
                    gt_box,
                    pred_xyxy
                )

                best_idx = int(
                    np.argmax(ious)
                )

                best_iou = float(
                    ious[best_idx]
                )

                best_conf = float(
                    pred_boxes[best_idx]["conf"]
                )

                candidate = True

            else:

                best_idx = None
                best_iou = 0.0
                best_conf = 0.0
                candidate = False

            mask = (
                df["image_name"].eq(image_name)
                &
                df["gt_index"].eq(gi)
            )

            df.loc[
                mask,
                "exp7_best_iou"
            ] = best_iou

            df.loc[
                mask,
                "exp7_best_conf"
            ] = best_conf

            df.loc[
                mask,
                "exp7_candidate"
            ] = candidate

        # ====================================================
        # one-to-one
        # ====================================================

        matches = one_to_one_match(
            gts,
            pred_boxes
        )

        # 写入 match
        for gi in range(len(gts)):

            mask = (
                df["image_name"].eq(image_name)
                &
                df["gt_index"].eq(gi)
            )

            if gi in matches:

                match = matches[gi]

                pi = match["pred_index"]
                iou = match["iou"]

                conf = pred_boxes[
                    pi
                ]["conf"]

                hit = (
                    iou >= IOU_THRESHOLD
                )

                df.loc[
                    mask,
                    "exp7_match_iou"
                ] = iou

                df.loc[
                    mask,
                    "exp7_match_conf"
                ] = conf

                df.loc[
                    mask,
                    "exp7_match_pred_index"
                ] = pi

                df.loc[
                    mask,
                    "exp7_hit"
                ] = hit

                if hit:
                    total_hit += 1

            total_gt += 1

        if (
            image_idx % 100 == 0
            or
            image_idx == len(image_names)
        ):
            print(
                f"[{image_idx}/{len(image_names)}] "
                f"GT={total_gt} "
                f"hits={total_hit}"
            )

    # ========================================================
    # 生成 group
    # ========================================================

    def classify_group(row):

        e3 = bool(row["exp3_hit"])
        e6 = bool(row["exp6_hit"])
        e7 = bool(row["exp7_hit"])

        if e3 and e6 and e7:
            return "all_found"

        if (not e3) and e6 and e7:
            return "exp6_exp7_recovered"

        if e3 and (not e6) and e7:
            return "exp3_exp7_recovered"

        if e3 and e6 and (not e7):
            return "exp7_lost"

        if (not e3) and (not e6) and e7:
            return "exp7_unique_recovery"

        if e3 and (not e6) and (not e7):
            return "exp3_only"

        if (not e3) and e6 and (not e7):
            return "exp6_only"

        return "missed_by_all"

    df["three_way_group"] = df.apply(
        classify_group,
        axis=1
    )

    # ========================================================
    # 统计
    # ========================================================

    size_order = [
        "<0.1%",
        "0.1%-0.5%",
        "0.5%-2%",
        "2%-5%",
        ">=5%"
    ]

    summary_rows = []

    for size_bin in size_order:

        sub = df[
            df["size_bin"] == size_bin
        ]

        n = len(sub)

        if n == 0:
            continue

        exp3_recall = (
            sub["exp3_hit"].mean()
            * 100
        )

        exp6_recall = (
            sub["exp6_hit"].mean()
            * 100
        )

        exp7_recall = (
            sub["exp7_hit"].mean()
            * 100
        )

        summary_rows.append({
            "size_bin": size_bin,
            "n_gt": n,

            "exp3_hit": int(
                sub["exp3_hit"].sum()
            ),

            "exp6_hit": int(
                sub["exp6_hit"].sum()
            ),

            "exp7_hit": int(
                sub["exp7_hit"].sum()
            ),

            "exp3_recall_percent": exp3_recall,
            "exp6_recall_percent": exp6_recall,
            "exp7_recall_percent": exp7_recall,

            "exp7_minus_exp3_pp":
                exp7_recall - exp3_recall,

            "exp7_minus_exp6_pp":
                exp7_recall - exp6_recall
        })

    summary = pd.DataFrame(
        summary_rows
    )

    # overall
    overall = pd.DataFrame([{
        "size_bin": "OVERALL",
        "n_gt": len(df),

        "exp3_hit": int(
            df["exp3_hit"].sum()
        ),

        "exp6_hit": int(
            df["exp6_hit"].sum()
        ),

        "exp7_hit": int(
            df["exp7_hit"].sum()
        ),

        "exp3_recall_percent":
            df["exp3_hit"].mean() * 100,

        "exp6_recall_percent":
            df["exp6_hit"].mean() * 100,

        "exp7_recall_percent":
            df["exp7_hit"].mean() * 100,

        "exp7_minus_exp3_pp":
            df["exp7_hit"].mean() * 100
            - df["exp3_hit"].mean() * 100,

        "exp7_minus_exp6_pp":
            df["exp7_hit"].mean() * 100
            - df["exp6_hit"].mean() * 100
    }])

    summary_final = pd.concat(
        [overall, summary],
        ignore_index=True
    )

    # ========================================================
    # McNemar
    # ========================================================

    def mcnemar_table(a, b):

        a = a.astype(bool)
        b = b.astype(bool)

        both_hit = int(
            ((a == True) & (b == True)).sum()
        )

        a_only = int(
            ((a == True) & (b == False)).sum()
        )

        b_only = int(
            ((a == False) & (b == True)).sum()
        )

        both_miss = int(
            ((a == False) & (b == False)).sum()
        )

        return (
            both_hit,
            a_only,
            b_only,
            both_miss
        )

    # 使用 exact binomial test 手动计算双侧 p
    def exact_mcnemar_p(n01, n10):

        n = n01 + n10

        if n == 0:
            return 1.0

        k = min(
            n01,
            n10
        )

        prob = 0.0

        for i in range(0, k + 1):

            prob += (
                math.comb(n, i)
                * (0.5 ** n)
            )

        p = min(
            1.0,
            2.0 * prob
        )

        return p

    mcnemar_rows = []

    for size_bin in ["OVERALL"] + size_order:

        if size_bin == "OVERALL":
            sub = df
        else:
            sub = df[
                df["size_bin"] == size_bin
            ]

        if len(sub) == 0:
            continue

        # Exp3 vs Exp7
        both, exp3_only, exp7_only, neither = \
            mcnemar_table(
                sub["exp3_hit"],
                sub["exp7_hit"]
            )

        p_37 = exact_mcnemar_p(
            exp7_only,
            exp3_only
        )

        # Exp6 vs Exp7
        both_67, exp6_only, exp7_only_67, neither_67 = \
            mcnemar_table(
                sub["exp6_hit"],
                sub["exp7_hit"]
            )

        p_67 = exact_mcnemar_p(
            exp7_only_67,
            exp6_only
        )

        mcnemar_rows.append({
            "size_bin": size_bin,

            "exp3_vs_exp7_both_hit": both,
            "exp3_only": exp3_only,
            "exp7_only": exp7_only,
            "neither": neither,
            "exp3_vs_exp7_p": p_37,

            "exp6_vs_exp7_both_hit": both_67,
            "exp6_only": exp6_only,
            "exp7_only_vs_exp6": exp7_only_67,
            "neither_vs_exp6": neither_67,
            "exp6_vs_exp7_p": p_67
        })

    mcnemar = pd.DataFrame(
        mcnemar_rows
    )

    # ========================================================
    # Recover / lost
    # ========================================================

    recovered_exp7_vs_exp3 = df[
        (df["exp3_hit"] == False)
        &
        (df["exp7_hit"] == True)
    ].copy()

    lost_exp7_vs_exp3 = df[
        (df["exp3_hit"] == True)
        &
        (df["exp7_hit"] == False)
    ].copy()

    recovered_exp7_vs_exp6 = df[
        (df["exp6_hit"] == False)
        &
        (df["exp7_hit"] == True)
    ].copy()

    lost_exp7_vs_exp6 = df[
        (df["exp6_hit"] == True)
        &
        (df["exp7_hit"] == False)
    ].copy()

    # ========================================================
    # 保存
    # ========================================================

    per_gt_path = os.path.join(
        OUT_DIR,
        "per_gt_one_to_one_exp3_exp6_exp7.csv"
    )

    summary_path = os.path.join(
        OUT_DIR,
        "recall_by_gt_size_one_to_one.csv"
    )

    mcnemar_path = os.path.join(
        OUT_DIR,
        "mcnemar_by_size.csv"
    )

    recovered_37_path = os.path.join(
        OUT_DIR,
        "recovered_exp7_vs_exp3.csv"
    )

    lost_37_path = os.path.join(
        OUT_DIR,
        "lost_exp7_vs_exp3.csv"
    )

    recovered_67_path = os.path.join(
        OUT_DIR,
        "recovered_exp7_vs_exp6.csv"
    )

    lost_67_path = os.path.join(
        OUT_DIR,
        "lost_exp7_vs_exp6.csv"
    )

    group_path = os.path.join(
        OUT_DIR,
        "three_way_group_summary.csv"
    )

    df.to_csv(
        per_gt_path,
        index=False,
        encoding="utf-8-sig"
    )

    summary_final.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    mcnemar.to_csv(
        mcnemar_path,
        index=False,
        encoding="utf-8-sig"
    )

    recovered_exp7_vs_exp3.to_csv(
        recovered_37_path,
        index=False,
        encoding="utf-8-sig"
    )

    lost_exp7_vs_exp3.to_csv(
        lost_37_path,
        index=False,
        encoding="utf-8-sig"
    )

    recovered_exp7_vs_exp6.to_csv(
        recovered_67_path,
        index=False,
        encoding="utf-8-sig"
    )

    lost_exp7_vs_exp6.to_csv(
        lost_67_path,
        index=False,
        encoding="utf-8-sig"
    )

    group_summary = (
        df["three_way_group"]
        .value_counts()
        .rename_axis("three_way_group")
        .reset_index(name="count")
    )

    group_summary.to_csv(
        group_path,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 终端打印
    # ========================================================

    print("\n")
    print("=" * 80)
    print("Exp3 vs Exp6 vs Exp7 结果")
    print("=" * 80)

    print(
        f"\nGT总数：{len(df)}"
    )

    print(
        f"Exp3 Recall："
        f"{df['exp3_hit'].mean() * 100:.2f}%"
    )

    print(
        f"Exp6 Recall："
        f"{df['exp6_hit'].mean() * 100:.2f}%"
    )

    print(
        f"Exp7 Recall："
        f"{df['exp7_hit'].mean() * 100:.2f}%"
    )

    print(
        f"Exp7 - Exp3："
        f"{df['exp7_hit'].mean() * 100 - df['exp3_hit'].mean() * 100:+.2f} pp"
    )

    print(
        f"Exp7 - Exp6："
        f"{df['exp7_hit'].mean() * 100 - df['exp6_hit'].mean() * 100:+.2f} pp"
    )

    print("\n尺寸分组：")
    print(
        summary_final.to_string(
            index=False
        )
    )

    print("\nMcNemar：")
    print(
        mcnemar.to_string(
            index=False
        )
    )

    print("\n三模型组合：")
    print(
        group_summary.to_string(
            index=False
        )
    )

    print("\n输出目录：")
    print(OUT_DIR)

    print("\n已生成：")
    print(per_gt_path)
    print(summary_path)
    print(mcnemar_path)
    print(recovered_37_path)
    print(lost_37_path)
    print(recovered_67_path)
    print(lost_67_path)
    print(group_path)

    print("\n完成。")


if __name__ == "__main__":
    main()