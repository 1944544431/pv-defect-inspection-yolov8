from pathlib import Path
import os
import math
import numpy as np
import pandas as pd


PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)

BASE_CSV = os.path.join(
    PROJECT_ROOT,
    r"analysis_exp3_vs_exp6_vs_exp7\gt_iou_analysis\per_gt_one_to_one_exp3_exp6_exp7.csv"
)

EXP8_PRED = os.path.join(
    PROJECT_ROOT,
    r"runs\detect\runs\yolov8s_exp8_hybrid\predictions.csv"
)

LABEL_DIR = os.path.join(
    PROJECT_ROOT,
    r"dataset\processed\v1_clean\valid\labels"
)

OUT_DIR = os.path.join(
    PROJECT_ROOT,
    r"analysis_exp3_vs_exp6_vs_exp7_vs_exp8\gt_iou_analysis"
)

os.makedirs(OUT_DIR, exist_ok=True)

CRACKED_CLASS_ID = 1
IOU_THRESHOLD = 0.50
CONF_THRESHOLD = 0.001


# ============================================================
# IoU
# ============================================================

def box_iou(gt_box, pred_boxes):

    if len(pred_boxes) == 0:
        return np.empty((0,), dtype=np.float32)

    gt = np.asarray(
        gt_box,
        dtype=np.float32
    )

    boxes = np.asarray(
        pred_boxes,
        dtype=np.float32
    )

    xx1 = np.maximum(
        gt[0],
        boxes[:, 0]
    )

    yy1 = np.maximum(
        gt[1],
        boxes[:, 1]
    )

    xx2 = np.minimum(
        gt[2],
        boxes[:, 2]
    )

    yy2 = np.minimum(
        gt[3],
        boxes[:, 3]
    )

    inter_w = np.maximum(
        0,
        xx2 - xx1
    )

    inter_h = np.maximum(
        0,
        yy2 - yy1
    )

    inter = inter_w * inter_h

    gt_area = (
        max(0, gt[2] - gt[0])
        *
        max(0, gt[3] - gt[1])
    )

    pred_area = (
        np.maximum(
            0,
            boxes[:, 2] - boxes[:, 0]
        )
        *
        np.maximum(
            0,
            boxes[:, 3] - boxes[:, 1]
        )
    )

    union = (
        gt_area
        +
        pred_area
        -
        inter
    )

    iou = np.zeros_like(
        inter
    )

    valid = union > 0

    iou[valid] = (
        inter[valid]
        /
        union[valid]
    )

    return iou


# ============================================================
# GT labels
# ============================================================

def read_cracked_gts(
    label_path,
    image_width=640,
    image_height=640
):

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

            cls_id = int(
                float(parts[0])
            )

            if cls_id != CRACKED_CLASS_ID:
                continue

            cx = (
                float(parts[1])
                * image_width
            )

            cy = (
                float(parts[2])
                * image_height
            )

            w = (
                float(parts[3])
                * image_width
            )

            h = (
                float(parts[4])
                * image_height
            )

            x1 = cx - w / 2
            y1 = cy - h / 2

            x2 = cx + w / 2
            y2 = cy + h / 2

            cracked.append({
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "w": w,
                "h": h,
                "line_no": line_no
            })

    return cracked


# ============================================================
# One-to-one matching
# ============================================================

def one_to_one_match(
    gt_boxes,
    pred_boxes
):

    if not gt_boxes or not pred_boxes:
        return {}

    pairs = []

    pred_array = np.array([
        [
            p["x1"],
            p["y1"],
            p["x2"],
            p["y2"]
        ]
        for p in pred_boxes
    ], dtype=np.float32)

    for gi, gt in enumerate(
        gt_boxes
    ):

        gt_box = [
            gt["x1"],
            gt["y1"],
            gt["x2"],
            gt["y2"]
        ]

        ious = box_iou(
            gt_box,
            pred_array
        )

        for pi, iou in enumerate(
            ious
        ):

            pairs.append(
                (
                    float(iou),
                    gi,
                    pi
                )
            )

    pairs.sort(
        key=lambda x: x[0],
        reverse=True
    )

    used_gt = set()
    used_pred = set()

    matches = {}

    for iou, gi, pi in pairs:

        if gi in used_gt:
            continue

        if pi in used_pred:
            continue

        used_gt.add(gi)
        used_pred.add(pi)

        matches[gi] = {
            "pred_index": pi,
            "iou": iou
        }

    return matches


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 80)
    print("Exp3 vs Exp6 vs Exp7 vs Exp8")
    print("GT-level one-to-one comparison")
    print("=" * 80)

    # --------------------------------------------------------
    # base
    # --------------------------------------------------------

    df = pd.read_csv(
        BASE_CSV
    )

    print(
        "\n旧 GT 数量:",
        len(df)
    )

    if len(df) != 1457:
        raise RuntimeError(
            "GT数量不是1457"
        )

    # --------------------------------------------------------
    # Exp8 predictions
    # --------------------------------------------------------

    exp8 = pd.read_csv(
        EXP8_PRED
    )

    print(
        "Exp8 predictions:",
        len(exp8)
    )

    exp8 = exp8[
        (exp8["class_id"] == CRACKED_CLASS_ID)
        &
        (exp8["conf"] >= CONF_THRESHOLD)
    ].copy()

    print(
        "Exp8 cracked predictions:",
        len(exp8)
    )

    exp8["image_name"] = (
        exp8["image"]
        .apply(os.path.basename)
    )

    df["image_name"] = (
        df["image"]
        .apply(os.path.basename)
    )

    # --------------------------------------------------------
    # 新字段
    # --------------------------------------------------------

    df["exp8_best_iou"] = 0.0
    df["exp8_best_conf"] = 0.0
    df["exp8_candidate"] = False
    df["exp8_hit"] = False
    df["exp8_match_iou"] = 0.0
    df["exp8_match_conf"] = 0.0
    df["exp8_match_source"] = ""

    image_names = df[
        "image_name"
    ].unique()

    total_hit = 0

    # --------------------------------------------------------
    # 每张图
    # --------------------------------------------------------

    for image_idx, image_name in enumerate(
        image_names,
        start=1
    ):

        gt_rows = df[
            df["image_name"]
            == image_name
        ].sort_values(
            "gt_index"
        )

        label_path = os.path.join(
            LABEL_DIR,
            os.path.splitext(
                image_name
            )[0] + ".txt"
        )

        gts = read_cracked_gts(
            label_path
        )

        if len(gts) != len(gt_rows):
            raise RuntimeError(
                f"GT数量不一致：{image_name}"
            )

        pred_rows = exp8[
            exp8["image_name"]
            == image_name
        ]

        pred_boxes = []

        for _, p in pred_rows.iterrows():

            pred_boxes.append({
                "x1": float(p["x1"]),
                "y1": float(p["y1"]),
                "x2": float(p["x2"]),
                "y2": float(p["y2"]),
                "conf": float(
                    p["conf"]
                ),
                "source": str(
                    p["source"]
                )
            })

        # ----------------------------------------------------
        # best IoU
        # ----------------------------------------------------

        for _, row in gt_rows.iterrows():

            gi = int(
                row["gt_index"]
            )

            gt = gts[gi]

            gt_box = [
                gt["x1"],
                gt["y1"],
                gt["x2"],
                gt["y2"]
            ]

            if pred_boxes:

                pred_array = np.array([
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
                    pred_array
                )

                best_idx = int(
                    np.argmax(ious)
                )

                best_iou = float(
                    ious[best_idx]
                )

                best_conf = float(
                    pred_boxes[
                        best_idx
                    ]["conf"]
                )

                candidate = True

            else:

                best_iou = 0.0
                best_conf = 0.0
                candidate = False

            mask = (
                df["image_name"].eq(
                    image_name
                )
                &
                df["gt_index"].eq(
                    gi
                )
            )

            df.loc[
                mask,
                "exp8_best_iou"
            ] = best_iou

            df.loc[
                mask,
                "exp8_best_conf"
            ] = best_conf

            df.loc[
                mask,
                "exp8_candidate"
            ] = candidate

        # ----------------------------------------------------
        # one-to-one
        # ----------------------------------------------------

        matches = one_to_one_match(
            gts,
            pred_boxes
        )

        for gi in range(
            len(gts)
        ):

            mask = (
                df["image_name"].eq(
                    image_name
                )
                &
                df["gt_index"].eq(
                    gi
                )
            )

            if gi not in matches:
                continue

            match = matches[gi]

            pi = match[
                "pred_index"
            ]

            iou = match[
                "iou"
            ]

            conf = pred_boxes[
                pi
            ]["conf"]

            source = pred_boxes[
                pi
            ]["source"]

            hit = (
                iou >= IOU_THRESHOLD
            )

            df.loc[
                mask,
                "exp8_match_iou"
            ] = iou

            df.loc[
                mask,
                "exp8_match_conf"
            ] = conf

            df.loc[
                mask,
                "exp8_match_source"
            ] = source

            df.loc[
                mask,
                "exp8_hit"
            ] = hit

            if hit:
                total_hit += 1

        if (
            image_idx % 100 == 0
            or
            image_idx == len(
                image_names
            )
        ):

            print(
                f"[{image_idx}/{len(image_names)}] "
                f"GT={len(df)} "
                f"Exp8 hits={total_hit}"
            )

    # ========================================================
    # 结果
    # ========================================================

    size_order = [
        "<0.1%",
        "0.1%-0.5%",
        "0.5%-2%",
        "2%-5%",
        ">=5%"
    ]

    rows = []

    for size_bin in size_order:

        sub = df[
            df["size_bin"]
            == size_bin
        ]

        if len(sub) == 0:
            continue

        e3 = sub[
            "exp3_hit"
        ].mean() * 100

        e6 = sub[
            "exp6_hit"
        ].mean() * 100

        e7 = sub[
            "exp7_hit"
        ].mean() * 100

        e8 = sub[
            "exp8_hit"
        ].mean() * 100

        rows.append({
            "size_bin": size_bin,
            "n_gt": len(sub),

            "exp3_recall":
                e3,

            "exp6_recall":
                e6,

            "exp7_recall":
                e7,

            "exp8_recall":
                e8,

            "exp8_minus_exp3_pp":
                e8 - e3,

            "exp8_minus_exp6_pp":
                e8 - e6,

            "exp8_minus_exp7_pp":
                e8 - e7
        })

    # overall
    overall = pd.DataFrame([{
        "size_bin": "OVERALL",
        "n_gt": len(df),

        "exp3_recall":
            df["exp3_hit"].mean() * 100,

        "exp6_recall":
            df["exp6_hit"].mean() * 100,

        "exp7_recall":
            df["exp7_hit"].mean() * 100,

        "exp8_recall":
            df["exp8_hit"].mean() * 100,

        "exp8_minus_exp3_pp":
            df["exp8_hit"].mean() * 100
            -
            df["exp3_hit"].mean() * 100,

        "exp8_minus_exp6_pp":
            df["exp8_hit"].mean() * 100
            -
            df["exp6_hit"].mean() * 100,

        "exp8_minus_exp7_pp":
            df["exp8_hit"].mean() * 100
            -
            df["exp7_hit"].mean() * 100
    }])

    summary = pd.concat(
        [
            overall,
            pd.DataFrame(rows)
        ],
        ignore_index=True
    )

    # ========================================================
    # source分析
    # ========================================================

    source_hit = df[
        df["exp8_hit"]
    ][
        "exp8_match_source"
    ].value_counts()

    print("\nExp8 命中来源：")
    print(
        source_hit.to_string()
    )

    # ========================================================
    # 三/四模型组合
    # ========================================================

    def group(row):

        e3 = bool(row["exp3_hit"])
        e6 = bool(row["exp6_hit"])
        e7 = bool(row["exp7_hit"])
        e8 = bool(row["exp8_hit"])

        return (
            f"{int(e3)}{int(e6)}"
            f"{int(e7)}{int(e8)}"
        )

    df["four_way_pattern"] = df.apply(
        group,
        axis=1
    )

    patterns = (
        df[
            "four_way_pattern"
        ]
        .value_counts()
        .rename_axis(
            "pattern"
        )
        .reset_index(
            name="count"
        )
    )

    # ========================================================
    # 保存
    # ========================================================

    per_gt = os.path.join(
        OUT_DIR,
        "per_gt_exp3_exp6_exp7_exp8.csv"
    )

    summary_path = os.path.join(
        OUT_DIR,
        "recall_by_size.csv"
    )

    source_path = os.path.join(
        OUT_DIR,
        "exp8_hit_source.csv"
    )

    patterns_path = os.path.join(
        OUT_DIR,
        "four_model_patterns.csv"
    )

    df.to_csv(
        per_gt,
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    source_hit.rename(
        "count"
    ).to_csv(
        source_path,
        encoding="utf-8-sig"
    )

    patterns.to_csv(
        patterns_path,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 打印
    # ========================================================

    print("\n" + "=" * 80)
    print("最终结果")
    print("=" * 80)

    print(
        summary.to_string(
            index=False
        )
    )

    print("\n四模型命中模式：")
    print(
        patterns.to_string(
            index=False
        )
    )

    print("\n输出目录：")
    print(OUT_DIR)

    print("\n完成。")


if __name__ == "__main__":
    main()