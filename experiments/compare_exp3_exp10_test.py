from pathlib import Path
import math
import csv

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from _imageio import imread_unicode


ROOT = Path(__file__).resolve().parent.parent

TEST_IMAGES = (
    ROOT
    / r"dataset\processed\v1_clean\test\images"
)

TEST_LABELS = (
    ROOT
    / r"dataset\processed\v1_clean\test\labels"
)

EXP3_MODEL = (
    ROOT
    / r"runs\detect\runs\yolov8s_exp3_capacity-2"
    / "weights"
    / "best.pt"
)

EXP10_MODEL = (
    ROOT
    / r"runs\detect\runs\yolov8s_exp10_hard5"
    / "weights"
    / "best.pt"
)

OUT_DIR = ROOT / "analysis_exp3_vs_exp10_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IOU_THRESHOLD = 0.50
PRED_CONF = 0.001
IMGSZ = 640
DEVICE = 0


VALID_EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


SIZE_ORDER = [
    "<0.1%",
    "0.1%-0.5%",
    "0.5%-2%",
    "2%-5%",
    ">=5%",
]


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)

    inter = iw * ih

    area_a = (
        max(0.0, ax2 - ax1)
        * max(0.0, ay2 - ay1)
    )

    area_b = (
        max(0.0, bx2 - bx1)
        * max(0.0, by2 - by1)
    )

    union = area_a + area_b - inter

    if union <= 0:
        return 0.0

    return inter / union


def size_bin(area_fraction):
    if area_fraction < 0.001:
        return "<0.1%"
    elif area_fraction < 0.005:
        return "0.1%-0.5%"
    elif area_fraction < 0.02:
        return "0.5%-2%"
    elif area_fraction < 0.05:
        return "2%-5%"
    else:
        return ">=5%"


def read_gt(image_path):
    label_path = TEST_LABELS / f"{image_path.stem}.txt"

    img = imread_unicode(image_path)

    if img is None:
        raise RuntimeError(
            f"无法读取图片：{image_path}"
        )

    h, w = img.shape[:2]

    boxes = []

    if not label_path.exists():
        return boxes, w, h

    with label_path.open(
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:
            p = line.strip().split()

            if len(p) < 5:
                continue

            cls = int(float(p[0]))

            # cracked = class 1
            if cls != 1:
                continue

            cx, cy, bw, bh = map(
                float,
                p[1:5]
            )

            x1 = (cx - bw / 2) * w
            y1 = (cy - bh / 2) * h
            x2 = (cx + bw / 2) * w
            y2 = (cy + bh / 2) * h

            boxes.append(
                [x1, y1, x2, y2]
            )

    return boxes, w, h


def predict_cracked(model, image):
    result = model.predict(
        source=image,
        imgsz=IMGSZ,
        conf=PRED_CONF,
        iou=0.7,
        device=DEVICE,
        max_det=300,
        verbose=False,
        save=False,
    )[0]

    preds = []

    if (
        result.boxes is None
        or len(result.boxes) == 0
    ):
        return preds

    boxes = (
        result.boxes.xyxy
        .detach()
        .cpu()
        .numpy()
    )

    confs = (
        result.boxes.conf
        .detach()
        .cpu()
        .numpy()
    )

    classes = (
        result.boxes.cls
        .detach()
        .cpu()
        .numpy()
        .astype(int)
    )

    for box, conf, cls in zip(
        boxes,
        confs,
        classes,
    ):

        if cls != 1:
            continue

        preds.append(
            {
                "box": [
                    float(v)
                    for v in box
                ],
                "conf": float(conf),
            }
        )

    return preds


def match_gt(gt_boxes, predictions):
    """
    GT 与 prediction 一对一匹配。
    IoU >= 0.5 -> hit
    """

    if not gt_boxes:

        return []

    if not predictions:

        return [
            {
                "hit": False,
                "iou": 0.0,
                "conf": 0.0,
            }
            for _ in gt_boxes
        ]

    pairs = []

    for gi, gt in enumerate(gt_boxes):

        for pi, pred in enumerate(
            predictions
        ):

            iou = box_iou(
                gt,
                pred["box"]
            )

            if iou > 0:

                pairs.append(
                    (
                        iou,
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

    results = [
        {
            "hit": False,
            "iou": 0.0,
            "conf": 0.0,
        }
        for _ in gt_boxes
    ]

    for iou, gi, pi in pairs:

        if gi in used_gt:
            continue

        if pi in used_pred:
            continue

        if iou < IOU_THRESHOLD:
            continue

        used_gt.add(gi)
        used_pred.add(pi)

        results[gi] = {
            "hit": True,
            "iou": float(iou),
            "conf": float(
                predictions[pi]["conf"]
            ),
        }

    # 对 miss GT，额外记录最高 IoU 候选
    for gi, gt in enumerate(
        gt_boxes
    ):

        if results[gi]["hit"]:
            continue

        best_iou = 0.0
        best_conf = 0.0

        for pred in predictions:

            iou = box_iou(
                gt,
                pred["box"]
            )

            if iou > best_iou:

                best_iou = iou
                best_conf = (
                    pred["conf"]
                )

        results[gi]["iou"] = (
            best_iou
        )

        results[gi]["conf"] = (
            best_conf
        )

    return results


def exact_mcnemar(a_only, b_only):

    n = a_only + b_only

    if n == 0:
        return 1.0

    k = min(
        a_only,
        b_only
    )

    p = 0.0

    for i in range(k + 1):

        p += (
            math.comb(n, i)
            * (0.5 ** n)
        )

    p *= 2.0

    return min(
        1.0,
        p
    )


def main():

    print("=" * 80)
    print("Exp3 vs Exp10 Test：Cracked 配对分析")
    print("=" * 80)

    for p in [
        TEST_IMAGES,
        TEST_LABELS,
        EXP3_MODEL,
        EXP10_MODEL,
    ]:

        if not p.exists():
            raise FileNotFoundError(
                f"找不到：{p}"
            )

    image_files = sorted(
        p
        for p in TEST_IMAGES.iterdir()
        if (
            p.is_file()
            and p.suffix.lower()
            in VALID_EXTS
        )
    )

    print(
        f"Test 图片数量：{len(image_files)}"
    )

    print(
        f"Exp3：{EXP3_MODEL}"
    )

    print(
        f"Exp10：{EXP10_MODEL}"
    )

    print()

    print("加载模型...")

    exp3 = YOLO(
        str(EXP3_MODEL)
    )

    exp10 = YOLO(
        str(EXP10_MODEL)
    )

    print("模型加载完成。")
    print()

    rows = []

    total_gt = 0

    for idx, image_path in enumerate(
        image_files,
        start=1
    ):

        gt_boxes, w, h = read_gt(
            image_path
        )

        if not gt_boxes:
            continue

        pred3 = predict_cracked(
            exp3,
            str(image_path)
        )

        pred10 = predict_cracked(
            exp10,
            str(image_path)
        )

        match3 = match_gt(
            gt_boxes,
            pred3
        )

        match10 = match_gt(
            gt_boxes,
            pred10
        )

        total_gt += len(gt_boxes)

        for gi, gt in enumerate(
            gt_boxes
        ):

            bw = max(
                0.0,
                gt[2] - gt[0]
            )

            bh = max(
                0.0,
                gt[3] - gt[1]
            )

            area_fraction = (
                bw * bh
            ) / (
                max(1, w * h)
            )

            hit3 = int(
                match3[gi]["hit"]
            )

            hit10 = int(
                match10[gi]["hit"]
            )

            if hit3 == 1 and hit10 == 1:
                category = "both_found"

            elif hit3 == 0 and hit10 == 1:
                category = "recovered_by_exp10"

            elif hit3 == 1 and hit10 == 0:
                category = "lost_by_exp10"

            else:
                category = "missed_by_both"

            rows.append(
                {
                    "image": image_path.name,
                    "gt_index": gi,
                    "gt_w_px": bw,
                    "gt_h_px": bh,
                    "area_fraction": area_fraction,
                    "area_percent": (
                        area_fraction * 100
                    ),
                    "size_bin": size_bin(
                        area_fraction
                    ),
                    "exp3_hit": hit3,
                    "exp10_hit": hit10,
                    "category": category,
                    "exp3_iou": match3[gi]["iou"],
                    "exp10_iou": match10[gi]["iou"],
                    "exp3_conf": match3[gi]["conf"],
                    "exp10_conf": match10[gi]["conf"],
                }
            )

        if (
            idx % 50 == 0
            or idx == len(image_files)
        ):

            print(
                f"[{idx}/{len(image_files)}] "
                f"Cracked GT={total_gt}"
            )

    df = pd.DataFrame(rows)

    csv_path = (
        OUT_DIR
        / "exp3_vs_exp10_per_gt.csv"
    )

    df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 总体
    # ========================================================

    both = (
        (
            df["exp3_hit"] == 1
        )
        &
        (
            df["exp10_hit"] == 1
        )
    ).sum()

    recovered = (
        (
            df["exp3_hit"] == 0
        )
        &
        (
            df["exp10_hit"] == 1
        )
    ).sum()

    lost = (
        (
            df["exp3_hit"] == 1
        )
        &
        (
            df["exp10_hit"] == 0
        )
    ).sum()

    missed = (
        (
            df["exp3_hit"] == 0
        )
        &
        (
            df["exp10_hit"] == 0
        )
    ).sum()

    exp3_hit = (
        df["exp3_hit"].sum()
    )

    exp10_hit = (
        df["exp10_hit"].sum()
    )

    exp3_recall = (
        exp3_hit / len(df)
    )

    exp10_recall = (
        exp10_hit / len(df)
    )

    p_value = exact_mcnemar(
        int(lost),
        int(recovered)
    )

    # ========================================================
    # 打印
    # ========================================================

    print()
    print("=" * 80)
    print("总体结果")
    print("=" * 80)

    print(
        f"Cracked GT 总数：       {len(df)}"
    )

    print(
        f"Exp3 命中：             {exp3_hit}"
    )

    print(
        f"Exp10 命中：            {exp10_hit}"
    )

    print(
        f"Exp3 Recall：           "
        f"{exp3_recall * 100:.2f}%"
    )

    print(
        f"Exp10 Recall：          "
        f"{exp10_recall * 100:.2f}%"
    )

    print()

    print(
        f"两者都检测到：          {both}"
    )

    print(
        f"Exp10 找回：            {recovered}"
    )

    print(
        f"Exp10 丢失：            {lost}"
    )

    print(
        f"两者都漏检：            {missed}"
    )

    print()

    print(
        f"McNemar exact p-value： "
        f"{p_value:.10g}"
    )

    # ========================================================
    # 尺寸分析
    # ========================================================

    size_rows = []

    print()
    print("=" * 80)
    print("按裂纹尺寸分析")
    print("=" * 80)

    for size in SIZE_ORDER:

        g = df[
            df["size_bin"] == size
        ]

        if len(g) == 0:
            continue

        b = (
            (
                g["exp3_hit"] == 1
            )
            &
            (
                g["exp10_hit"] == 1
            )
        ).sum()

        r = (
            (
                g["exp3_hit"] == 0
            )
            &
            (
                g["exp10_hit"] == 1
            )
        ).sum()

        l = (
            (
                g["exp3_hit"] == 1
            )
            &
            (
                g["exp10_hit"] == 0
            )
        ).sum()

        m = (
            (
                g["exp3_hit"] == 0
            )
            &
            (
                g["exp10_hit"] == 0
            )
        ).sum()

        r3 = (
            g["exp3_hit"].mean()
        )

        r10 = (
            g["exp10_hit"].mean()
        )

        print()
        print(
            f"{size}  GT={len(g)}"
        )

        print(
            f"  both_found       = {b}"
        )

        print(
            f"  recovered_exp10  = {r}"
        )

        print(
            f"  lost_exp10       = {l}"
        )

        print(
            f"  missed_both      = {m}"
        )

        print(
            f"  Exp3 Recall      = "
            f"{r3 * 100:.2f}%"
        )

        print(
            f"  Exp10 Recall     = "
            f"{r10 * 100:.2f}%"
        )

        size_rows.append(
            {
                "size_bin": size,
                "gt": len(g),
                "both_found": b,
                "recovered_by_exp10": r,
                "lost_by_exp10": l,
                "missed_by_both": m,
                "exp3_recall": r3,
                "exp10_recall": r10,
            }
        )

    size_csv = (
        OUT_DIR
        / "exp3_vs_exp10_by_size.csv"
    )

    pd.DataFrame(
        size_rows
    ).to_csv(
        size_csv,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 保存 Summary
    # ========================================================

    summary = {
        "test_images": len(image_files),
        "cracked_gt": int(len(df)),
        "exp3_hit": int(exp3_hit),
        "exp10_hit": int(exp10_hit),
        "both_found": int(both),
        "recovered_by_exp10": int(recovered),
        "lost_by_exp10": int(lost),
        "missed_by_both": int(missed),
        "exp3_recall": float(exp3_recall),
        "exp10_recall": float(exp10_recall),
        "mcnemar_exact_p": float(p_value),
    }

    with open(
        OUT_DIR / "summary.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=summary.keys()
        )

        writer.writeheader()
        writer.writerow(summary)

    print()
    print("=" * 80)
    print("分析完成")
    print("=" * 80)

    print(
        f"逐 GT：{csv_path}"
    )

    print(
        f"尺寸统计：{size_csv}"
    )

    print(
        f"Summary："
        f"{OUT_DIR / 'summary.csv'}"
    )

    print("=" * 80)


if __name__ == "__main__":
    main()