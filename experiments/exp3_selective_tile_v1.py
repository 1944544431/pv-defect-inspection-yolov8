from pathlib import Path
from collections import defaultdict
import csv
import json
import shutil
import subprocess
import sys

import cv2

from _imageio import imread_unicode, imwrite_unicode


# ============================================================
# Exp3 Selective Tiling v1
#
# Full:
#   640
#
# Trigger:
#   无 cracked
#   OR
#   max cracked confidence < 0.20
#
# Tile:
#   320x320
#   overlap=20%
#   stride=256
#   inference imgsz=640
#
# Final threshold:
#   cracked = 0.25
#   other   = 0.30
#
# Merge:
#   Full + Tile
#   class-aware NMS
#   IoU=0.50
#
# Evaluation:
#   IoU >= 0.50
# ============================================================


PROJECT_ROOT = Path(
    str(Path(__file__).resolve().parent.parent)
)

IMAGE_DIR = (
    PROJECT_ROOT
    / r"dataset\processed\v1_clean\test\images"
)

LABEL_DIR = (
    PROJECT_ROOT
    / r"dataset\processed\v1_clean\test\labels"
)

# 已经成功生成的 Exp3 Full raw predictions
FULL_PRED_DIR = (
    PROJECT_ROOT
    / r"runs\detect\runs\exp3_test_raw_pred\labels"
)

# ★★★ 这里是你原来的脚本里缺少的 EXP3_MODEL 定义 ★★★
EXP3_MODEL = (
    PROJECT_ROOT
    / r"runs\detect\runs\yolov8s_exp3_capacity-2\weights\best.pt"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "analysis_exp3_selective_tile_v1"
)

TILE_IMAGE_DIR = (
    OUTPUT_DIR
    / "tile_images"
)

TILE_PRED_DIR = (
    OUTPUT_DIR
    / "tile_predictions"
)

TILE_RUN_PROJECT = (
    PROJECT_ROOT
    / r"runs\detect\runs"
)

TILE_RUN_NAME = (
    "exp3_selective_tile_v1_tiles"
)

FINAL_CSV = (
    OUTPUT_DIR
    / "selective_tile_results.csv"
)

TRIGGER_CSV = (
    OUTPUT_DIR
    / "tile_trigger_images.csv"
)

TILE_MAP_CSV = (
    OUTPUT_DIR
    / "tile_mapping.csv"
)

SUMMARY_TXT = (
    OUTPUT_DIR
    / "summary.txt"
)

# ------------------------------------------------------------
# 推理参数
# ------------------------------------------------------------

IMG_SIZE = 640

TILE_SIZE = 320
TILE_STRIDE = 256
TILE_OVERLAP = 0.20

BASE_PRED_CONF = 0.001

CRACKED_FINAL_CONF = 0.25
OTHER_FINAL_CONF = 0.30

TRIGGER_CONF = 0.20

MERGE_NMS_IOU = 0.50
EVAL_IOU = 0.50

CRACKED_CLASS_ID = 1

MAX_DET = 300


# ============================================================
# Utility
# ============================================================

def ensure_clean_dir(path: Path):

    if path.exists():
        shutil.rmtree(path)

    path.mkdir(
        parents=True,
        exist_ok=True
    )


def xywh_to_xyxy(x, y, w, h):

    return [
        x - w / 2,
        y - h / 2,
        x + w / 2,
        y + h / 2,
    ]


def box_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)

    inter = iw * ih

    area1 = (
        max(0.0, box1[2] - box1[0])
        * max(0.0, box1[3] - box1[1])
    )

    area2 = (
        max(0.0, box2[2] - box2[0])
        * max(0.0, box2[3] - box2[1])
    )

    union = area1 + area2 - inter

    if union <= 0:
        return 0.0

    return inter / union


# ============================================================
# Load GT / prediction TXT
# ============================================================

def load_gt(label_path):

    result = []

    if not label_path.exists():
        return result

    with open(
        label_path,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            parts = line.strip().split()

            if len(parts) < 5:
                continue

            cls_id = int(float(parts[0]))

            x = float(parts[1])
            y = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])

            result.append({
                "class_id": cls_id,
                "box": xywh_to_xyxy(
                    x, y, w, h
                ),
            })

    return result


def load_prediction_txt(txt_path):

    result = []

    if not txt_path.exists():
        return result

    with open(
        txt_path,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            parts = line.strip().split()

            if len(parts) < 6:
                continue

            cls_id = int(float(parts[0]))

            x = float(parts[1])
            y = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])

            conf = float(parts[5])

            result.append({
                "class_id": cls_id,
                "conf": conf,
                "box": xywh_to_xyxy(
                    x, y, w, h
                ),
                "source": "full",
            })

    return result


# ============================================================
# Trigger
# ============================================================

def should_trigger_tile(preds):

    cracked = [
        p
        for p in preds
        if p["class_id"]
        == CRACKED_CLASS_ID
    ]

    if not cracked:
        return True, 0.0

    max_conf = max(
        p["conf"]
        for p in cracked
    )

    return (
        max_conf < TRIGGER_CONF,
        max_conf
    )


# ============================================================
# Generate tiles
# ============================================================

def get_positions(length):

    if length <= TILE_SIZE:
        return [0]

    positions = list(
        range(
            0,
            length - TILE_SIZE + 1,
            TILE_STRIDE
        )
    )

    last = length - TILE_SIZE

    if positions[-1] != last:
        positions.append(last)

    return positions


def generate_tiles(trigger_images):

    print("\n" + "=" * 110)
    print("生成 Selective Tiles")
    print("=" * 110)

    ensure_clean_dir(TILE_IMAGE_DIR)

    tile_rows = []

    total_tiles = 0

    for idx, image_path in enumerate(
        trigger_images,
        1
    ):

        image = imread_unicode(
            image_path
        )

        if image is None:
            print(
                f"WARNING: 无法读取 {image_path}"
            )
            continue

        height, width = image.shape[:2]

        xs = get_positions(width)
        ys = get_positions(height)

        image_tile_count = 0

        for y in ys:

            for x in xs:

                x2 = min(
                    x + TILE_SIZE,
                    width
                )

                y2 = min(
                    y + TILE_SIZE,
                    height
                )

                tile = image[
                    y:y2,
                    x:x2
                ]

                # 如果图像尺寸小于 tile，
                # 补到 320x320
                if (
                    tile.shape[0] != TILE_SIZE
                    or tile.shape[1] != TILE_SIZE
                ):

                    canvas = cv2.copyMakeBorder(
                        tile,
                        0,
                        TILE_SIZE - tile.shape[0],
                        0,
                        TILE_SIZE - tile.shape[1],
                        cv2.BORDER_CONSTANT,
                        value=(114, 114, 114)
                    )

                    tile = canvas

                tile_name = (
                    f"{image_path.stem}"
                    f"__x{x}"
                    f"_y{y}"
                    f".jpg"
                )

                tile_path = (
                    TILE_IMAGE_DIR
                    / tile_name
                )

                ok = imwrite_unicode(
                    tile_path,
                    tile,
                    [
                        int(cv2.IMWRITE_JPEG_QUALITY),
                        95
                    ]
                )

                if not ok:
                    raise RuntimeError(
                        f"保存 Tile 失败:\n"
                        f"{tile_path}"
                    )

                tile_rows.append({
                    "tile_name": tile_name,
                    "image_name": image_path.name,
                    "x": x,
                    "y": y,
                    "tile_width": TILE_SIZE,
                    "tile_height": TILE_SIZE,
                    "original_width": width,
                    "original_height": height,
                })

                total_tiles += 1
                image_tile_count += 1

        if (
            idx % 50 == 0
            or idx == len(trigger_images)
        ):

            print(
                f"[{idx:4d}/{len(trigger_images)}] "
                f"{image_path.name} "
                f"tiles={image_tile_count} "
                f"total_tiles={total_tiles}"
            )

    with open(
        TILE_MAP_CSV,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=tile_rows[0].keys()
            if tile_rows else [
                "tile_name",
                "image_name",
                "x",
                "y",
                "tile_width",
                "tile_height",
                "original_width",
                "original_height",
            ]
        )

        writer.writeheader()
        writer.writerows(tile_rows)

    print(
        f"\n触发图片 = {len(trigger_images)}"
    )

    print(
        f"生成 Tile = {total_tiles}"
    )

    return tile_rows


# ============================================================
# Run YOLO CLI
# ============================================================

def run_tile_yolo():

    print("\n" + "=" * 110)
    print("Tile YOLO CLI 推理")
    print("=" * 110)

    if not TILE_IMAGE_DIR.exists():
        raise RuntimeError(
            "Tile 图片目录不存在。"
        )

    tile_images = list(
        TILE_IMAGE_DIR.glob("*.jpg")
    )

    if not tile_images:
        print(
            "没有 Tile，不执行 Tile 推理。"
        )
        return None

    # 预测输出实际目录
    actual_output = (
        TILE_RUN_PROJECT
        / TILE_RUN_NAME
        / "labels"
    )

    # Only ever delete inside the dedicated tile-run directory. TILE_RUN_* are
    # module constants, but a future edit to them must not turn into a delete of
    # an unrelated folder.
    run_root = Path(TILE_RUN_PROJECT).resolve()
    for target in (actual_output, TILE_RUN_PROJECT / TILE_RUN_NAME):
        target = Path(target).resolve()
        if target != run_root and run_root not in target.parents:
            raise SystemExit(f"Refusing to delete outside the tile run directory: {target}")

    if actual_output.exists():
        shutil.rmtree(actual_output)

    # 清理整个旧运行目录，避免读取旧结果
    old_run = (
        TILE_RUN_PROJECT
        / TILE_RUN_NAME
    )

    if old_run.exists():
        shutil.rmtree(old_run)

    cmd = [
        "yolo",
        "detect",
        "predict",

        f"model={str(EXP3_MODEL)}",
        f"source={str(TILE_IMAGE_DIR)}",

        f"imgsz={IMG_SIZE}",
        f"conf={BASE_PRED_CONF}",
        f"iou=0.7",
        f"max_det={MAX_DET}",

        "device=0",

        "save=False",
        "save_txt=True",
        "save_conf=True",

        f"project={str(TILE_RUN_PROJECT)}",
        f"name={TILE_RUN_NAME}",
        "exist_ok=True",
    ]

    print("\n执行命令:")

    print(
        " ".join(
            f'"{x}"' if " " in x else x
            for x in cmd
        )
    )

    result = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT)
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"YOLO Tile 推理失败，"
            f"returncode={result.returncode}"
        )

    if not actual_output.exists():
        raise RuntimeError(
            f"没有生成 Tile labels:\n"
            f"{actual_output}"
        )

    # 把实际输出目录记录下来
    return actual_output


# ============================================================
# Load tile mapping
# ============================================================

def load_tile_mapping():

    mapping = {}

    with open(
        TILE_MAP_CSV,
        "r",
        encoding="utf-8-sig"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            mapping[
                row["tile_name"]
            ] = {
                "image_name":
                    row["image_name"],

                "x":
                    int(row["x"]),

                "y":
                    int(row["y"]),

                "tile_width":
                    int(row["tile_width"]),

                "tile_height":
                    int(row["tile_height"]),

                "original_width":
                    int(row["original_width"]),

                "original_height":
                    int(row["original_height"]),
            }

    return mapping


# ============================================================
# Convert tile normalized boxes
# to original normalized coordinates
# ============================================================

def tile_predictions_to_original(
    tile_pred_dir,
    tile_mapping
):

    merged_tile = defaultdict(list)

    files = sorted(
        tile_pred_dir.glob("*.txt")
    )

    print(
        f"\nTile prediction files = "
        f"{len(files)}"
    )

    for txt_path in files:

        tile_name = (
            txt_path.stem
            + ".jpg"
        )

        if tile_name not in tile_mapping:
            continue

        m = tile_mapping[tile_name]

        tile_preds = (
            load_prediction_txt(
                txt_path
            )
        )

        for p in tile_preds:

            local_box = p["box"]

            # normalized tile -> tile pixel
            lx1 = (
                local_box[0]
                * m["tile_width"]
            )

            ly1 = (
                local_box[1]
                * m["tile_height"]
            )

            lx2 = (
                local_box[2]
                * m["tile_width"]
            )

            ly2 = (
                local_box[3]
                * m["tile_height"]
            )

            # 移回原图
            ox1 = lx1 + m["x"]
            oy1 = ly1 + m["y"]
            ox2 = lx2 + m["x"]
            oy2 = ly2 + m["y"]

            # 转为原图 normalized
            box = [
                ox1 / m["original_width"],
                oy1 / m["original_height"],
                ox2 / m["original_width"],
                oy2 / m["original_height"],
            ]

            # clip
            box[0] = max(
                0.0,
                min(1.0, box[0])
            )
            box[1] = max(
                0.0,
                min(1.0, box[1])
            )
            box[2] = max(
                0.0,
                min(1.0, box[2])
            )
            box[3] = max(
                0.0,
                min(1.0, box[3])
            )

            merged_tile[
                m["image_name"]
            ].append({
                "class_id":
                    p["class_id"],

                "conf":
                    p["conf"],

                "box":
                    box,

                "source":
                    "tile",
            })

    return merged_tile


# ============================================================
# Filter class threshold
# ============================================================

def threshold_predictions(
    predictions
):

    result = []

    for p in predictions:

        if p["class_id"] == CRACKED_CLASS_ID:

            threshold = (
                CRACKED_FINAL_CONF
            )

        else:

            threshold = (
                OTHER_FINAL_CONF
            )

        if p["conf"] >= threshold:
            result.append(p)

    return result


# ============================================================
# Class-aware NMS
# ============================================================

def class_aware_nms(
    predictions
):

    result = []

    classes = sorted(
        set(
            p["class_id"]
            for p in predictions
        )
    )

    for cls_id in classes:

        cls_preds = [
            p
            for p in predictions
            if p["class_id"]
            == cls_id
        ]

        cls_preds.sort(
            key=lambda p: p["conf"],
            reverse=True
        )

        kept = []

        while cls_preds:

            current = cls_preds.pop(0)

            kept.append(current)

            remaining = []

            for p in cls_preds:

                iou = box_iou(
                    current["box"],
                    p["box"]
                )

                if iou < MERGE_NMS_IOU:
                    remaining.append(p)

            cls_preds = remaining

        result.extend(kept)

    return result


# ============================================================
# Evaluation
# ============================================================

def evaluate_image(
    predictions,
    gts
):

    predictions = sorted(
        predictions,
        key=lambda p: p["conf"],
        reverse=True
    )

    matched = set()

    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    for pred in predictions:

        best_iou = 0.0
        best_gt = None

        for idx, gt in enumerate(gts):

            if idx in matched:
                continue

            if (
                gt["class_id"]
                != pred["class_id"]
            ):
                continue

            iou = box_iou(
                pred["box"],
                gt["box"]
            )

            if iou > best_iou:
                best_iou = iou
                best_gt = idx

        if (
            best_gt is not None
            and best_iou >= EVAL_IOU
        ):

            matched.add(best_gt)

            tp[
                pred["class_id"]
            ] += 1

        else:

            fp[
                pred["class_id"]
            ] += 1

    for idx, gt in enumerate(gts):

        if idx not in matched:

            fn[
                gt["class_id"]
            ] += 1

    return tp, fp, fn


def calculate_metrics(
    all_predictions,
    all_gts
):

    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    for image_name in all_gts:

        preds = all_predictions.get(
            image_name,
            []
        )

        gts = all_gts[
            image_name
        ]

        image_tp, image_fp, image_fn = (
            evaluate_image(
                preds,
                gts
            )
        )

        for k, v in image_tp.items():
            tp[k] += v

        for k, v in image_fp.items():
            fp[k] += v

        for k, v in image_fn.items():
            fn[k] += v

    result = {}

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for cls_id in [0, 1, 2, 3]:

        precision = (
            tp[cls_id]
            / (
                tp[cls_id]
                + fp[cls_id]
            )
            if tp[cls_id]
            + fp[cls_id] > 0
            else 0.0
        )

        recall = (
            tp[cls_id]
            / (
                tp[cls_id]
                + fn[cls_id]
            )
            if tp[cls_id]
            + fn[cls_id] > 0
            else 0.0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        result[cls_id] = {
            "tp": tp[cls_id],
            "fp": fp[cls_id],
            "fn": fn[cls_id],
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

        total_tp += tp[cls_id]
        total_fp += fp[cls_id]
        total_fn += fn[cls_id]

    overall_p = (
        total_tp
        / (total_tp + total_fp)
        if total_tp + total_fp > 0
        else 0.0
    )

    overall_r = (
        total_tp
        / (total_tp + total_fn)
        if total_tp + total_fn > 0
        else 0.0
    )

    overall_f1 = (
        2 * overall_p * overall_r
        / (overall_p + overall_r)
        if overall_p + overall_r > 0
        else 0.0
    )

    result["overall"] = {
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": overall_p,
        "recall": overall_r,
        "f1": overall_f1,
    }

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    TILE_IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    TILE_PRED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 110)
    print("Exp3 Selective Tiling v1")
    print("=" * 110)
    # --------------------------------------------------------
    # Check inputs
    # --------------------------------------------------------

    required = [
        IMAGE_DIR,
        LABEL_DIR,
        FULL_PRED_DIR,
    ]

    for path in required:

        if not path.exists():

            raise FileNotFoundError(
                f"找不到:\n{path}"
            )

    # --------------------------------------------------------
    # Load Full predictions
    # --------------------------------------------------------

    image_paths = sorted([
        p
        for p in IMAGE_DIR.iterdir()
        if p.suffix.lower()
        in {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp",
        }
    ])

    print(
        f"\nTest images = "
        f"{len(image_paths)}"
    )

    all_full = {}

    trigger_images = []

    trigger_rows = []

    all_gts = {}

    print("\n读取 Full prediction + GT...")

    for image_path in image_paths:

        image_name = image_path.name

        full_pred_path = (
            FULL_PRED_DIR
            / f"{image_path.stem}.txt"
        )

        gt_path = (
            LABEL_DIR
            / f"{image_path.stem}.txt"
        )

        preds = load_prediction_txt(
            full_pred_path
        )

        gts = load_gt(
            gt_path
        )

        all_full[
            image_name
        ] = preds

        all_gts[
            image_name
        ] = gts

        trigger, max_cracked_conf = (
            should_trigger_tile(
                preds
            )
        )

        if trigger:

            trigger_images.append(
                image_path
            )

            trigger_rows.append({
                "image": image_name,
                "max_cracked_conf":
                    max_cracked_conf,
                "reason":
                    (
                        "no_cracked"
                        if max_cracked_conf == 0.0
                        else
                        "max_cracked_conf_below_trigger"
                    ),
            })

    # --------------------------------------------------------
    # Save trigger list
    # --------------------------------------------------------

    with open(
        TRIGGER_CSV,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "max_cracked_conf",
                "reason",
            ]
        )

        writer.writeheader()
        writer.writerows(
            trigger_rows
        )

    trigger_ratio = (
        len(trigger_images)
        / len(image_paths)
        if image_paths
        else 0.0
    )

    print(
        f"\nSelective Tile 触发图片 = "
        f"{len(trigger_images)} / "
        f"{len(image_paths)} "
        f"({trigger_ratio:.2%})"
    )

    # --------------------------------------------------------
    # Generate tiles
    # --------------------------------------------------------

    tile_rows = generate_tiles(
        trigger_images
    )

    # --------------------------------------------------------
    # Tile inference
    # --------------------------------------------------------

    if tile_rows:

        actual_tile_pred_dir = (
            run_tile_yolo()
        )

    else:

        actual_tile_pred_dir = None

    # --------------------------------------------------------
    # Map tile predictions
    # --------------------------------------------------------

    merged_tile = (
        defaultdict(list)
    )

    if actual_tile_pred_dir:

        mapping = (
            load_tile_mapping()
        )

        merged_tile = (
            tile_predictions_to_original(
                actual_tile_pred_dir,
                mapping
            )
        )

    # --------------------------------------------------------
    # Baseline = Full only
    #
    # final threshold:
    # cracked 0.25
    # other   0.30
    # --------------------------------------------------------

    baseline_predictions = {}

    for image_name, preds in all_full.items():

        filtered = threshold_predictions(
            preds
        )

        baseline_predictions[
            image_name
        ] = class_aware_nms(
            filtered
        )

    baseline_metrics = calculate_metrics(
        baseline_predictions,
        all_gts
    )

    # --------------------------------------------------------
    # Selective Tile result
    # --------------------------------------------------------

    selective_predictions = {}

    for image_name in all_gts:

        full = all_full.get(
            image_name,
            []
        )

        # 没触发 Tile：
        # 保持 Full
        trigger = any(
            r["image"] == image_name
            for r in trigger_rows
        )

        if not trigger:

            combined = full

        else:

            combined = (
                full
                + merged_tile.get(
                    image_name,
                    []
                )
            )

        filtered = (
            threshold_predictions(
                combined
            )
        )

        selective_predictions[
            image_name
        ] = class_aware_nms(
            filtered
        )

    selective_metrics = (
        calculate_metrics(
            selective_predictions,
            all_gts
        )
    )

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    print("\n" + "=" * 110)
    print("结果")
    print("=" * 110)

    names = {
        0: "bird_drop",
        1: "cracked",
        2: "dusty",
        3: "panel",
    }

    print("\n--- Full only baseline ---")

    for cls_id in [0, 1, 2, 3]:

        m = baseline_metrics[
            cls_id
        ]

        print(
            f"{names[cls_id]:12s} "
            f"P={m['precision']:.4f} "
            f"R={m['recall']:.4f} "
            f"F1={m['f1']:.4f} "
            f"TP={m['tp']} "
            f"FP={m['fp']} "
            f"FN={m['fn']}"
        )

    m = baseline_metrics[
        "overall"
    ]

    print(
        f"OVERALL     "
        f"P={m['precision']:.4f} "
        f"R={m['recall']:.4f} "
        f"F1={m['f1']:.4f}"
    )

    print("\n--- Selective Tile ---")

    for cls_id in [0, 1, 2, 3]:

        m = selective_metrics[
            cls_id
        ]

        print(
            f"{names[cls_id]:12s} "
            f"P={m['precision']:.4f} "
            f"R={m['recall']:.4f} "
            f"F1={m['f1']:.4f} "
            f"TP={m['tp']} "
            f"FP={m['fp']} "
            f"FN={m['fn']}"
        )

    m = selective_metrics[
        "overall"
    ]

    print(
        f"OVERALL     "
        f"P={m['precision']:.4f} "
        f"R={m['recall']:.4f} "
        f"F1={m['f1']:.4f}"
    )

    # --------------------------------------------------------
    # Difference
    # --------------------------------------------------------

    print("\n" + "=" * 110)
    print("Selective Tile 相对 Full-only 的变化")
    print("=" * 110)

    for cls_id in [0, 1, 2, 3]:

        b = baseline_metrics[
            cls_id
        ]

        s = selective_metrics[
            cls_id
        ]

        print(
            f"{names[cls_id]:12s} "
            f"ΔP={s['precision'] - b['precision']:+.4f} "
            f"ΔR={s['recall'] - b['recall']:+.4f} "
            f"ΔF1={s['f1'] - b['f1']:+.4f} "
            f"ΔTP={s['tp'] - b['tp']:+d} "
            f"ΔFP={s['fp'] - b['fp']:+d} "
            f"ΔFN={s['fn'] - b['fn']:+d}"
        )

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    cracked_b = baseline_metrics[
        CRACKED_CLASS_ID
    ]

    cracked_s = selective_metrics[
        CRACKED_CLASS_ID
    ]

    with open(
        SUMMARY_TXT,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "Exp3 Selective Tiling v1\n"
        )

        f.write(
            f"Trigger CONF = "
            f"{TRIGGER_CONF}\n"
        )

        f.write(
            f"Cracked final CONF = "
            f"{CRACKED_FINAL_CONF}\n"
        )

        f.write(
            f"Other final CONF = "
            f"{OTHER_FINAL_CONF}\n"
        )

        f.write(
            f"Tile size = "
            f"{TILE_SIZE}\n"
        )

        f.write(
            f"Tile stride = "
            f"{TILE_STRIDE}\n"
        )

        f.write(
            f"Tile overlap = "
            f"{TILE_OVERLAP}\n"
        )

        f.write(
            f"Triggered images = "
            f"{len(trigger_images)} / "
            f"{len(image_paths)}\n"
        )

        f.write("\nCracked baseline:\n")

        f.write(
            f"P={cracked_b['precision']:.6f}\n"
        )

        f.write(
            f"R={cracked_b['recall']:.6f}\n"
        )

        f.write(
            f"F1={cracked_b['f1']:.6f}\n"
        )

        f.write(
            f"TP={cracked_b['tp']}\n"
        )

        f.write(
            f"FP={cracked_b['fp']}\n"
        )

        f.write(
            f"FN={cracked_b['fn']}\n"
        )

        f.write("\nCracked selective tile:\n")

        f.write(
            f"P={cracked_s['precision']:.6f}\n"
        )

        f.write(
            f"R={cracked_s['recall']:.6f}\n"
        )

        f.write(
            f"F1={cracked_s['f1']:.6f}\n"
        )

        f.write(
            f"TP={cracked_s['tp']}\n"
        )

        f.write(
            f"FP={cracked_s['fp']}\n"
        )

        f.write(
            f"FN={cracked_s['fn']}\n"
        )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    rows = []

    for cls_id in [
        0,
        1,
        2,
        3,
        "overall",
    ]:

        b = baseline_metrics[
            cls_id
        ]

        s = selective_metrics[
            cls_id
        ]

        rows.append({
            "class":
                names.get(
                    cls_id,
                    "overall"
                ),

            "baseline_precision":
                b["precision"],

            "baseline_recall":
                b["recall"],

            "baseline_f1":
                b["f1"],

            "baseline_tp":
                b["tp"],

            "baseline_fp":
                b["fp"],

            "baseline_fn":
                b["fn"],

            "selective_precision":
                s["precision"],

            "selective_recall":
                s["recall"],

            "selective_f1":
                s["f1"],

            "selective_tp":
                s["tp"],

            "selective_fp":
                s["fp"],

            "selective_fn":
                s["fn"],
        })

    with open(
        FINAL_CSV,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 110)
    print("完成")
    print("=" * 110)

    print(
        f"\n触发图片 CSV:\n"
        f"{TRIGGER_CSV}"
    )

    print(
        f"\nTile mapping:\n"
        f"{TILE_MAP_CSV}"
    )

    print(
        f"\n结果 CSV:\n"
        f"{FINAL_CSV}"
    )

    print(
        f"\n摘要:\n"
        f"{SUMMARY_TXT}"
    )


if __name__ == "__main__":
    main()