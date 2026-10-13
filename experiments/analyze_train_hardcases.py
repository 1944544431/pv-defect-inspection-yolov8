from pathlib import Path
import csv
import json
import math
import yaml

from ultralytics import YOLO


# ============================================================
# Exp10 Stage 0
# 训练集 Hard-case cracked 分析
#
# 目的：
# 1. 使用 Exp3 best.pt 在 train 上进行低阈值推理
# 2. 只分析 cracked(class 1)
# 3. 使用 IoU >= 0.50 进行 GT / prediction 匹配
# 4. 找出：
#       - true miss：没有有效 cracked prediction
#       - weak hit：匹配成功，但 conf < 0.25
#       - solid hit：匹配成功，conf >= 0.25
# 5. 输出逐 GT 和逐图片统计
#
# 注意：
# - 不修改原始 train / valid / test
# - 不写入任何训练集图片
# ============================================================


# -----------------------------
# 路径
# -----------------------------
ROOT = Path(r"D:\Other\pv-defect-inspection-yolov8")

DATA_YAML = ROOT / r"dataset\processed\v1_clean\data.yaml"
TRAIN_IMAGES = ROOT / r"dataset\processed\v1_clean\train\images"
TRAIN_LABELS = ROOT / r"dataset\processed\v1_clean\train\labels"

MODEL_PATH = ROOT / (
    r"runs\detect\runs\yolov8s_exp3_capacity-2\weights\best.pt"
)

OUT_DIR = ROOT / "analysis_hardcase_exp10"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GT_CSV = OUT_DIR / "train_cracked_gt_analysis.csv"
IMAGE_CSV = OUT_DIR / "train_hardcase_images.csv"
SUMMARY_JSON = OUT_DIR / "summary.json"


# -----------------------------
# 实验参数
# -----------------------------
CRACKED_CLASS_ID = 1

PRED_CONF = 0.001
MATCH_IOU = 0.50
DEPLOY_CONF = 0.25

IMGSZ = 640
DEVICE = 0
BATCH = 8
WORKERS = 4


# ============================================================
# 工具函数
# ============================================================

def xywh_to_xyxy(box):
    x, y, w, h = box
    return (
        x - w / 2.0,
        y - h / 2.0,
        x + w / 2.0,
        y + h / 2.0,
    )


def iou_xywh(a, b):
    ax1, ay1, ax2, ay2 = xywh_to_xyxy(a)
    bx1, by1, bx2, by2 = xywh_to_xyxy(b)

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - inter

    if union <= 0:
        return 0.0

    return inter / union


def load_gt(label_path):
    """
    返回 cracked GT:
    [
        {
            "index": 0,
            "x": ...,
            "y": ...,
            "w": ...,
            "h": ...
        },
        ...
    ]
    """
    gts = []

    if not label_path.exists():
        return gts

    text = label_path.read_text(encoding="utf-8").strip()

    if not text:
        return gts

    for idx, line in enumerate(text.splitlines()):
        parts = line.strip().split()

        if len(parts) < 5:
            continue

        try:
            cls = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:5])
        except ValueError:
            continue

        if cls != CRACKED_CLASS_ID:
            continue

        gts.append(
            {
                "index": idx,
                "x": x,
                "y": y,
                "w": w,
                "h": h,
            }
        )

    return gts


def area_bin(area_percent):
    """
    面积占整张图比例：
    <0.1%
    0.1-0.5%
    0.5-2%
    2-5%
    >=5%
    """
    if area_percent < 0.1:
        return "<0.1%"
    elif area_percent < 0.5:
        return "0.1%-0.5%"
    elif area_percent < 2.0:
        return "0.5%-2%"
    elif area_percent < 5.0:
        return "2%-5%"
    else:
        return ">=5%"


def safe_mean(values):
    return sum(values) / len(values) if values else 0.0


# ============================================================
# 开始
# ============================================================

print("=" * 72)
print("Exp10 Stage 0：训练集 Hard-case cracked 分析")
print("=" * 72)

print(f"项目根目录：{ROOT}")
print(f"数据配置：{DATA_YAML}")
print(f"训练图片：{TRAIN_IMAGES}")
print(f"训练标签：{TRAIN_LABELS}")
print(f"模型：{MODEL_PATH}")
print()

if not DATA_YAML.exists():
    raise FileNotFoundError(f"找不到 data.yaml：{DATA_YAML}")

if not TRAIN_IMAGES.exists():
    raise FileNotFoundError(f"找不到 train/images：{TRAIN_IMAGES}")

if not TRAIN_LABELS.exists():
    raise FileNotFoundError(f"找不到 train/labels：{TRAIN_LABELS}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"找不到 Exp3 best.pt：{MODEL_PATH}")


# ============================================================
# 检查 data.yaml
# ============================================================

with DATA_YAML.open("r", encoding="utf-8") as f:
    data_cfg = yaml.safe_load(f)

names = data_cfg.get("names", None)

print("数据集类别：", names)

if names is not None:
    try:
        cracked_name = names[CRACKED_CLASS_ID]
    except Exception:
        cracked_name = "UNKNOWN"
else:
    cracked_name = "UNKNOWN"

print(f"Cracked class ID：{CRACKED_CLASS_ID}")
print(f"Cracked class name：{cracked_name}")
print()


# ============================================================
# 获取训练图片
# ============================================================

valid_exts = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

image_files = sorted(
    p for p in TRAIN_IMAGES.iterdir()
    if p.is_file() and p.suffix.lower() in valid_exts
)

print(f"训练集图片数量：{len(image_files)}")

if len(image_files) == 0:
    raise RuntimeError("训练集 images 目录中没有找到图片。")

print()


# ============================================================
# 统计 GT 数量
# ============================================================

image_gt_cache = {}

total_cracked_gt = 0
images_with_cracked = 0

for img_path in image_files:
    label_path = TRAIN_LABELS / f"{img_path.stem}.txt"

    gts = load_gt(label_path)
    image_gt_cache[img_path.stem] = gts

    if gts:
        images_with_cracked += 1
        total_cracked_gt += len(gts)

print(f"含 cracked GT 的训练图片：{images_with_cracked}")
print(f"Cracked GT 总框数：{total_cracked_gt}")
print()


# ============================================================
# 加载模型
# ============================================================

print("加载 Exp3 模型...")
model = YOLO(str(MODEL_PATH))
print("模型加载完成。")
print()

print("-" * 72)
print("开始训练集推理")
print(f"imgsz={IMGSZ}, conf={PRED_CONF}, IoU匹配阈值={MATCH_IOU}")
print("-" * 72)


# ============================================================
# 推理 + 匹配
# ============================================================

gt_rows = []
image_rows = []

processed = 0
images_with_prediction = 0

for result in model.predict(
    source=str(TRAIN_IMAGES),
    imgsz=IMGSZ,
    conf=PRED_CONF,
    device=DEVICE,
    batch=BATCH,
    workers=WORKERS,
    stream=True,
    verbose=False,
):
    processed += 1

    img_path = Path(result.path)
    stem = img_path.stem

    gts = image_gt_cache.get(stem, [])

    # 没有 cracked GT，不进入 hard-case 分析
    if not gts:
        continue

    # ----------------------------------------
    # 获取 cracked predictions
    # ----------------------------------------
    preds = []

    if result.boxes is not None and len(result.boxes) > 0:
        classes = result.boxes.cls.cpu().tolist()
        confs = result.boxes.conf.cpu().tolist()
        boxes = result.boxes.xywhn.cpu().tolist()

        for cls, conf, box in zip(classes, confs, boxes):
            cls = int(round(cls))

            if cls != CRACKED_CLASS_ID:
                continue

            preds.append(
                {
                    "x": float(box[0]),
                    "y": float(box[1]),
                    "w": float(box[2]),
                    "h": float(box[3]),
                    "conf": float(conf),
                }
            )

    if preds:
        images_with_prediction += 1

    # ----------------------------------------
    # 构造 GT / prediction 所有配对
    # ----------------------------------------
    pair_candidates = []

    for gi, gt in enumerate(gts):
        gt_box = (
            gt["x"],
            gt["y"],
            gt["w"],
            gt["h"],
        )

        for pi, pred in enumerate(preds):
            pred_box = (
                pred["x"],
                pred["y"],
                pred["w"],
                pred["h"],
            )

            iou = iou_xywh(gt_box, pred_box)

            if iou >= MATCH_IOU:
                pair_candidates.append(
                    (
                        iou,
                        gi,
                        pi,
                    )
                )

    # 优先匹配 IoU 高的 GT / Prediction
    pair_candidates.sort(reverse=True, key=lambda x: x[0])

    matched_gt = set()
    matched_pred = set()
    gt_match = {}

    for iou, gi, pi in pair_candidates:
        if gi in matched_gt:
            continue

        if pi in matched_pred:
            continue

        matched_gt.add(gi)
        matched_pred.add(pi)

        gt_match[gi] = {
            "pred_index": pi,
            "iou": float(iou),
            "conf": float(preds[pi]["conf"]),
        }

    # ----------------------------------------
    # 每个 GT 输出一行
    # ----------------------------------------
    image_missed = 0
    image_weak = 0
    image_solid = 0

    missed_area_values = []
    weak_conf_values = []

    for gi, gt in enumerate(gts):
        area_fraction = gt["w"] * gt["h"]
        area_percent = area_fraction * 100.0

        aspect_ratio = (
            gt["w"] / gt["h"]
            if gt["h"] > 0
            else math.inf
        )

        match = gt_match.get(gi)

        if match is None:
            status = "miss"
            best_iou = 0.0
            best_conf = 0.0
            image_missed += 1
            missed_area_values.append(area_percent)

        else:
            best_iou = match["iou"]
            best_conf = match["conf"]

            if best_conf < DEPLOY_CONF:
                status = "weak"
                image_weak += 1
                weak_conf_values.append(best_conf)
            else:
                status = "solid"
                image_solid += 1

        gt_rows.append(
            {
                "image": img_path.name,
                "stem": stem,
                "gt_index": gi,
                "area_percent": round(area_percent, 6),
                "area_bin": area_bin(area_percent),
                "width_percent": round(gt["w"] * 100.0, 6),
                "height_percent": round(gt["h"] * 100.0, 6),
                "aspect_ratio": (
                    round(aspect_ratio, 6)
                    if math.isfinite(aspect_ratio)
                    else ""
                ),
                "center_x": round(gt["x"], 6),
                "center_y": round(gt["y"], 6),
                "status": status,
                "best_iou": round(best_iou, 6),
                "best_conf": round(best_conf, 8),
            }
        )

    # ----------------------------------------
    # 图片级统计
    # ----------------------------------------
    total_img_gt = len(gts)

    if image_missed > 0:
        image_status = "hard_miss"
    elif image_weak > 0:
        image_status = "weak_only"
    else:
        image_status = "solid"

    image_rows.append(
        {
            "image": img_path.name,
            "stem": stem,
            "cracked_gt": total_img_gt,
            "miss_count": image_missed,
            "weak_count": image_weak,
            "solid_count": image_solid,
            "miss_ratio": round(
                image_missed / total_img_gt,
                6
            ),
            "min_missed_area_percent": (
                round(min(missed_area_values), 6)
                if missed_area_values
                else ""
            ),
            "mean_missed_area_percent": (
                round(safe_mean(missed_area_values), 6)
                if missed_area_values
                else ""
            ),
            "mean_weak_conf": (
                round(safe_mean(weak_conf_values), 6)
                if weak_conf_values
                else ""
            ),
            "status": image_status,
        }
    )

    if processed % 100 == 0:
        print(f"已处理：{processed}/{len(image_files)}")


# ============================================================
# 排序
# ============================================================

# Hard-case 图片：
# 1. 漏检数量多
# 2. 漏检比例高
# 3. 更小的漏检裂纹优先
image_rows.sort(
    key=lambda r: (
        r["miss_count"],
        r["miss_ratio"],
        -(
            r["min_missed_area_percent"]
            if r["min_missed_area_percent"] != ""
            else -1
        ),
    ),
    reverse=True,
)

# GT 记录按图片 / status 排序
gt_rows.sort(
    key=lambda r: (
        r["status"] != "miss",
        r["stem"],
        r["gt_index"],
    )
)


# ============================================================
# 写 CSV
# ============================================================

with GT_CSV.open(
    "w",
    newline="",
    encoding="utf-8-sig",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image",
            "stem",
            "gt_index",
            "area_percent",
            "area_bin",
            "width_percent",
            "height_percent",
            "aspect_ratio",
            "center_x",
            "center_y",
            "status",
            "best_iou",
            "best_conf",
        ],
    )
    writer.writeheader()
    writer.writerows(gt_rows)


with IMAGE_CSV.open(
    "w",
    newline="",
    encoding="utf-8-sig",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image",
            "stem",
            "cracked_gt",
            "miss_count",
            "weak_count",
            "solid_count",
            "miss_ratio",
            "min_missed_area_percent",
            "mean_missed_area_percent",
            "mean_weak_conf",
            "status",
        ],
    )
    writer.writeheader()
    writer.writerows(image_rows)


# ============================================================
# 汇总
# ============================================================

miss_gt = sum(
    1 for r in gt_rows
    if r["status"] == "miss"
)

weak_gt = sum(
    1 for r in gt_rows
    if r["status"] == "weak"
)

solid_gt = sum(
    1 for r in gt_rows
    if r["status"] == "solid"
)

hard_images = sum(
    1 for r in image_rows
    if r["status"] == "hard_miss"
)

weak_images = sum(
    1 for r in image_rows
    if r["status"] == "weak_only"
)

solid_images = sum(
    1 for r in image_rows
    if r["status"] == "solid"
)


# 面积统计
area_bins = [
    "<0.1%",
    "0.1%-0.5%",
    "0.5%-2%",
    "2%-5%",
    ">=5%",
]

miss_area_distribution = {
    b: 0 for b in area_bins
}

all_area_distribution = {
    b: 0 for b in area_bins
}

for r in gt_rows:
    all_area_distribution[r["area_bin"]] += 1

    if r["status"] == "miss":
        miss_area_distribution[r["area_bin"]] += 1


summary = {
    "model": str(MODEL_PATH),
    "dataset": str(DATA_YAML),
    "train_images": len(image_files),
    "images_with_cracked_gt": images_with_cracked,
    "total_cracked_gt": total_cracked_gt,
    "miss_cracked_gt": miss_gt,
    "weak_cracked_gt": weak_gt,
    "solid_cracked_gt": solid_gt,
    "miss_rate": (
        miss_gt / total_cracked_gt
        if total_cracked_gt > 0
        else 0.0
    ),
    "weak_rate": (
        weak_gt / total_cracked_gt
        if total_cracked_gt > 0
        else 0.0
    ),
    "solid_rate": (
        solid_gt / total_cracked_gt
        if total_cracked_gt > 0
        else 0.0
    ),
    "hardcase_images": hard_images,
    "weak_only_images": weak_images,
    "solid_images": solid_images,
    "all_gt_area_distribution": all_area_distribution,
    "miss_gt_area_distribution": miss_area_distribution,
    "prediction_conf": PRED_CONF,
    "match_iou": MATCH_IOU,
    "deployment_conf": DEPLOY_CONF,
    "imgsz": IMGSZ,
}

with SUMMARY_JSON.open(
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        summary,
        f,
        ensure_ascii=False,
        indent=2,
    )


# ============================================================
# 控制台最终报告
# ============================================================

print()
print("=" * 72)
print("Hard-case 分析完成")
print("=" * 72)

print(f"训练集图片：              {len(image_files)}")
print(f"含 cracked GT 图片：       {images_with_cracked}")
print(f"Cracked GT 总数：          {total_cracked_gt}")
print()

print(f"真正漏检 cracked：         {miss_gt}")
print(f"低置信度 cracked：         {weak_gt}")
print(f"正常检出 cracked：         {solid_gt}")
print()

print(
    f"GT 漏检率：                "
    f"{miss_gt / total_cracked_gt * 100:.2f}%"
    if total_cracked_gt > 0
    else "GT 漏检率：0%"
)

print(
    f"低置信度率：              "
    f"{weak_gt / total_cracked_gt * 100:.2f}%"
    if total_cracked_gt > 0
    else "低置信度率：0%"
)

print()
print(f"Hard-case 图片数：         {hard_images}")
print(f"Weak-only 图片数：         {weak_images}")
print(f"Solid 图片数：             {solid_images}")

print()
print("所有 cracked GT 面积分布：")
for b in area_bins:
    print(
        f"  {b:12s}: "
        f"{all_area_distribution[b]}"
    )

print()
print("真正漏检 cracked 面积分布：")
for b in area_bins:
    print(
        f"  {b:12s}: "
        f"{miss_area_distribution[b]}"
    )

print()
print("输出文件：")
print(f"  {GT_CSV}")
print(f"  {IMAGE_CSV}")
print(f"  {SUMMARY_JSON}")
print()

print("下一步：")
print("根据 Hard-case 数量和面积分布确定 Exp10 的 5% 过采样样本。")
print("本脚本没有修改原始 train / valid / test。")
print("=" * 72)