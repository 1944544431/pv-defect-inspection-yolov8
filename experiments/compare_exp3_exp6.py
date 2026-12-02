from pathlib import Path
import shutil
import csv
import cv2
import yaml

from ultralytics import YOLO

from _imageio import imread_unicode, imwrite_unicode


# ============================================================
# 1. 路径
# ============================================================

PROJECT = Path(__file__).resolve().parent.parent

DATA_YAML = PROJECT / r"dataset\processed\v1_clean\data.yaml"

EXP3_MODEL = PROJECT / r"runs\detect\runs\yolov8s_exp3_capacity-2\weights\best.pt"

EXP6_MODEL = PROJECT / r"runs\detect\runs\yolov8s_exp6_1280-2\weights\best.pt"

OUTPUT = PROJECT / "analysis_exp3_vs_exp6"

CRACKED_CLASS = 1

IOU_THRESHOLD = 0.5

CONF_THRESHOLD = 0.25


# ============================================================
# 2. IoU
# ============================================================

def box_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)

    inter = inter_w * inter_h

    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])

    union = area1 + area2 - inter

    if union <= 0:
        return 0.0

    return inter / union


# ============================================================
# 3. 读取 GT cracked
# ============================================================

def load_cracked_gt(label_path, img_w, img_h):

    boxes = []

    if not label_path.exists():
        return boxes

    with open(label_path, "r", encoding="utf-8") as f:

        for line in f:

            parts = line.strip().split()

            if len(parts) != 5:
                continue

            cls = int(parts[0])

            if cls != CRACKED_CLASS:
                continue

            xc, yc, w, h = map(float, parts[1:])

            x1 = (xc - w / 2) * img_w
            y1 = (yc - h / 2) * img_h
            x2 = (xc + w / 2) * img_w
            y2 = (yc + h / 2) * img_h

            boxes.append([x1, y1, x2, y2])

    return boxes


# ============================================================
# 4. 判断是否至少成功检测一个 cracked
# ============================================================

def prediction_found(gt_boxes, pred_boxes):

    if len(gt_boxes) == 0:
        return False

    if len(pred_boxes) == 0:
        return False

    for gt in gt_boxes:

        for pred in pred_boxes:

            if box_iou(gt, pred) >= IOU_THRESHOLD:
                return True

    return False


# ============================================================
# 5. 可视化
# ============================================================

def draw_boxes(image_path, gt_boxes, pred3, pred6, output_path):

    img = imread_unicode(image_path)

    if img is None:
        return

    # GT = 绿色
    for box in gt_boxes:

        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

    # Exp3 = 蓝色
    for box, conf in pred3:

        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2
        )

        cv2.putText(
            img,
            f"Exp3 {conf:.2f}",
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            1
        )

    # Exp6 = 红色
    for box, conf in pred6:

        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2
        )

        cv2.putText(
            img,
            f"Exp6 {conf:.2f}",
            (x1, min(img.shape[0] - 5, y2 + 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    imwrite_unicode(
        output_path,
        img
    )


# ============================================================
# 6. 读取 data.yaml
# ============================================================

with open(DATA_YAML, "r", encoding="utf-8") as f:

    data = yaml.safe_load(f)


# 关键修正：
# val 路径相对于 data.yaml 所在目录，而不是 PROJECT

yaml_dir = DATA_YAML.parent

val_value = Path(data["val"])

if val_value.is_absolute():

    val_path = val_value

else:

    val_path = yaml_dir / val_value


val_path = val_path.resolve()


print()
print("=" * 60)
print("数据集检查")
print("=" * 60)

print("data.yaml:")
print(DATA_YAML)

print()
print("验证集:")
print(val_path)

print()
print("验证集是否存在:")
print(val_path.exists())


if not val_path.exists():

    print()
    print("错误：验证集目录不存在。")
    print("请检查 data.yaml 中的 val 路径。")
    raise SystemExit(1)


# ============================================================
# 7. 获取验证集图片
# ============================================================

image_extensions = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


image_paths = sorted(
    [
        p
        for p in val_path.rglob("*")
        if p.suffix.lower() in image_extensions
    ]
)


print()
print("验证集图片数量:", len(image_paths))


if len(image_paths) == 0:

    print()
    print("错误：验证集目录存在，但没有找到图片。")
    raise SystemExit(1)


# ============================================================
# 8. 对应 labels 目录
# ============================================================

# 标准结构：
#
# valid/
# ├── images/
# └── labels/

if val_path.name.lower() == "images":

    labels_path = val_path.parent / "labels"

else:

    labels_path = val_path.parent / "labels"


print("标签目录:")
print(labels_path)

print("标签目录是否存在:")
print(labels_path.exists())


# ============================================================
# 9. 加载模型
# ============================================================

print()
print("加载 Exp3...")

model3 = YOLO(
    str(EXP3_MODEL)
)


print("加载 Exp6...")

model6 = YOLO(
    str(EXP6_MODEL)
)


# ============================================================
# 10. 输出目录
# ============================================================

dirs = {

    "recovered_by_exp6":
        OUTPUT / "recovered_by_exp6",

    "missed_by_both":
        OUTPUT / "missed_by_both",

    "lost_by_exp6":
        OUTPUT / "lost_by_exp6",

    "both_found":
        OUTPUT / "both_found",
}


for d in dirs.values():

    d.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# 11. CSV
# ============================================================

csv_path = OUTPUT / "comparison.csv"

rows = []


# ============================================================
# 12. 逐图片比较
# ============================================================

for index, image_path in enumerate(
    image_paths,
    start=1
):

    if index % 20 == 0:

        print(
            f"[{index}/{len(image_paths)}] "
            f"{image_path.name}"
        )


    img = imread_unicode(
        image_path
    )

    if img is None:
        continue


    h, w = img.shape[:2]


    # ----------------------------------------
    # 找对应 label
    # ----------------------------------------

    label_path = labels_path / f"{image_path.stem}.txt"


    # ----------------------------------------
    # Ground Truth
    # ----------------------------------------

    gt_boxes = load_cracked_gt(
        label_path,
        w,
        h
    )


    # 没有 cracked GT
    if len(gt_boxes) == 0:
        continue


    # ========================================================
    # Exp3
    # ========================================================

    result3 = model3.predict(

        source=str(image_path),

        imgsz=640,

        conf=CONF_THRESHOLD,

        classes=[CRACKED_CLASS],

        device=0,

        verbose=False,
    )[0]


    pred3 = []


    if result3.boxes is not None:

        for box, conf in zip(

            result3.boxes.xyxy.cpu().numpy(),

            result3.boxes.conf.cpu().numpy()

        ):

            pred3.append(

                (
                    box.tolist(),
                    float(conf)
                )

            )


    # ========================================================
    # Exp6
    # ========================================================

    result6 = model6.predict(

        source=str(image_path),

        imgsz=1280,

        conf=CONF_THRESHOLD,

        classes=[CRACKED_CLASS],

        device=0,

        verbose=False,
    )[0]


    pred6 = []


    if result6.boxes is not None:

        for box, conf in zip(

            result6.boxes.xyxy.cpu().numpy(),

            result6.boxes.conf.cpu().numpy()

        ):

            pred6.append(

                (
                    box.tolist(),
                    float(conf)
                )

            )


    # ========================================================
    # 是否找到
    # ========================================================

    found3 = prediction_found(

        gt_boxes,

        [x[0] for x in pred3]

    )


    found6 = prediction_found(

        gt_boxes,

        [x[0] for x in pred6]

    )


    # ========================================================
    # 分类
    # ========================================================

    if not found3 and found6:

        category = "recovered_by_exp6"

    elif not found3 and not found6:

        category = "missed_by_both"

    elif found3 and not found6:

        category = "lost_by_exp6"

    else:

        category = "both_found"


    # ========================================================
    # 保存原图
    # ========================================================

    output_image = (
        dirs[category] /
        image_path.name
    )


    shutil.copy2(
        image_path,
        output_image
    )


    # ========================================================
    # 保存带框对比图
    # ========================================================

    vis_path = (
        dirs[category] /
        f"{image_path.stem}_compare.jpg"
    )


    draw_boxes(

        image_path,

        gt_boxes,

        pred3,

        pred6,

        vis_path
    )


    rows.append(

        {

            "image":
                str(image_path),

            "category":
                category,

            "gt_cracked":
                len(gt_boxes),

            "exp3_predictions":
                len(pred3),

            "exp6_predictions":
                len(pred6),

        }

    )


# ============================================================
# 13. 保存 CSV
# ============================================================

with open(

    csv_path,

    "w",

    newline="",

    encoding="utf-8-sig"

) as f:


    writer = csv.DictWriter(

        f,

        fieldnames=[

            "image",

            "category",

            "gt_cracked",

            "exp3_predictions",

            "exp6_predictions",

        ]

    )


    writer.writeheader()

    writer.writerows(rows)


# ============================================================
# 14. 汇总
# ============================================================

from collections import Counter


counter = Counter(

    row["category"]

    for row in rows

)


print()
print("=" * 60)
print("Exp3 vs Exp6 cracked 逐图片分析完成")
print("=" * 60)

print()
print(
    "有 cracked GT 的图片:",
    len(rows)
)

print()
print(
    "Exp6 找回:",
    counter["recovered_by_exp6"]
)

print(
    "两者都漏:",
    counter["missed_by_both"]
)

print(
    "Exp6 反而漏:",
    counter["lost_by_exp6"]
)

print(
    "两者都找到:",
    counter["both_found"]
)

print()
print("结果目录:")
print(OUTPUT)

print()
print("CSV:")
print(csv_path)