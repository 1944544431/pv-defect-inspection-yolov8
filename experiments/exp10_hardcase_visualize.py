import os
from pathlib import Path
import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO

from _imageio import imread_unicode, imwrite_unicode


# ============================================================
# Exp10 Hard-case 可视化
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

CSV_PATH = (
    ROOT
    / "analysis_exp10_hardcase_cooccurrence"
    / "per_image_detail.csv"
)

EXP3_MODEL = (
    ROOT
    / "runs"
    / "detect"
    / "runs"
    / "yolov8s_exp3_capacity-2"
    / "weights"
    / "best.pt"
)

EXP10_MODEL = (
    ROOT
    / "runs"
    / "detect"
    / "runs"
    / "yolov8s_exp10_hard5"
    / "weights"
    / "best.pt"
)

# 正确的数据集图片目录
IMAGE_DIRS = [
    ROOT / "dataset" / "processed" / "v1_clean" / "train" / "images",
    ROOT / "dataset" / "processed" / "v1_clean" / "valid" / "images",
    ROOT / "dataset" / "processed" / "v1_clean" / "test" / "images",
]

# 如果上述目录没有找到，再递归搜索这个目录
DATASET_ROOT = ROOT / "dataset"

OUT_ROOT = ROOT / "analysis_exp10_hardcase_visualization"
RECOVERED_DIR = OUT_ROOT / "recovered"
PERSISTENT_DIR = OUT_ROOT / "persistent"

SUMMARY_PATH = OUT_ROOT / "visualization_summary.csv"

CONF = 0.25
IOU = 0.50
IMGSZ = 640
DEVICE = 0

# cracked = 1
CRACKED_CLASS = 1


# ============================================================
# 工具函数
# ============================================================

def print_section(title):
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def build_image_index():
    """
    建立 image_name -> image_path 索引。
    优先搜索 train/valid/test/images。
    如果仍有缺失，再递归搜索 dataset。
    """

    print_section("建立图片索引")

    image_index = {}

    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # 第一阶段：标准目录
    for image_dir in IMAGE_DIRS:
        print(f"搜索：{image_dir}")

        if not image_dir.exists():
            print("  [不存在]")
            continue

        count = 0

        for p in image_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in valid_ext:
                image_index[p.name] = p
                count += 1

        print(f"  找到图片：{count}")

    print(f"\n标准目录索引数量：{len(image_index)}")

    return image_index


def extend_image_index(image_index, filenames):
    """
    对仍然找不到的图片，在 dataset 下递归搜索。
    """

    missing = [x for x in filenames if x not in image_index]

    if not missing:
        return image_index

    print()
    print(f"仍有 {len(missing)} 张图片未找到。")
    print("开始递归搜索 dataset 目录……")

    missing_set = set(missing)

    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    count = 0

    for p in DATASET_ROOT.rglob("*"):

        if not p.is_file():
            continue

        if p.suffix.lower() not in valid_ext:
            continue

        if p.name in missing_set:
            image_index[p.name] = p
            count += 1

    print(f"递归搜索补充找到：{count}")

    return image_index


def load_image_index(filenames):
    image_index = build_image_index()

    image_index = extend_image_index(
        image_index,
        filenames
    )

    return image_index


def load_yolo_labels(image_path):
    """
    根据 image 路径寻找对应 label。

    优先：
        train/images/xxx.jpg
        train/labels/xxx.txt

    同时尝试在对应 dataset 根目录下寻找。
    """

    image_path = Path(image_path)

    candidates = []

    # images -> labels
    parts = list(image_path.parts)

    for i, part in enumerate(parts):
        if part.lower() == "images":
            # ★ 修复：使用 ["labels"] 而不是 ("labels")
            label_parts = parts[:i] + ["labels"] + parts[i + 1:]
            label_path = Path(*label_parts).with_suffix(".txt")
            candidates.append(label_path)

    # 同目录
    candidates.append(image_path.with_suffix(".txt"))

    for p in candidates:
        if p.exists():
            return p

    return None

def read_gt_boxes(image_path, image_shape):
    """
    读取 YOLO GT。
    只读取 cracked(class=1)。
    返回 xyxy 像素坐标。
    """

    label_path = load_yolo_labels(image_path)

    if label_path is None:
        return []

    h, w = image_shape[:2]

    boxes = []

    try:
        with open(label_path, "r", encoding="utf-8") as f:

            for line in f:
                line = line.strip()

                if not line:
                    continue

                parts = line.split()

                if len(parts) < 5:
                    continue

                cls = int(float(parts[0]))

                if cls != CRACKED_CLASS:
                    continue

                xc = float(parts[1])
                yc = float(parts[2])
                bw = float(parts[3])
                bh = float(parts[4])

                x1 = int((xc - bw / 2) * w)
                y1 = int((yc - bh / 2) * h)
                x2 = int((xc + bw / 2) * w)
                y2 = int((yc + bh / 2) * h)

                x1 = max(0, min(w - 1, x1))
                y1 = max(0, min(h - 1, y1))
                x2 = max(0, min(w - 1, x2))
                y2 = max(0, min(h - 1, y2))

                boxes.append((x1, y1, x2, y2))

    except Exception as e:
        print(f"[警告] 读取 GT 失败：{label_path}")
        print(f"        {e}")

    return boxes


def predict_cracked(model, image_path):
    """
    只提取 cracked(class=1)。
    """

    results = model.predict(
        source=str(image_path),
        conf=CONF,
        iou=IOU,
        imgsz=IMGSZ,
        device=DEVICE,
        verbose=False
    )

    result = results[0]

    predictions = []

    if result.boxes is None:
        return predictions

    boxes = result.boxes

    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)

    for box, conf, cls in zip(xyxy, confs, classes):

        if cls != CRACKED_CLASS:
            continue

        x1, y1, x2, y2 = box.astype(int)

        predictions.append(
            (
                x1,
                y1,
                x2,
                y2,
                float(conf)
            )
        )

    return predictions


def draw_box(
    img,
    box,
    label,
    thickness=2
):
    """
    使用 OpenCV 默认颜色。
    """

    x1, y1, x2, y2 = box

    cv2.rectangle(
        img,
        (x1, y1),
        (x2, y2),
        (255, 255, 255),
        thickness
    )

    cv2.putText(
        img,
        label,
        (x1, max(20, y1 - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


def draw_gt(img, gt_boxes):
    """
    GT 使用白色。
    """

    for i, box in enumerate(gt_boxes):

        draw_box(
            img,
            box,
            f"GT crack",
            thickness=3
        )


def draw_predictions(img, predictions, prefix):
    """
    Prediction 使用白色。
    """

    for i, (x1, y1, x2, y2, conf) in enumerate(predictions):

        draw_box(
            img,
            (x1, y1, x2, y2),
            f"{prefix} {conf:.2f}",
            thickness=2
        )


def add_title(img, title):
    """
    给图片顶部添加标题区域。
    """

    h, w = img.shape[:2]

    header_h = 45

    canvas = np.zeros(
        (h + header_h, w, 3),
        dtype=np.uint8
    )

    canvas[header_h:] = img

    cv2.putText(
        canvas,
        title,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return canvas


def create_visualization(
    image_path,
    image_name,
    case_type,
    model3,
    model10
):

    image = imread_unicode(image_path)

    if image is None:
        print(f"[警告] OpenCV 无法读取：{image_path}")
        return None

    gt_boxes = read_gt_boxes(
        image_path,
        image.shape
    )

    exp3_predictions = predict_cracked(
        model3,
        image_path
    )

    exp10_predictions = predict_cracked(
        model10,
        image_path
    )

    gt_img = image.copy()
    exp3_img = image.copy()
    exp10_img = image.copy()

    draw_gt(
        gt_img,
        gt_boxes
    )

    draw_predictions(
        exp3_img,
        exp3_predictions,
        "Exp3"
    )

    draw_predictions(
        exp10_img,
        exp10_predictions,
        "Exp10"
    )

    gt_img = add_title(
        gt_img,
        f"GT | cracked boxes: {len(gt_boxes)}"
    )

    exp3_img = add_title(
        exp3_img,
        f"Exp3 | predictions: {len(exp3_predictions)}"
    )

    exp10_img = add_title(
        exp10_img,
        f"Exp10 | predictions: {len(exp10_predictions)}"
    )

    # 三图并排
    target_h = max(
        gt_img.shape[0],
        exp3_img.shape[0],
        exp10_img.shape[0]
    )

    def pad_height(img):
        if img.shape[0] == target_h:
            return img

        padding = np.zeros(
            (
                target_h - img.shape[0],
                img.shape[1],
                3
            ),
            dtype=np.uint8
        )

        return np.vstack(
            [img, padding]
        )

    gt_img = pad_height(gt_img)
    exp3_img = pad_height(exp3_img)
    exp10_img = pad_height(exp10_img)

    combined = np.hstack(
        [
            gt_img,
            exp3_img,
            exp10_img
        ]
    )

    # 总标题
    total_header = 55

    canvas = np.zeros(
        (
            combined.shape[0] + total_header,
            combined.shape[1],
            3
        ),
        dtype=np.uint8
    )

    canvas[total_header:] = combined

    title = (
        f"{case_type.upper()} | "
        f"{image_name}"
    )

    cv2.putText(
        canvas,
        title,
        (10, 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return canvas, len(gt_boxes), len(exp3_predictions), len(exp10_predictions)


# ============================================================
# 主程序
# ============================================================

print_section("Exp10 Hard-case 可视化")

print()
print("读取：")
print(CSV_PATH)

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"找不到 CSV：{CSV_PATH}"
    )

df = pd.read_csv(CSV_PATH)

print()
print(f"CSV 行数：{len(df)}")

required_columns = [
    "image_name",
    "group",
    "cracked_gt",
    "exp3_cracked_correct",
    "exp10_cracked_correct",
    "exp3_cracked_missed",
    "exp10_cracked_missed",
]

missing_columns = [
    c for c in required_columns
    if c not in df.columns
]

if missing_columns:
    print()
    print("CSV 实际列名：")
    print(list(df.columns))

    raise RuntimeError(
        "CSV 缺少必要字段："
        + str(missing_columns)
    )


# ------------------------------------------------------------
# 分类
# ------------------------------------------------------------

# Recovered：
# Exp3 没有完全找到 cracked，而 Exp10 有改善
#
# Persistent：
# 两个模型都存在 cracked missed
#
# 这里使用 cracked_missed > 0 判断，
# 不依赖之前脚本可能产生的 case_type 字段。

recovered_df = df[
    (
        df["exp3_cracked_correct"]
        < df["exp10_cracked_correct"]
    )
].copy()

persistent_df = df[
    (
        df["exp3_cracked_missed"] > 0
    )
    &
    (
        df["exp10_cracked_missed"] > 0
    )
].copy()

print_section("案例统计")

print(f"Recovered：{len(recovered_df)}")
print(f"Persistent：{len(persistent_df)}")


# ------------------------------------------------------------
# 建立图片索引
# ------------------------------------------------------------

all_names = list(
    dict.fromkeys(
        list(recovered_df["image_name"])
        +
        list(persistent_df["image_name"])
    )
)

image_index = load_image_index(
    all_names
)

found_count = sum(
    1
    for name in all_names
    if name in image_index
)

print()
print(f"需要可视化图片：{len(all_names)}")
print(f"成功找到图片：{found_count}")
print(f"仍缺失图片：{len(all_names) - found_count}")


# ------------------------------------------------------------
# 创建输出目录
# ------------------------------------------------------------

RECOVERED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PERSISTENT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ------------------------------------------------------------
# 加载模型
# ------------------------------------------------------------

print_section("加载模型")

print()
print("Exp3：")
print(EXP3_MODEL)

print()
print("Exp10：")
print(EXP10_MODEL)

if not EXP3_MODEL.exists():
    raise FileNotFoundError(
        f"找不到 Exp3 模型：{EXP3_MODEL}"
    )

if not EXP10_MODEL.exists():
    raise FileNotFoundError(
        f"找不到 Exp10 模型：{EXP10_MODEL}"
    )

print()
print("加载 Exp3...")
model3 = YOLO(str(EXP3_MODEL))

print("加载 Exp10...")
model10 = YOLO(str(EXP10_MODEL))

print("模型加载完成。")


# ------------------------------------------------------------
# 统一处理
# ------------------------------------------------------------

summary_rows = []


def process_cases(case_df, case_type, output_dir):

    print_section(
        f"生成 {case_type.capitalize()} 案例"
    )

    success = 0
    failed = 0

    for idx, row in case_df.iterrows():

        image_name = str(row["image_name"])

        image_path = image_index.get(
            image_name
        )

        if image_path is None:

            print(
                f"[警告] 找不到图片：{image_name}"
            )

            failed += 1

            summary_rows.append(
                {
                    "case_type": case_type,
                    "image_name": image_name,
                    "image_path": "",
                    "status": "missing",
                    "gt_cracked": int(
                        row["cracked_gt"]
                    ),
                    "exp3_correct": int(
                        row["exp3_cracked_correct"]
                    ),
                    "exp10_correct": int(
                        row["exp10_cracked_correct"]
                    ),
                }
            )

            continue

        try:

            result = create_visualization(
                image_path,
                image_name,
                case_type,
                model3,
                model10
            )

            if result is None:

                failed += 1
                continue

            visualization, gt_count, exp3_count, exp10_count = result

            output_path = (
                output_dir
                / image_name
            )

            imwrite_unicode(
                output_path,
                visualization
            )

            success += 1

            summary_rows.append(
                {
                    "case_type": case_type,
                    "image_name": image_name,
                    "image_path": str(image_path),
                    "status": "success",
                    "gt_cracked": gt_count,
                    "exp3_predictions": exp3_count,
                    "exp10_predictions": exp10_count,
                    "exp3_correct": int(
                        row["exp3_cracked_correct"]
                    ),
                    "exp10_correct": int(
                        row["exp10_cracked_correct"]
                    ),
                    "exp3_missed": int(
                        row["exp3_cracked_missed"]
                    ),
                    "exp10_missed": int(
                        row["exp10_cracked_missed"]
                    ),
                }
            )

            print(
                f"[{success}] {image_name}"
            )

        except Exception as e:

            failed += 1

            print(
                f"[错误] {image_name}"
            )

            print(
                f"       {e}"
            )

            summary_rows.append(
                {
                    "case_type": case_type,
                    "image_name": image_name,
                    "image_path": str(image_path),
                    "status": "error",
                    "error": str(e),
                }
            )

    print()
    print(
        f"{case_type.capitalize()} 完成："
        f"成功 {success}，失败 {failed}"
    )


# ------------------------------------------------------------
# Recovered
# ------------------------------------------------------------

process_cases(
    recovered_df,
    "recovered",
    RECOVERED_DIR
)


# ------------------------------------------------------------
# Persistent
# ------------------------------------------------------------

process_cases(
    persistent_df,
    "persistent",
    PERSISTENT_DIR
)


# ------------------------------------------------------------
# 保存 Summary
# ------------------------------------------------------------

print_section("保存结果")

summary_df = pd.DataFrame(
    summary_rows
)

if len(summary_df) > 0:

    summary_df.to_csv(
        SUMMARY_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print()
    print(
        f"Summary：{SUMMARY_PATH}"
    )

    print()
    print("实际生成统计：")

    print(
        summary_df[
            summary_df["status"] == "success"
        ]
        .groupby("case_type")
        .size()
    )

else:

    # 防止空 DataFrame 再次触发 KeyError
    summary_df = pd.DataFrame(
        columns=[
            "case_type",
            "image_name",
            "image_path",
            "status"
        ]
    )

    summary_df.to_csv(
        SUMMARY_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print()
    print("警告：没有成功生成任何可视化图片。")


# ------------------------------------------------------------
# 最终报告
# ------------------------------------------------------------

print_section("完成")

print()
print(f"Recovered 原始案例：{len(recovered_df)}")
print(f"Persistent 原始案例：{len(persistent_df)}")

if len(summary_df) > 0:

    recovered_success = len(
        summary_df[
            (summary_df["case_type"] == "recovered")
            &
            (summary_df["status"] == "success")
        ]
    )

    persistent_success = len(
        summary_df[
            (summary_df["case_type"] == "persistent")
            &
            (summary_df["status"] == "success")
        ]
    )

    print(
        f"Recovered 成功生成：{recovered_success}"
    )

    print(
        f"Persistent 成功生成：{persistent_success}"
    )

print()
print("输出目录：")
print(RECOVERED_DIR)
print(PERSISTENT_DIR)

print()
print("Summary：")
print(SUMMARY_PATH)

print()
print("=" * 80)
print("可视化完成")
print("=" * 80)