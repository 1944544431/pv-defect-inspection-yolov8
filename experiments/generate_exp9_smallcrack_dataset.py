# -*- coding: utf-8 -*-

"""
Exp9 - Small-Crack-Aware Dataset Generator

目的：
    针对 cracked 小目标（默认 area < 0.5%）生成训练用 local crops。

原始数据：
    D:\Other\pv-defect-inspection-yolov8\
    dataset\processed\v1_clean

输出数据：
    D:\Other\pv-defect-inspection-yolov8\
    dataset\processed\v1_exp9_smallcrack

设计：
    1. 完整复制 v1_clean/train
    2. 在 train 中追加 small-crack local crop
    3. valid/test 完全复制，不做增强
    4. crop 内所有保留下来的对象重新计算 YOLO 标签
    5. 自动生成 data.yaml
    6. 自动生成统计 CSV
    7. 不修改原始 v1_clean

当前 cracked class id：
    1

small-crack 默认定义：
    cracked bbox area / image area < 0.5%

默认目标：
    生成 1~2 个 crop / 训练图片
    优先针对最小 cracked GT

说明：
    这是“离线数据增强”，不是 Ultralytics 在线 augmentation。
"""

from __future__ import annotations

import csv
import math
import random
import shutil
from pathlib import Path
from dataclasses import dataclass

from PIL import Image


# ============================================================
# 1. 路径
# ============================================================

PROJECT_ROOT = Path(
    r"D:\Other\pv-defect-inspection-yolov8"
)

SOURCE_ROOT = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "v1_clean"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "v1_exp9_smallcrack"
)


# ============================================================
# 2. 数据集目录
# ============================================================

SPLITS = [
    "train",
    "valid",
    "test",
]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# 3. 类别
# ============================================================

CLASS_NAMES = [
    "bird_drop",
    "cracked",
    "dusty",
    "panel",
]

CRACKED_CLASS_ID = 1


# ============================================================
# 4. Small crack 定义
# ============================================================

# area_frac < 0.005
#
# 0.005 = 0.5%
#
# 根据 Exp8 Test：
# <0.1%       180 GT
# 0.1-0.5%    405 GT
#
# 所以这里先把整个 <0.5% 作为 Exp9 的目标群体。

SMALL_CRACK_AREA_FRAC = 0.005


# ============================================================
# 5. Crop 参数
# ============================================================

# 每张训练图片最多生成多少个 crop
MAX_CROPS_PER_IMAGE = 2


# 每个 small crack 是否至少生成一个 crop
MIN_CROPS_PER_IMAGE = 1


# 目标在 crop 中的面积比例。
#
# 例如：
# target_area / crop_area ~= 0.02
#
# 原目标若占原图 0.2%，
# crop 后希望约占 crop 2%。
TARGET_AREA_FRACTION = 0.02


# Crop 最小边
MIN_CROP_SIZE = 256


# Crop 最大边
MAX_CROP_SIZE = 1024


# 在目标尺寸基础上额外留出的空间比例
MIN_CONTEXT_SCALE = 1.5


# Crop 中允许的最小上下文。
# 防止 crop 贴得过死。

MIN_CONTEXT_PIXELS = 32


# 对 crop 中非目标 GT 的保留比例。
#
# 一个 GT 至少有 30% 面积留在 crop 内，
# 才保留这个 GT。
MIN_GT_VISIBLE_RATIO = 0.30


# 对 target cracked 使用更严格的条件：
# 尽量保证整个目标在 crop 内。
REQUIRE_TARGET_FULLY_INCLUDED = True


# ============================================================
# 6. 随机种子
# ============================================================

RANDOM_SEED = 20260917


# ============================================================
# 7. 是否覆盖已有 Exp9 数据集
# ============================================================

OVERWRITE_OUTPUT = False


# ============================================================
# 8. 数据结构
# ============================================================

@dataclass
class Annotation:
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(
            0.0,
            self.x2 - self.x1
        )

    @property
    def height(self) -> float:
        return max(
            0.0,
            self.y2 - self.y1
        )

    @property
    def area(self) -> float:
        return (
            self.width
            * self.height
        )

    @property
    def cx(self) -> float:
        return (
            self.x1
            + self.x2
        ) / 2.0

    @property
    def cy(self) -> float:
        return (
            self.y1
            + self.y2
        ) / 2.0


# ============================================================
# 9. 工具函数
# ============================================================

def image_files_in(
    image_dir: Path
):
    files = []

    if not image_dir.exists():
        return files

    for p in image_dir.iterdir():

        if (
            p.is_file()
            and p.suffix.lower()
            in IMAGE_EXTENSIONS
        ):
            files.append(p)

    return sorted(files)


def label_path_for_image(
    image_path: Path,
    labels_dir: Path
):
    return (
        labels_dir
        / f"{image_path.stem}.txt"
    )


# ============================================================
# 10. 读取 YOLO AABB
# ============================================================

def read_yolo_labels(
    label_path: Path,
    image_width: int,
    image_height: int,
):
    annotations = []

    if not label_path.exists():
        return annotations

    with label_path.open(
        "r",
        encoding="utf-8"
    ) as f:

        for line_number, line in enumerate(
            f,
            start=1
        ):

            parts = line.strip().split()

            if len(parts) < 5:
                continue

            try:
                class_id = int(
                    float(parts[0])
                )

                xc = float(parts[1])
                yc = float(parts[2])
                wn = float(parts[3])
                hn = float(parts[4])

            except ValueError:
                print(
                    f"[WARNING] 无法解析标签："
                    f"{label_path} "
                    f"line={line_number}"
                )
                continue

            x_center = (
                xc
                * image_width
            )

            y_center = (
                yc
                * image_height
            )

            width = (
                wn
                * image_width
            )

            height = (
                hn
                * image_height
            )

            x1 = (
                x_center
                - width / 2.0
            )

            y1 = (
                y_center
                - height / 2.0
            )

            x2 = (
                x_center
                + width / 2.0
            )

            y2 = (
                y_center
                + height / 2.0
            )

            annotations.append(
                Annotation(
                    class_id=class_id,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )

    return annotations


# ============================================================
# 11. Small Crack 判断
# ============================================================

def is_small_crack(
    ann: Annotation,
    image_width: int,
    image_height: int,
):
    image_area = (
        image_width
        * image_height
    )

    if image_area <= 0:
        return False

    area_frac = (
        ann.area
        / image_area
    )

    return (
        ann.class_id
        == CRACKED_CLASS_ID
        and area_frac
        < SMALL_CRACK_AREA_FRAC
    )


# ============================================================
# 12. 计算 crop 尺寸
# ============================================================

def calculate_crop_size(
    target: Annotation,
    image_width: int,
    image_height: int,
):
    """
    根据目标 bbox 面积，反推 crop 尺寸。

    目标：
        target_area / crop_area ≈ TARGET_AREA_FRACTION

    同时保证 target 基本完整。
    """

    target_area = max(
        target.area,
        1.0
    )

    # 根据面积比例反推 crop area
    desired_crop_area = (
        target_area
        / TARGET_AREA_FRACTION
    )

    desired_side = math.sqrt(
        desired_crop_area
    )

    # 保证 crop 至少覆盖目标
    target_required_side = (
        max(
            target.width,
            target.height
        )
        * MIN_CONTEXT_SCALE
    )

    side = max(
        desired_side,
        target_required_side,
        MIN_CROP_SIZE
    )

    side = min(
        side,
        MAX_CROP_SIZE
    )

    # crop 不可能比原图更大
    side = min(
        side,
        float(image_width),
        float(image_height)
    )

    side = int(
        max(
            32,
            round(side)
        )
    )

    return side


# ============================================================
# 13. 根据目标中心计算 crop 框
# ============================================================

def make_crop_box(
    target: Annotation,
    image_width: int,
    image_height: int,
    crop_size: int,
):
    """
    返回：
        crop_x1, crop_y1, crop_x2, crop_y2
    """

    cx = target.cx
    cy = target.cy

    # 默认中心对准目标中心
    crop_x1 = (
        cx
        - crop_size / 2.0
    )

    crop_y1 = (
        cy
        - crop_size / 2.0
    )

    crop_x2 = (
        crop_x1
        + crop_size
    )

    crop_y2 = (
        crop_y1
        + crop_size
    )

    # --------------------------------------------------------
    # 平移到图像内部
    # --------------------------------------------------------

    if crop_x1 < 0:

        shift = -crop_x1

        crop_x1 += shift
        crop_x2 += shift

    if crop_y1 < 0:

        shift = -crop_y1

        crop_y1 += shift
        crop_y2 += shift

    if crop_x2 > image_width:

        shift = (
            crop_x2
            - image_width
        )

        crop_x1 -= shift
        crop_x2 -= shift

    if crop_y2 > image_height:

        shift = (
            crop_y2
            - image_height
        )

        crop_y1 -= shift
        crop_y2 -= shift

    # --------------------------------------------------------
    # 再次限制
    # --------------------------------------------------------

    crop_x1 = max(
        0,
        int(round(crop_x1))
    )

    crop_y1 = max(
        0,
        int(round(crop_y1))
    )

    crop_x2 = min(
        image_width,
        int(round(crop_x2))
    )

    crop_y2 = min(
        image_height,
        int(round(crop_y2))
    )

    return (
        crop_x1,
        crop_y1,
        crop_x2,
        crop_y2,
    )


# ============================================================
# 14. BBox 与 crop 的交集
# ============================================================

def intersection_box(
    ann: Annotation,
    crop_x1: int,
    crop_y1: int,
    crop_x2: int,
    crop_y2: int,
):
    x1 = max(
        ann.x1,
        crop_x1
    )

    y1 = max(
        ann.y1,
        crop_y1
    )

    x2 = min(
        ann.x2,
        crop_x2
    )

    y2 = min(
        ann.y2,
        crop_y2
    )

    if (
        x2 <= x1
        or y2 <= y1
    ):
        return None

    return (
        x1,
        y1,
        x2,
        y2,
    )


# ============================================================
# 15. YOLO 标签转换
# ============================================================

def convert_annotations_to_crop(
    annotations,
    crop_box,
    original_width,
    original_height,
    target_annotation,
):
    """
    将原图 annotations 转换成 crop 后的 YOLO 标签。

    只保留与 crop 有足够可见区域的 bbox。

    target_annotation 强制保留。
    """

    crop_x1, crop_y1, crop_x2, crop_y2 = (
        crop_box
    )

    crop_width = (
        crop_x2
        - crop_x1
    )

    crop_height = (
        crop_y2
        - crop_y1
    )

    output = []

    for index, ann in enumerate(
        annotations
    ):

        inter = intersection_box(
            ann,
            crop_x1,
            crop_y1,
            crop_x2,
            crop_y2,
        )

        if inter is None:
            continue

        ix1, iy1, ix2, iy2 = inter

        visible_area = (
            ix2 - ix1
        ) * (
            iy2 - iy1
        )

        original_area = max(
            ann.area,
            1e-9
        )

        visible_ratio = (
            visible_area
            / original_area
        )

        is_target = (
            ann is target_annotation
        )

        # ----------------------------------------------------
        # target 必须保留
        # ----------------------------------------------------

        if is_target:

            if (
                REQUIRE_TARGET_FULLY_INCLUDED
                and visible_ratio < 0.95
            ):
                return None

        else:

            if (
                visible_ratio
                < MIN_GT_VISIBLE_RATIO
            ):
                continue

        # ----------------------------------------------------
        # 转成 crop-local 坐标
        # ----------------------------------------------------

        local_x1 = (
            ix1
            - crop_x1
        )

        local_y1 = (
            iy1
            - crop_y1
        )

        local_x2 = (
            ix2
            - crop_x1
        )

        local_y2 = (
            iy2
            - crop_y1
        )

        # 限制到 crop 内
        local_x1 = max(
            0.0,
            min(
                local_x1,
                crop_width
            )
        )

        local_y1 = max(
            0.0,
            min(
                local_y1,
                crop_height
            )
        )

        local_x2 = max(
            0.0,
            min(
                local_x2,
                crop_width
            )
        )

        local_y2 = max(
            0.0,
            min(
                local_y2,
                crop_height
            )
        )

        local_w = (
            local_x2
            - local_x1
        )

        local_h = (
            local_y2
            - local_y1
        )

        if (
            local_w <= 1
            or local_h <= 1
        ):
            continue

        # YOLO normalized
        xc = (
            (local_x1 + local_x2)
            / 2.0
            / crop_width
        )

        yc = (
            (local_y1 + local_y2)
            / 2.0
            / crop_height
        )

        wn = (
            local_w
            / crop_width
        )

        hn = (
            local_h
            / crop_height
        )

        output.append(
            {
                "class_id": ann.class_id,
                "xc": xc,
                "yc": yc,
                "w": wn,
                "h": hn,
                "is_target": is_target,
                "visible_ratio": visible_ratio,
            }
        )

    # 必须至少有 target
    if not any(
        x["is_target"]
        for x in output
    ):
        return None

    return output


# ============================================================
# 16. 写 YOLO 标签
# ============================================================

def write_yolo_labels(
    label_path: Path,
    annotations,
):
    with label_path.open(
        "w",
        encoding="utf-8"
    ) as f:

        for ann in annotations:

            f.write(
                f"{ann['class_id']} "
                f"{ann['xc']:.8f} "
                f"{ann['yc']:.8f} "
                f"{ann['w']:.8f} "
                f"{ann['h']:.8f}\n"
            )


# ============================================================
# 17. 复制原始 split
# ============================================================

def copy_original_split(
    split: str,
    output_root: Path,
):
    source_images = (
        SOURCE_ROOT
        / split
        / "images"
    )

    source_labels = (
        SOURCE_ROOT
        / split
        / "labels"
    )

    dest_images = (
        output_root
        / split
        / "images"
    )

    dest_labels = (
        output_root
        / split
        / "labels"
    )

    dest_images.mkdir(
        parents=True,
        exist_ok=True
    )

    dest_labels.mkdir(
        parents=True,
        exist_ok=True
    )

    image_files = image_files_in(
        source_images
    )

    copied_images = 0
    copied_labels = 0

    for image_path in image_files:

        shutil.copy2(
            image_path,
            dest_images
            / image_path.name
        )

        copied_images += 1

        label_path = label_path_for_image(
            image_path,
            source_labels
        )

        if label_path.exists():

            shutil.copy2(
                label_path,
                dest_labels
                / label_path.name
            )

            copied_labels += 1

    return (
        copied_images,
        copied_labels
    )


# ============================================================
# 18. 对训练集生成 crop
# ============================================================

def generate_training_crops(
    output_root: Path,
):
    source_images = (
        SOURCE_ROOT
        / "train"
        / "images"
    )

    source_labels = (
        SOURCE_ROOT
        / "train"
        / "labels"
    )

    dest_images = (
        output_root
        / "train"
        / "images"
    )

    dest_labels = (
        output_root
        / "train"
        / "labels"
    )

    image_files = image_files_in(
        source_images
    )

    rng = random.Random(
        RANDOM_SEED
    )

    stats_rows = []

    total_small_cracks = 0
    total_generated = 0
    images_with_small_cracks = 0

    generated_by_size_bin = {
        "<0.1%": 0,
        "0.1-0.5%": 0,
    }

    for image_index, image_path in enumerate(
        image_files,
        start=1
    ):

        label_path = label_path_for_image(
            image_path,
            source_labels
        )

        if not label_path.exists():
            continue

        try:
            image = Image.open(
                image_path
            ).convert("RGB")

        except Exception as e:

            print(
                f"[WARNING] 无法读取图片："
                f"{image_path}"
                f" | {e}"
            )

            continue

        image_width, image_height = (
            image.size
        )

        annotations = read_yolo_labels(
            label_path,
            image_width,
            image_height
        )

        if not annotations:
            continue

        small_targets = [
            ann
            for ann in annotations
            if is_small_crack(
                ann,
                image_width,
                image_height
            )
        ]

        if not small_targets:
            continue

        images_with_small_cracks += 1
        total_small_cracks += len(
            small_targets
        )

        # ----------------------------------------------------
        # 最小目标优先
        # ----------------------------------------------------

        small_targets.sort(
            key=lambda ann: ann.area
        )

        selected_targets = (
            small_targets[
                :MAX_CROPS_PER_IMAGE
            ]
        )

        # ----------------------------------------------------
        # 如果想引入轻微随机性：
        # 当 small target 多于 2 个时，
        # 仍保留最小目标优先。
        # ----------------------------------------------------

        if (
            len(selected_targets)
            < MIN_CROPS_PER_IMAGE
        ):
            selected_targets = (
                small_targets[
                    :MIN_CROPS_PER_IMAGE
                ]
            )

        generated_for_image = 0

        for crop_number, target in enumerate(
            selected_targets,
            start=1
        ):

            crop_size = calculate_crop_size(
                target,
                image_width,
                image_height
            )

            crop_box = make_crop_box(
                target,
                image_width,
                image_height,
                crop_size
            )

            crop_annotations = (
                convert_annotations_to_crop(
                    annotations,
                    crop_box,
                    image_width,
                    image_height,
                    target
                )
            )

            # 如果 target 没有完整保留
            # 就放弃这个 crop。
            if crop_annotations is None:

                # 保险：
                # 再尝试一次更大的 crop
                retry_size = min(
                    max(
                        crop_size
                        + MIN_CONTEXT_PIXELS * 2,
                        crop_size * 1.25
                    ),
                    MAX_CROP_SIZE,
                    image_width,
                    image_height,
                )

                retry_size = int(
                    retry_size
                )

                crop_box = make_crop_box(
                    target,
                    image_width,
                    image_height,
                    retry_size
                )

                crop_annotations = (
                    convert_annotations_to_crop(
                        annotations,
                        crop_box,
                        image_width,
                        image_height,
                        target
                    )
                )

            if crop_annotations is None:
                continue

            crop_x1, crop_y1, crop_x2, crop_y2 = (
                crop_box
            )

            crop_width = (
                crop_x2
                - crop_x1
            )

            crop_height = (
                crop_y2
                - crop_y1
            )

            if (
                crop_width <= 10
                or crop_height <= 10
            ):
                continue

            # ------------------------------------------------
            # 裁剪
            # ------------------------------------------------

            crop = image.crop(
                (
                    crop_x1,
                    crop_y1,
                    crop_x2,
                    crop_y2
                )
            )

            # ------------------------------------------------
            # resize 到 640
            # ------------------------------------------------

            resized = crop.resize(
                (
                    640,
                    640
                ),
                Image.Resampling.LANCZOS
            )

            # ------------------------------------------------
            # 文件名
            # ------------------------------------------------

            output_stem = (
                f"{image_path.stem}"
                f"__exp9_scrop"
                f"{crop_number:02d}"
            )

            output_image = (
                dest_images
                / f"{output_stem}.jpg"
            )

            output_label = (
                dest_labels
                / f"{output_stem}.txt"
            )

            # JPEG
            resized.save(
                output_image,
                quality=95
            )

            write_yolo_labels(
                output_label,
                crop_annotations
            )

            total_generated += 1
            generated_for_image += 1

            # ------------------------------------------------
            # 尺寸区间
            # ------------------------------------------------

            area_frac = (
                target.area
                / (
                    image_width
                    * image_height
                )
            )

            if area_frac < 0.001:
                size_name = "<0.1%"
            else:
                size_name = "0.1-0.5%"

            generated_by_size_bin[
                size_name
            ] += 1

            # ------------------------------------------------
            # 统计
            # ------------------------------------------------

            target_area_in_crop = (
                target.area
                / (
                    crop_width
                    * crop_height
                )
            )

            stats_rows.append(
                {
                    "source_image":
                        image_path.name,

                    "generated_image":
                        output_image.name,

                    "target_area_frac_original":
                        area_frac,

                    "target_area_frac_crop":
                        target_area_in_crop,

                    "target_width_original":
                        target.width,

                    "target_height_original":
                        target.height,

                    "crop_x1":
                        crop_x1,

                    "crop_y1":
                        crop_y1,

                    "crop_x2":
                        crop_x2,

                    "crop_y2":
                        crop_y2,

                    "crop_width":
                        crop_width,

                    "crop_height":
                        crop_height,

                    "labels_in_crop":
                        len(crop_annotations),
                }
            )

        # ----------------------------------------------------
        # progress
        # ----------------------------------------------------

        if (
            image_index == 1
            or image_index % 100 == 0
            or image_index == len(image_files)
        ):

            print(
                f"[Train {image_index:4d}/"
                f"{len(image_files):4d}] "
                f"{image_path.name} | "
                f"small={len(small_targets)} | "
                f"generated={generated_for_image}"
            )

    return (
        stats_rows,
        total_small_cracks,
        total_generated,
        images_with_small_cracks,
        generated_by_size_bin,
    )


# ============================================================
# 19. 保存统计
# ============================================================

def save_stats(
    stats_rows
):

    output_csv = (
        OUTPUT_ROOT
        / "exp9_smallcrack_generation.csv"
    )

    if not stats_rows:
        output_csv.write_text(
            "",
            encoding="utf-8"
        )
        return output_csv

    fieldnames = list(
        stats_rows[0].keys()
    )

    with output_csv.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            stats_rows
        )

    return output_csv


# ============================================================
# 20. 数据集统计
# ============================================================

def count_split(
    split_root: Path
):

    image_dir = (
        split_root
        / "images"
    )

    label_dir = (
        split_root
        / "labels"
    )

    image_count = len(
        image_files_in(
            image_dir
        )
    )

    label_count = 0

    if label_dir.exists():

        label_count = len(
            list(
                label_dir.glob("*.txt")
            )
        )

    return (
        image_count,
        label_count
    )


# ============================================================
# 21. 生成 data.yaml
# ============================================================

def write_data_yaml():

    yaml_path = (
        OUTPUT_ROOT
        / "data.yaml"
    )

    text = f"""# Exp9 Small-Crack-Aware Dataset

path: {OUTPUT_ROOT.as_posix()}

train: train/images
val: valid/images
test: test/images

names:
  0: bird_drop
  1: cracked
  2: dusty
  3: panel

nc: 4
"""

    yaml_path.write_text(
        text,
        encoding="utf-8"
    )

    return yaml_path


# ============================================================
# 22. 创建输出目录
# ============================================================

def prepare_output():

    if not SOURCE_ROOT.exists():

        raise FileNotFoundError(
            "找不到源数据集：\n"
            f"{SOURCE_ROOT}"
        )

    if OUTPUT_ROOT.exists():

        if not OVERWRITE_OUTPUT:

            raise FileExistsError(
                "\nExp9 输出目录已经存在：\n"
                f"{OUTPUT_ROOT}\n\n"
                "为了避免误覆盖，请先删除该目录，"
                "或者把脚本顶部：\n"
                "OVERWRITE_OUTPUT = False\n"
                "改成：\n"
                "OVERWRITE_OUTPUT = True"
            )

        print(
            "[INFO] 删除已有 Exp9 输出目录..."
        )

        shutil.rmtree(
            OUTPUT_ROOT
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# 23. 验证 train / valid / test 是否存在
# ============================================================

def verify_source_dataset():

    print()
    print("=" * 90)
    print("检查源数据集")
    print("=" * 90)

    for split in SPLITS:

        split_root = (
            SOURCE_ROOT
            / split
        )

        images = (
            split_root
            / "images"
        )

        labels = (
            split_root
            / "labels"
        )

        print()
        print(
            f"{split}:"
        )

        print(
            f"  images = {images}"
        )

        print(
            f"  labels = {labels}"
        )

        if not images.exists():
            raise FileNotFoundError(
                f"不存在：{images}"
            )

        if not labels.exists():
            raise FileNotFoundError(
                f"不存在：{labels}"
            )


# ============================================================
# 24. 主程序
# ============================================================

def main():

    random.seed(
        RANDOM_SEED
    )

    print()
    print("=" * 100)
    print("Exp9 Small-Crack-Aware Dataset Generator")
    print("=" * 100)

    print()
    print(
        f"Source:"
    )

    print(
        SOURCE_ROOT
    )

    print()
    print(
        f"Output:"
    )

    print(
        OUTPUT_ROOT
    )

    print()
    print(
        f"Cracked class id:"
        f" {CRACKED_CLASS_ID}"
    )

    print(
        f"Small crack threshold:"
        f" < {SMALL_CRACK_AREA_FRAC * 100:.2f}%"
    )

    print(
        f"Max crops / image:"
        f" {MAX_CROPS_PER_IMAGE}"
    )

    print(
        f"Target area fraction in crop:"
        f" {TARGET_AREA_FRACTION * 100:.2f}%"
    )

    print()

    # --------------------------------------------------------
    # 检查
    # --------------------------------------------------------

    verify_source_dataset()

    prepare_output()

    # --------------------------------------------------------
    # 复制原始 valid/test/train
    # --------------------------------------------------------

    print()
    print("=" * 90)
    print("复制原始数据")
    print("=" * 90)

    copy_stats = {}

    for split in SPLITS:

        print()
        print(
            f"复制 {split}..."
        )

        images, labels = (
            copy_original_split(
                split,
                OUTPUT_ROOT
            )
        )

        copy_stats[
            split
        ] = {
            "images": images,
            "labels": labels,
        }

        print(
            f"  images={images}"
        )

        print(
            f"  labels={labels}"
        )

    # --------------------------------------------------------
    # 生成 small crack crops
    # --------------------------------------------------------

    print()
    print("=" * 90)
    print("生成 Exp9 Small-Crack Crops")
    print("=" * 90)

    (
        stats_rows,
        total_small_cracks,
        total_generated,
        images_with_small_cracks,
        generated_by_size_bin,
    ) = generate_training_crops(
        OUTPUT_ROOT
    )

    # --------------------------------------------------------
    # 保存统计
    # --------------------------------------------------------

    stats_csv = save_stats(
        stats_rows
    )

    # --------------------------------------------------------
    # data.yaml
    # --------------------------------------------------------

    data_yaml = write_data_yaml()

    # --------------------------------------------------------
    # 最终统计
    # --------------------------------------------------------

    print()
    print("=" * 100)
    print("Exp9 数据集统计")
    print("=" * 100)

    print()

    for split in SPLITS:

        images, labels = count_split(
            OUTPUT_ROOT
            / split
        )

        original_images = (
            copy_stats[split]["images"]
        )

        print(
            f"{split:<8}"
            f"images={images:<6}"
            f"labels={labels:<6}"
            f"original_images={original_images}"
        )

    print()
    print(
        f"含 small crack 的训练图片"
        f" = {images_with_small_cracks}"
    )

    print(
        f"small crack GT 总数"
        f" = {total_small_cracks}"
    )

    print(
        f"新增 crop 数量"
        f" = {total_generated}"
    )

    print()

    print(
        f"<0.1% 生成 crop"
        f" = {generated_by_size_bin['<0.1%']}"
    )

    print(
        f"0.1-0.5% 生成 crop"
        f" = {generated_by_size_bin['0.1-0.5%']}"
    )

    # --------------------------------------------------------
    # 最终输出路径
    # --------------------------------------------------------

    print()
    print("=" * 100)
    print("输出文件")
    print("=" * 100)

    print()
    print(
        "Dataset root:"
    )

    print(
        OUTPUT_ROOT
    )

    print()
    print(
        "data.yaml:"
    )

    print(
        data_yaml
    )

    print()
    print(
        "Generation CSV:"
    )

    print(
        stats_csv
    )

    print()
    print("=" * 100)
    print("Exp9 数据集生成完成")
    print("=" * 100)


if __name__ == "__main__":
    main()