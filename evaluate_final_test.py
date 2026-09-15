# -*- coding: utf-8 -*-
"""Independent test-set evaluation for Exp3 / Exp6 / Exp8.

Metric:
- cracked class only
- GT-level one-to-one greedy matching
- IoU >= 0.50 counts as hit
- prediction confidence kept at 0.001 for candidate analysis

Exp3: YOLOv8s, full image 640
Exp6: YOLOv8s, full image 1280
Exp8: Exp3 model + full 640 + 320 tiles (20% overlap), tile resized to 640,
      class-aware global NMS IoU 0.50

Results are written under runs/final_test_evaluation/.
"""

from pathlib import Path
import csv
import json

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO


PROJECT = Path(r"D:\Other\pv-defect-inspection-yolov8")
DATA_YAML = PROJECT / "dataset" / "processed" / "v1_clean" / "data.yaml"
TEST_IMAGES = PROJECT / "dataset" / "processed" / "v1_clean" / "test" / "images"
OUT_DIR = PROJECT / "runs" / "final_test_evaluation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXP3_MODEL = PROJECT / "runs" / "detect" / "runs" / "yolov8s_exp3_capacity" / "weights" / "best.pt"
EXP6_MODEL = PROJECT / "runs" / "detect" / "runs" / "yolov8s_exp6_1280-2" / "weights" / "best.pt"

IOU_THRESHOLD = 0.50
PRED_CONF = 0.001
DEVICE = 0 if torch.cuda.is_available() else "cpu"
TILE_SIZE = 320
OVERLAP = 0.20
STRIDE = int(TILE_SIZE * (1 - OVERLAP))
FULL_IMGSZ = 640
EXP6_IMGSZ = 1280
BATCH = 8
NMS_IOU = 0.50

SIZE_ORDER = ["<0.1%", "0.1%-0.5%", "0.5%-2%", "2%-5%", ">=5%"]


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = aa + ab - inter
    return inter / union if union > 0 else 0.0


def get_size_bin(area_frac):
    if area_frac < 0.001:
        return "<0.1%"
    if area_frac < 0.005:
        return "0.1%-0.5%"
    if area_frac < 0.02:
        return "0.5%-2%"
    if area_frac < 0.05:
        return "2%-5%"
    return ">=5%"


def make_positions(length, tile_size, stride):
    positions = []
    pos = 0
    while True:
        positions.append(pos)
        if pos + tile_size >= length:
            break
        next_pos = pos + stride
        if next_pos + tile_size > length:
            next_pos = length - tile_size
        if next_pos == pos:
            break
        pos = next_pos
    return sorted(set(positions))


def make_tiles(image):
    h, w = image.shape[:2]
    xs = make_positions(w, TILE_SIZE, STRIDE)
    ys = make_positions(h, TILE_SIZE, STRIDE)
    out = []
    for y in ys:
        for x in xs:
            tile = image[y:y + TILE_SIZE, x:x + TILE_SIZE]
            tile_resized = cv2.resize(tile, (FULL_IMGSZ, FULL_IMGSZ), interpolation=cv2.INTER_LINEAR)
            out.append({"image": tile_resized, "x": x, "y": y})
    return out


def class_id_from_yaml():
    with open(DATA_YAML, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    names = data["names"]
    if isinstance(names, dict):
        for k, v in names.items():
            if str(v).strip().lower() == "cracked":
                return int(k)
    else:
        for i, v in enumerate(names):
            if str(v).strip().lower() == "cracked":
                return i
    raise RuntimeError("data.yaml 中没有找到 cracked 类别")


def read_gt(image_path, cracked_id):
    label_path = image_path.parent.parent / "labels" / (image_path.stem + ".txt")
    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f"无法读取图片: {image_path}")
    h, w = img.shape[:2]
    boxes = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 5:
                continue
            cls = int(float(p[0]))
            if cls != cracked_id:
                continue
            cx, cy, bw, bh = map(float, p[1:5])
            x1 = (cx - bw / 2) * w
            y1 = (cy - bh / 2) * h
            x2 = (cx + bw / 2) * w
            y2 = (cy + bh / 2) * h
            boxes.append([x1, y1, x2, y2])
    return boxes, w, h


def infer_full(model, image, imgsz, image_name, source):
    result = model.predict(
        source=image,
        imgsz=imgsz,
        conf=PRED_CONF,
        iou=0.7,
        device=DEVICE,
        batch=1,
        verbose=False,
        save=False,
        max_det=100,
    )[0]
    preds = []
    if result.boxes is None or len(result.boxes) == 0:
        return preds
    boxes = result.boxes.xyxy.detach().cpu().numpy()
    confs = result.boxes.conf.detach().cpu().numpy()
    classes = result.boxes.cls.detach().cpu().numpy().astype(int)
    for box, conf, cls_id in zip(boxes, confs, classes):
        if cls_id == 1:
            preds.append({
                "image": image_name,
                "source": source,
                "box": [float(v) for v in box],
                "conf": float(conf),
            })
    return preds


def infer_hybrid(model, image, image_name):
    full = infer_full(model, image, FULL_IMGSZ, image_name, "full")
    tiles = make_tiles(image)
    results = model.predict(
        source=[t["image"] for t in tiles],
        imgsz=FULL_IMGSZ,
        conf=PRED_CONF,
        iou=0.7,
        device=DEVICE,
        batch=BATCH,
        verbose=False,
        save=False,
        max_det=100,
    )
    tile_preds = []
    scale = TILE_SIZE / FULL_IMGSZ
    h, w = image.shape[:2]
    for t, result in zip(tiles, results):
        if result.boxes is None or len(result.boxes) == 0:
            continue
        boxes = result.boxes.xyxy.detach().cpu().numpy()
        confs = result.boxes.conf.detach().cpu().numpy()
        classes = result.boxes.cls.detach().cpu().numpy().astype(int)
        for box, conf, cls_id in zip(boxes, confs, classes):
            if cls_id != 1:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            x1 = x1 * scale + t["x"]
            x2 = x2 * scale + t["x"]
            y1 = y1 * scale + t["y"]
            y2 = y2 * scale + t["y"]
            x1 = max(0.0, min(float(w), x1))
            x2 = max(0.0, min(float(w), x2))
            y1 = max(0.0, min(float(h), y1))
            y2 = max(0.0, min(float(h), y2))
            if x2 <= x1 or y2 <= y1:
                continue
            tile_preds.append({
                "image": image_name,
                "source": "tile",
                "box": [x1, y1, x2, y2],
                "conf": float(conf),
            })
    combined = full + tile_preds
    return global_nms(combined), len(tiles)


def global_nms(predictions):
    if not predictions:
        return []
    boxes = np.array([p["box"] for p in predictions], dtype=np.float32)
    scores = np.array([p["conf"] for p in predictions], dtype=np.float32)
    xywh = boxes.copy()
    xywh[:, 2] -= xywh[:, 0]
    xywh[:, 3] -= xywh[:, 1]
    indices = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), PRED_CONF, NMS_IOU)
    if len(indices) == 0:
        return []
    indices = np.array(indices).reshape(-1)
    return [predictions[int(i)] for i in indices]


def one_to_one(gt_boxes, predictions):
    if not gt_boxes:
        return []
    if not predictions:
        return [{"hit": False, "best_iou": 0.0, "conf": 0.0} for _ in gt_boxes]
    pairs = []
    for gi, gt in enumerate(gt_boxes):
        for pi, pred in enumerate(predictions):
            iou = box_iou(gt, pred["box"])
            if iou > 0:
                pairs.append((iou, gi, pi))
    pairs.sort(key=lambda x: x[0], reverse=True)
    used_gt = set()
    used_pred = set()
    out = [{"hit": False, "best_iou": 0.0, "conf": 0.0} for _ in gt_boxes]
    for iou, gi, pi in pairs:
        if gi in used_gt or pi in used_pred or iou < IOU_THRESHOLD:
            continue
        used_gt.add(gi)
        used_pred.add(pi)
        out[gi] = {"hit": True, "best_iou": float(iou), "conf": float(predictions[pi]["conf"])}
    for gi in range(len(gt_boxes)):
        if out[gi]["hit"]:
            continue
        best = 0.0
        best_conf = 0.0
        for pred in predictions:
            iou = box_iou(gt_boxes[gi], pred["box"])
            if iou > best:
                best = iou
                best_conf = pred["conf"]
        out[gi]["best_iou"] = float(best)
        out[gi]["conf"] = float(best_conf)
    return out


def main():
    print("=" * 80)
    print("FINAL TEST EVALUATION: Exp3 vs Exp6 vs Exp8")
    print("=" * 80)
    print("Test images:", TEST_IMAGES)
    print("Device:", DEVICE)
    print("Cracked IoU threshold:", IOU_THRESHOLD)
    print("Candidate confidence:", PRED_CONF)
    print()

    for p in [EXP3_MODEL, EXP6_MODEL, DATA_YAML, TEST_IMAGES]:
        if not p.exists():
            raise FileNotFoundError(str(p))

    cracked_id = class_id_from_yaml()
    image_files = sorted([p for p in TEST_IMAGES.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])
    print("Test images:", len(image_files))
    print("cracked id:", cracked_id)

    models = {
        "Exp3": (YOLO(str(EXP3_MODEL)), "full640"),
        "Exp6": (YOLO(str(EXP6_MODEL)), "full1280"),
        "Exp8": (YOLO(str(EXP3_MODEL)), "hybrid"),
    }

    rows = []
    pred_cache = {"Exp3": [], "Exp6": [], "Exp8": []}
    tile_total = 0
    gt_total = 0

    for idx, image_path in enumerate(image_files, start=1):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        gt_boxes, w, h = read_gt(image_path, cracked_id)
        gt_total += len(gt_boxes)
        image_name = image_path.name
        all_results = {}

        all_results["Exp3"] = models["Exp3"][0].predict(source=image, imgsz=FULL_IMGSZ, conf=PRED_CONF, iou=0.7, device=DEVICE, batch=1, verbose=False, save=False, max_det=100)[0]
        all_results["Exp6"] = models["Exp6"][0].predict(source=image, imgsz=EXP6_IMGSZ, conf=PRED_CONF, iou=0.7, device=DEVICE, batch=1, verbose=False, save=False, max_det=100)[0]
        exp8_preds, ntiles = infer_hybrid(models["Exp8"][0], image, image_name)
        tile_total += ntiles

        def unpack(result, source):
            out = []
            if result.boxes is None or len(result.boxes) == 0:
                return out
            boxes = result.boxes.xyxy.detach().cpu().numpy()
            confs = result.boxes.conf.detach().cpu().numpy()
            classes = result.boxes.cls.detach().cpu().numpy().astype(int)
            for box, conf, cls_id in zip(boxes, confs, classes):
                if cls_id == cracked_id:
                    out.append({"image": image_name, "source": source, "box": [float(v) for v in box], "conf": float(conf)})
            return out

        pred_sets = {
            "Exp3": unpack(all_results["Exp3"], "full"),
            "Exp6": unpack(all_results["Exp6"], "full"),
            "Exp8": exp8_preds,
        }

        for method, preds in pred_sets.items():
            pred_cache[method].extend([
                {"image": image_name, "source": p["source"], "x1": p["box"][0], "y1": p["box"][1], "x2": p["box"][2], "y2": p["box"][3], "conf": p["conf"]}
                for p in preds
            ])
            matches = one_to_one(gt_boxes, preds)
            for gi, gt in enumerate(gt_boxes):
                bw = max(0.0, gt[2] - gt[0])
                bh = max(0.0, gt[3] - gt[1])
                area_frac = (bw * bh) / max(1.0, w * h)
                m = matches[gi]
                rows.append({
                    "image": image_name,
                    "gt_index": gi,
                    "gt_w_px": bw,
                    "gt_h_px": bh,
                    "gt_area_frac": area_frac,
                    "size_bin": get_size_bin(area_frac),
                    "method": method,
                    "best_iou": m["best_iou"],
                    "best_conf": m["conf"],
                    "hit": int(m["hit"]),
                })

        if idx % 50 == 0 or idx == len(image_files):
            print(f"[{idx}/{len(image_files)}] GT={gt_total} tiles={tile_total}")

    per_gt = pd.DataFrame(rows)
    per_gt.to_csv(OUT_DIR / "per_gt_final_test.csv", index=False, encoding="utf-8-sig")

    summary_rows = []
    for method in ["Exp3", "Exp6", "Exp8"]:
        d = per_gt[per_gt["method"] == method]
        hit = int(d["hit"].sum())
        total = len(d)
        summary_rows.append({"method": method, "hit": hit, "total_gt": total, "recall": hit / total if total else 0.0})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "final_test_summary.csv", index=False, encoding="utf-8-sig")

    size_rows = []
    for method in ["Exp3", "Exp6", "Exp8"]:
        d = per_gt[per_gt["method"] == method]
        for size_bin in SIZE_ORDER:
            g = d[d["size_bin"] == size_bin]
            size_rows.append({
                "method": method,
                "size_bin": size_bin,
                "hit": int(g["hit"].sum()),
                "total_gt": len(g),
                "recall": float(g["hit"].mean()) if len(g) else 0.0,
            })
    pd.DataFrame(size_rows).to_csv(OUT_DIR / "final_test_recall_by_size.csv", index=False, encoding="utf-8-sig")

    for method, preds in pred_cache.items():
        with open(OUT_DIR / f"predictions_{method}.json", "w", encoding="utf-8") as f:
            json.dump(preds, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print("FINAL TEST SUMMARY")
    print("=" * 80)
    print(summary.to_string(index=False))
    print("\nFiles:")
    print(OUT_DIR / "final_test_summary.csv")
    print(OUT_DIR / "final_test_recall_by_size.csv")
    print(OUT_DIR / "per_gt_final_test.csv")
    print("=" * 80)


if __name__ == "__main__":
    main()
