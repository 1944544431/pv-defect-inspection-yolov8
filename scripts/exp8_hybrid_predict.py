from pathlib import Path
import os
import csv
import json
import cv2
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
MODEL_PATH = os.path.join(PROJECT_ROOT, r"runs\detect\runs\yolov8s_exp3_capacity\weights\best.pt")
IMAGE_DIR = os.path.join(PROJECT_ROOT, r"dataset\processed\v1_clean\valid\images")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, r"runs\detect\runs\yolov8s_exp8_hybrid")

TILE_SIZE = 320
OVERLAP = 0.20
STRIDE = int(TILE_SIZE * (1 - OVERLAP))
IMGSZ = 640
CONF = 0.001
NMS_IOU = 0.50
DEVICE = 0
BATCH = 8


def positions(length):
    out, pos = [], 0
    while True:
        out.append(pos)
        if pos + TILE_SIZE >= length:
            break
        nxt = min(pos + STRIDE, length - TILE_SIZE)
        if nxt == pos:
            break
        pos = nxt
    return sorted(set(out))


def make_tiles(image):
    h, w = image.shape[:2]
    out = []
    for y in positions(h):
        for x in positions(w):
            tile = cv2.resize(image[y:y+TILE_SIZE, x:x+TILE_SIZE], (IMGSZ, IMGSZ), interpolation=cv2.INTER_LINEAR)
            out.append((tile, x, y))
    return out


def nms(preds):
    if not preds:
        return []
    result = []
    for cls in sorted(set(int(p["class_id"]) for p in preds)):
        cur = [p for p in preds if int(p["class_id"]) == cls]
        boxes = np.array([[p["x1"], p["y1"], p["x2"], p["y2"]] for p in cur], np.float32)
        scores = np.array([p["conf"] for p in cur], np.float32)
        xywh = boxes.copy(); xywh[:, 2] -= xywh[:, 0]; xywh[:, 3] -= xywh[:, 1]
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), CONF, NMS_IOU)
        for i in np.array(idx).reshape(-1) if len(idx) else []:
            result.append(cur[int(i)])
    return result


def full_predict(model, image, name):
    r = model.predict(image, imgsz=IMGSZ, conf=CONF, device=DEVICE, verbose=False)[0]
    out = []
    if r.boxes is None:
        return out
    for box, conf, cls in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
        x1, y1, x2, y2 = box
        out.append({"image": name, "source": "full", "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2), "conf": float(conf), "class_id": int(cls)})
    return out


def tile_predict(model, image, name):
    h, w = image.shape[:2]
    tiles = make_tiles(image)
    results = model.predict([t[0] for t in tiles], imgsz=IMGSZ, conf=CONF, device=DEVICE, batch=BATCH, verbose=False)
    out = []
    scale = TILE_SIZE / IMGSZ
    for (tile, tx, ty), r in zip(tiles, results):
        if r.boxes is None:
            continue
        for box, conf, cls in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            x1, y1, x2, y2 = box
            x1, x2 = x1 * scale + tx, x2 * scale + tx
            y1, y2 = y1 * scale + ty, y2 * scale + ty
            x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
            y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
            if x2 > x1 and y2 > y1:
                out.append({"image": name, "source": "tile", "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2), "conf": float(conf), "class_id": int(cls)})
    return out


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model = YOLO(MODEL_PATH)
    files = sorted(f for f in os.listdir(IMAGE_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
    all_preds = []
    for i, name in enumerate(files, 1):
        image = cv2.imread(os.path.join(IMAGE_DIR, name))
        if image is None:
            continue
        final = nms(full_predict(model, image, name) + tile_predict(model, image, name))
        all_preds.extend(final)
        if i % 50 == 0 or i == len(files):
            print(f"[{i}/{len(files)}] predictions={len(all_preds)}")
    with open(os.path.join(OUTPUT_DIR, "predictions.json"), "w", encoding="utf-8") as f:
        json.dump(all_preds, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUTPUT_DIR, "predictions.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "source", "x1", "y1", "x2", "y2", "conf", "class_id"])
        w.writeheader(); w.writerows(all_preds)
    print(f"Images: {len(files)}; tiles: {len(files) * 9}; predictions: {len(all_preds)}")


if __name__ == "__main__":
    main()
