# -*- coding: utf-8 -*-
"""Independent Test GT-level cracked diagnostics: Exp3 / Exp6 / Exp8.

This is NOT Ultralytics' standard P/R/mAP evaluation.
Protocol retained from historical evaluate_final_test.py:
- cracked only; GT-level greedy one-to-one IoU matching (IoU >= 0.50)
- model conf=0.001, iou=0.7, max_det=100
- Exp3 full 640, Exp6 full 1280
- Exp8 Exp3 full 640 + 320px overlapping tiles (20% overlap), class-aware NMS=0.50

The default output directory is intentionally NEW so historical results are not overwritten.
"""

import argparse
import gc
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

from common.batching import batched
from common.imageio import imread_unicode

PROJECT = Path(__file__).resolve().parent
DEFAULT_DATA = PROJECT / 'dataset' / 'processed' / 'v1_clean' / 'data.yaml'
DEFAULT_TEST = PROJECT / 'dataset' / 'processed' / 'v1_clean' / 'test' / 'images'
DEFAULT_EXP3 = PROJECT / 'runs' / 'detect' / 'runs' / 'yolov8s_exp3_capacity' / 'weights' / 'best.pt'
DEFAULT_EXP6 = PROJECT / 'runs' / 'detect' / 'runs' / 'yolov8s_exp6_1280-2' / 'weights' / 'best.pt'
DEFAULT_OUT = PROJECT / 'runs' / 'final_test_evaluation_portability_check'

IOU_THRESHOLD = 0.50
PRED_CONF = 0.001
NMS_IOU = 0.50
TILE_SIZE = 320
OVERLAP = 0.20
STRIDE = int(TILE_SIZE * (1 - OVERLAP))
FULL_IMGSZ = 640
EXP6_IMGSZ = 1280
SIZE_ORDER = ['<0.1%', '0.1%-0.5%', '0.5%-2%', '2%-5%', '>=5%']
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2-x1) * max(0.0, y2-y1)
    aa = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    ab = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    union = aa + ab - inter
    return inter / union if union > 0 else 0.0


def get_size_bin(area_frac):
    if area_frac < 0.001:
        return '<0.1%'
    if area_frac < 0.005:
        return '0.1%-0.5%'
    if area_frac < 0.02:
        return '0.5%-2%'
    if area_frac < 0.05:
        return '2%-5%'
    return '>=5%'


def make_positions(length, tile_size=TILE_SIZE, stride=STRIDE):
    if length <= 0 or tile_size <= 0 or stride <= 0:
        raise ValueError('Image size, tile size, and stride must be positive')
    if length <= tile_size:
        return [0]
    positions = [0]
    while positions[-1] + tile_size < length:
        nxt = min(positions[-1] + stride, length - tile_size)
        if nxt == positions[-1]:
            break
        positions.append(nxt)
    return positions


def make_tiles(image):
    """Yield 320px tiles one at a time.

    Streaming keeps peak memory at a single tile. An 8000x6000 photo yields
    744 tiles, which as resized arrays would cost roughly 870 MB.
    """
    h, w = image.shape[:2]
    for y in make_positions(h):
        for x in make_positions(w):
            tile = image[y:y + TILE_SIZE, x:x + TILE_SIZE]
            th, tw = tile.shape[:2]
            if th <= 0 or tw <= 0:
                raise RuntimeError(f'Empty tile at ({x},{y})')
            yield {
                'image': cv2.resize(tile, (FULL_IMGSZ, FULL_IMGSZ), interpolation=cv2.INTER_LINEAR),
                'x': x, 'y': y, 'tile_w': tw, 'tile_h': th,
            }


def class_id_from_yaml(data_yaml):
    with data_yaml.open('r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    names = data['names']
    iterator = names.items() if isinstance(names, dict) else enumerate(names)
    for k, name in iterator:
        if str(name).strip().lower() == 'cracked':
            return int(k)
    raise RuntimeError(f'Cannot find cracked class in {data_yaml}')


def read_gt(image_path, cracked_id, shape=None):
    label_path = image_path.parent.parent / 'labels' / (image_path.stem + '.txt')
    if shape is None:
        image = imread_unicode(image_path)
        if image is None:
            raise RuntimeError(f'Cannot read image: {image_path}')
        h, w = image.shape[:2]
    else:
        h, w = shape
    if not label_path.exists():
        raise FileNotFoundError(f'Label file is missing (not treated as empty): {label_path}')
    boxes = []
    with label_path.open('r', encoding='utf-8') as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 5:
                continue
            cls = int(float(p[0]))
            if cls != cracked_id:
                continue
            cx, cy, bw, bh = map(float, p[1:5])
            boxes.append([(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h])
    return boxes, w, h


def unpack(result, image_name, source, cracked_id):
    out = []
    if result.boxes is None or len(result.boxes) == 0:
        return out
    boxes = result.boxes.xyxy.detach().cpu().numpy()
    confs = result.boxes.conf.detach().cpu().numpy()
    classes = result.boxes.cls.detach().cpu().numpy().astype(int)
    for box, conf, cls_id in zip(boxes, confs, classes):
        if cls_id == cracked_id:
            out.append({'image': image_name, 'source': source,
                        'box': [float(v) for v in box], 'conf': float(conf)})
    return out


def predict_full_result(model, image, imgsz, device):
    return model.predict(source=image, imgsz=imgsz, conf=PRED_CONF, iou=0.7,
                         device=device, batch=1, verbose=False, save=False, max_det=100)[0]


def global_nms(predictions):
    if not predictions:
        return []
    boxes = np.array([p['box'] for p in predictions], dtype=np.float32)
    scores = np.array([p['conf'] for p in predictions], dtype=np.float32)
    xywh = boxes.copy()
    xywh[:, 2] -= xywh[:, 0]
    xywh[:, 3] -= xywh[:, 1]
    indices = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), PRED_CONF, NMS_IOU)
    if len(indices) == 0:
        return []
    return [predictions[int(i)] for i in np.array(indices).reshape(-1)]


def infer_hybrid(model, image, image_name, cracked_id, device, batch):
    h, w = image.shape[:2]
    full = unpack(predict_full_result(model, image, FULL_IMGSZ, device), image_name, 'full', cracked_id)
    tile_preds = []
    tile_count = 0
    # Stream tiles through fixed-size chunks: only the predictions accumulate.
    for group in batched(make_tiles(image), batch):
        results = model.predict(source=[t['image'] for t in group], imgsz=FULL_IMGSZ,
                                conf=PRED_CONF, iou=0.7, device=device, batch=batch,
                                verbose=False, save=False, max_det=100)
        if len(results) != len(group):
            raise RuntimeError('Number of tile results differs from number of tiles')
        for t, result in zip(group, results):
            scale_x = t['tile_w'] / FULL_IMGSZ
            scale_y = t['tile_h'] / FULL_IMGSZ
            for p in unpack(result, image_name, 'tile', cracked_id):
                x1, y1, x2, y2 = p['box']
                x1 = max(0.0, min(float(w), x1*scale_x + t['x']))
                x2 = max(0.0, min(float(w), x2*scale_x + t['x']))
                y1 = max(0.0, min(float(h), y1*scale_y + t['y']))
                y2 = max(0.0, min(float(h), y2*scale_y + t['y']))
                if x2 <= x1 or y2 <= y1:
                    continue
                p['box'] = [x1, y1, x2, y2]
                tile_preds.append(p)
        tile_count += len(group)
    return global_nms(full + tile_preds), tile_count


def one_to_one(gt_boxes, predictions):
    if not gt_boxes:
        return []
    if not predictions:
        return [{'hit': False, 'best_iou': 0.0, 'conf': 0.0} for _ in gt_boxes]
    pairs = []
    for gi, gt in enumerate(gt_boxes):
        for pi, pred in enumerate(predictions):
            iou = box_iou(gt, pred['box'])
            if iou > 0:
                pairs.append((iou, gi, pi))
    pairs.sort(key=lambda x: x[0], reverse=True)
    used_gt, used_pred = set(), set()
    out = [{'hit': False, 'best_iou': 0.0, 'conf': 0.0} for _ in gt_boxes]
    for iou, gi, pi in pairs:
        if gi in used_gt or pi in used_pred or iou < IOU_THRESHOLD:
            continue
        used_gt.add(gi)
        used_pred.add(pi)
        out[gi] = {'hit': True, 'best_iou': float(iou), 'conf': float(predictions[pi]['conf'])}
    for gi in range(len(gt_boxes)):
        if out[gi]['hit']:
            continue
        best, best_conf = 0.0, 0.0
        for pred in predictions:
            iou = box_iou(gt_boxes[gi], pred['box'])
            if iou > best:
                best, best_conf = iou, pred['conf']
        out[gi]['best_iou'] = float(best)
        out[gi]['conf'] = float(best_conf)
    return out


def cli():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA, help='data.yaml with class names')
    parser.add_argument('--test-images', type=Path, default=DEFAULT_TEST, help='Test/images directory')
    parser.add_argument('--exp3-model', type=Path, default=DEFAULT_EXP3)
    parser.add_argument('--exp6-model', type=Path, default=DEFAULT_EXP6)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--device', type=str, default='0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--limit', type=int, default=0, help='0=all images; positive integer=first N for smoke test')
    return parser.parse_args()


def main():
    args = cli()
    if args.batch <= 0 or args.limit < 0:
        raise ValueError('--batch must be positive; --limit must be non-negative')
    for p in (args.data, args.test_images, args.exp3_model, args.exp6_model):
        if not p.exists():
            raise FileNotFoundError(p)
    images = sorted(p for p in args.test_images.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if args.limit:
        images = images[:args.limit]
    if not images:
        raise RuntimeError(f'No test images found: {args.test_images}')
    cracked_id = class_id_from_yaml(args.data)
    print('GT-level independent Test diagnostic (NOT standard Ultralytics metrics)')
    print('Device:', args.device, '| Cracked class ID:', cracked_id)
    print('Images:', len(images), '| Output:', args.output)
    # Phase 1 - Exp3 full + Exp8 hybrid. Keep only Exp3 in memory.
    exp3 = YOLO(str(args.exp3_model))
    captures = []
    for idx, image_path in enumerate(images, 1):
        image = imread_unicode(image_path)
        if image is None:
            raise RuntimeError(f'Cannot read test image: {image_path}')
        gt_boxes, w, h = read_gt(image_path, cracked_id, image.shape[:2])
        name = image_path.name
        exp3_result = predict_full_result(exp3, image, FULL_IMGSZ, args.device)
        exp8_preds, tile_count = infer_hybrid(exp3, image, name, cracked_id, args.device, args.batch)
        captures.append({
            'name': name, 'gt_boxes': gt_boxes, 'w': w, 'h': h,
            'tile_count': tile_count,
            'Exp3': unpack(exp3_result, name, 'full', cracked_id),
            'Exp8': exp8_preds,
        })
        if idx % 50 == 0 or idx == len(images):
            tiles = sum(c['tile_count'] for c in captures)
            print(f'[{idx}/{len(images)}] Exp3+Exp8 done: tiles={tiles}')
    del exp3
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Phase 2 - Exp6 at 1280, started only after Exp3 has been released.
    exp6 = YOLO(str(args.exp6_model))
    for idx, cap in enumerate(captures, 1):
        image = imread_unicode(args.test_images / cap['name'])
        if image is None:
            raise RuntimeError(f'Cannot read test image: {cap["name"]}')
        exp6_result = predict_full_result(exp6, image, EXP6_IMGSZ, args.device)
        cap['Exp6'] = unpack(exp6_result, cap['name'], 'full', cracked_id)
        if idx % 50 == 0 or idx == len(images):
            print(f'[{idx}/{len(images)}] Exp6 done')
    del exp6
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Phase 3 - pair predictions against the same GT and build the report.
    rows, pred_cache = [], {'Exp3': [], 'Exp6': [], 'Exp8': []}
    tile_total, gt_total = 0, 0
    for cap in captures:
        name, gt_boxes, w, h = cap['name'], cap['gt_boxes'], cap['w'], cap['h']
        gt_total += len(gt_boxes)
        tile_total += cap['tile_count']
        pred_sets = {'Exp3': cap['Exp3'], 'Exp6': cap['Exp6'], 'Exp8': cap['Exp8']}
        for method, preds in pred_sets.items():
            pred_cache[method].extend({
                'image': name, 'source': p['source'],
                'x1': p['box'][0], 'y1': p['box'][1], 'x2': p['box'][2], 'y2': p['box'][3], 'conf': p['conf'],
            } for p in preds)
            matches = one_to_one(gt_boxes, preds)
            for gi, gt in enumerate(gt_boxes):
                bw, bh = max(0.0, gt[2]-gt[0]), max(0.0, gt[3]-gt[1])
                area_frac = (bw*bh)/max(1.0, w*h)
                m = matches[gi]
                rows.append({'image': name, 'gt_index': gi, 'gt_w_px': bw, 'gt_h_px': bh,
                             'gt_area_frac': area_frac, 'size_bin': get_size_bin(area_frac),
                             'method': method, 'best_iou': m['best_iou'], 'best_conf': m['conf'], 'hit': int(m['hit'])})
    per_gt = pd.DataFrame(rows, columns=['image', 'gt_index', 'gt_w_px', 'gt_h_px', 'gt_area_frac',
                                         'size_bin', 'method', 'best_iou', 'best_conf', 'hit'])
    if per_gt.empty:
        raise RuntimeError('No cracked GT found in selected images; cannot calculate diagnostic recall')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    per_gt.to_csv(out / 'per_gt_final_test.csv', index=False, encoding='utf-8-sig')
    summary_rows, size_rows = [], []
    for method in ('Exp3', 'Exp6', 'Exp8'):
        d = per_gt[per_gt['method'] == method]
        hit, total = int(d['hit'].sum()), len(d)
        summary_rows.append({'method': method, 'hit': hit, 'total_gt': total, 'recall': hit / total if total else 0.0})
        for size_bin in SIZE_ORDER:
            group = d[d['size_bin'] == size_bin]
            size_rows.append({'method': method, 'size_bin': size_bin, 'hit': int(group['hit'].sum()),
                              'total_gt': len(group), 'recall': float(group['hit'].mean()) if len(group) else 0.0})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / 'final_test_summary.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(size_rows).to_csv(out / 'final_test_recall_by_size.csv', index=False, encoding='utf-8-sig')
    for method, preds in pred_cache.items():
        with (out / f'predictions_{method}.json').open('w', encoding='utf-8') as f:
            json.dump(preds, f, ensure_ascii=False, indent=2)
    metadata = {'protocol': 'GT-level one-to-one greedy matching; NOT Ultralytics standard metrics',
                'iou_threshold': IOU_THRESHOLD, 'candidate_confidence': PRED_CONF,
                'nms_iou': NMS_IOU, 'cracked_id': cracked_id, 'image_count': len(images),
                'limit': args.limit, 'exp3_model': str(args.exp3_model.resolve()),
                'exp6_model': str(args.exp6_model.resolve()), 'data_yaml': str(args.data.resolve())}
    with (out / 'evaluation_metadata.json').open('w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print('\nFINAL TEST GT-LEVEL DIAGNOSTIC SUMMARY')
    print(summary.to_string(index=False))
    print('\nSaved to:', out)


if __name__ == '__main__':
    main()
