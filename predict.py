# -*- coding: utf-8 -*-
"""YOLOv8 photovoltaic defect inference: full-image, tiled, or hybrid.

Full-image is the default and matches the inference *mode* of the standard
Exp10 evaluation. This script is a demonstration tool, not an mAP evaluator.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from common.batching import batched

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_ROOT / 'runs' / 'detect' / 'runs' / 'yolov8s_exp10_hard5' / 'weights' / 'best.pt'
DEFAULT_OUTPUT = PROJECT_ROOT / 'prediction_results'
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
CSV_FIELDS = ['image', 'source', 'x1', 'y1', 'x2', 'y2', 'conf', 'class_id']


def make_positions(length, tile_size, stride):
    """Return nonnegative start coordinates, including the right/bottom edge."""
    if length <= 0 or tile_size <= 0 or stride <= 0:
        raise ValueError('length, tile_size and stride must be positive')
    if length <= tile_size:
        return [0]
    end = length - tile_size
    return sorted(set(list(range(0, end + 1, stride)) + [end]))


def imread_unicode(path):
    """Read an image even when the path contains non-ASCII characters.

    ``cv2.imread`` resolves paths through the Windows ANSI code page, so a
    Chinese folder name returns None instead of raising. Decoding through
    ``np.fromfile`` avoids that, and does not depend on any import side effect.
    """
    try:
        buffer = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buffer.size == 0:
        return None
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def imwrite_unicode(path, image):
    """Write an image even when the path contains non-ASCII characters."""
    path = Path(path)
    extension = path.suffix.lower() or '.png'
    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        return False
    try:
        encoded.tofile(str(path))
    except OSError:
        return False
    return True


def make_tiles(image, tile_size=320, overlap=0.20, imgsz=640):
    """Yield tiles one at a time instead of returning a list.

    A 8000x6000 photo produces 744 tiles; materialising them as resized
    uint8 arrays costs roughly 870 MB. Yielding keeps peak memory at a single
    tile plus whatever the caller's batch holds.
    """
    if not (0 <= overlap < 1):
        raise ValueError('overlap must be in [0,1)')
    if tile_size <= 0 or imgsz <= 0:
        raise ValueError('tile_size and imgsz must be positive')
    stride = max(1, int(tile_size * (1 - overlap)))
    h, w = image.shape[:2]
    for y in make_positions(h, tile_size, stride):
        for x in make_positions(w, tile_size, stride):
            crop = image[y:y + tile_size, x:x + tile_size]
            ch, cw = crop.shape[:2]
            if ch == 0 or cw == 0:
                continue
            yield {'image': cv2.resize(crop, (imgsz, imgsz)),
                   'x': x, 'y': y, 'tile_w': cw, 'tile_h': ch}


def class_aware_nms(predictions, conf_threshold=0.25, iou_threshold=0.50):
    selected = []
    for cls_id in sorted({p['class_id'] for p in predictions}):
        group = [p for p in predictions if p['class_id'] == cls_id and p['conf'] >= conf_threshold]
        if not group:
            continue
        boxes = [[float(p['x1']), float(p['y1']), float(p['x2'] - p['x1']),
                  float(p['y2'] - p['y1'])] for p in group]
        scores = [float(p['conf']) for p in group]
        indices = cv2.dnn.NMSBoxes(boxes, scores, conf_threshold, iou_threshold)
        for idx in np.asarray(indices).reshape(-1):
            selected.append(group[int(idx)])
    return sorted(selected, key=lambda p: p['conf'], reverse=True)


def unpack_result(result, name, source, offset_x=0, offset_y=0,
                  scale_x=1.0, scale_y=1.0, original_shape=None):
    out = []
    if result.boxes is None or len(result.boxes) == 0:
        return out
    h, w = original_shape if original_shape is not None else (None, None)
    xyxy = result.boxes.xyxy.detach().cpu().numpy()
    scores = result.boxes.conf.detach().cpu().numpy()
    classes = result.boxes.cls.detach().cpu().numpy().astype(int)
    for (x1, y1, x2, y2), score, cls_id in zip(xyxy, scores, classes):
        x1, x2 = x1 * scale_x + offset_x, x2 * scale_x + offset_x
        y1, y2 = y1 * scale_y + offset_y, y2 * scale_y + offset_y
        if w is not None:
            x1, x2 = np.clip([x1, x2], 0, w)
            y1, y2 = np.clip([y1, y2], 0, h)
        if x2 <= x1 or y2 <= y1:
            continue
        out.append({'image': name, 'source': source, 'x1': float(x1), 'y1': float(y1),
                    'x2': float(x2), 'y2': float(y2), 'conf': float(score),
                    'class_id': int(cls_id)})
    return out


def collect_images(source):
    source = Path(source)
    if source.is_file():
        if source.suffix.lower() not in IMAGE_EXTS:
            raise ValueError(f'Unsupported image extension: {source}')
        return [source]
    if source.is_dir():
        files = sorted(p for p in source.iterdir()
                       if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not files:
            raise ValueError(f'No supported images in: {source}')
        return files
    raise FileNotFoundError(f'Image or folder not found: {source}')


def ensure_safe_output(source, output):
    """Refuse an output directory that would overwrite or pollute the inputs.

    Annotated copies are written as ``output / path.name``, so an output that
    resolves to the source folder silently replaces the original images. That
    is unrecoverable, hence the hard refusal instead of a warning.
    """
    source = Path(source).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if source.is_file():
        if output / source.name == source:
            raise SystemExit(
                f'Refusing to write over the input image: {source}\n'
                "Choose an --output directory other than the image's own folder.")
        return output
    if output == source:
        raise SystemExit(
            f'Refusing to use the input directory as --output: {output}\n'
            'Annotated copies would overwrite the originals.')
    if source in output.parents:
        raise SystemExit(
            f'Refusing to write inside the input directory: {output}\n'
            'Choose an --output directory outside --source.')
    if output in source.parents:
        raise SystemExit(
            f'Refusing to use a parent of the input directory as --output: {output}')
    return output


def draw_predictions(image, predictions, names):
    result = image.copy()
    for p in predictions:
        x1, y1, x2, y2 = [int(round(p[k])) for k in ('x1', 'y1', 'x2', 'y2')]
        label = f"{names.get(p['class_id'], str(p['class_id']))} {p['conf']:.2f}"
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(y1 - 6, th + 4)
        cv2.rectangle(result, (x1, ty - th - 4), (x1 + tw + 4, ty), (0, 255, 0), -1)
        cv2.putText(result, label, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return result


def predict_image(model, image, name, args):
    predictions = []
    h, w = image.shape[:2]
    # Ultralytics >= 8.4.2 renamed the deprecated `half` flag to `quantize`.
    precision = {'quantize': 16} if args.fp16 else {}
    if args.mode in ('full', 'hybrid'):
        result = model.predict(source=image, imgsz=args.imgsz, conf=args.conf,
                               device=args.device, verbose=False, **precision)[0]
        predictions += unpack_result(result, name, 'full', original_shape=(h, w))
    if args.mode in ('tile', 'hybrid'):
        # Tiles are streamed: make_tiles yields one at a time and ``batched``
        # holds at most args.batch of them, so peak memory no longer scales
        # with the image size.
        tiles = make_tiles(image, args.tile_size, args.overlap, args.imgsz)
        for group in batched(tiles, args.batch):
            results = model.predict(source=[t['image'] for t in group],
                                    imgsz=args.imgsz, conf=args.conf, device=args.device,
                                    batch=args.batch, verbose=False, **precision)
            if len(results) != len(group):
                raise RuntimeError('Tile prediction count does not match input count')
            for t, res in zip(group, results):
                predictions += unpack_result(res, name, 'tile', t['x'], t['y'],
                                             t['tile_w'] / args.imgsz,
                                             t['tile_h'] / args.imgsz, (h, w))
    return class_aware_nms(predictions, args.conf, args.nms_iou)


def parse_args():
    parser = argparse.ArgumentParser(description='PV defect YOLOv8 image inference')
    parser.add_argument('--model', default=str(DEFAULT_MODEL), help='Path to .pt model weights')
    parser.add_argument('--source', required=True, help='Image or folder of images')
    parser.add_argument('--output', default=str(DEFAULT_OUTPUT), help='Output directory')
    parser.add_argument('--mode', choices=('full', 'tile', 'hybrid'), default='full',
                        help='full is the default; tile/hybrid are exploratory')
    parser.add_argument('--device', default='0', help='GPU index (0) or cpu')
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--batch', type=int, default=8,
                        help='Tiles per forward pass in tile/hybrid mode (full mode is one image per pass)')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--tile-size', type=int, default=320)
    parser.add_argument('--overlap', type=float, default=0.20)
    parser.add_argument('--nms-iou', type=float, default=0.50)
    parser.add_argument('--fp16', action='store_true',
                        help='FP16 inference on CUDA (~1.7x faster; scores may shift slightly)')
    args = parser.parse_args()
    if not 0 < args.conf <= 1 or not 0 < args.nms_iou <= 1:
        parser.error('conf and nms-iou must be in (0, 1]')
    if args.batch <= 0 or args.imgsz <= 0 or args.tile_size <= 0:
        parser.error('batch, imgsz and tile-size must be positive')
    if not 0 <= args.overlap < 1:
        parser.error('overlap must be in [0, 1)')
    if args.fp16 and args.device.lower() == 'cpu':
        parser.error('--fp16 requires a CUDA device; remove --fp16 or set --device 0')
    return args


def main():
    args = parse_args()
    model_path = Path(args.model).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f'Model weights not found: {model_path}\n'
                                'Pass --model with the path to your own best.pt file.')
    images = collect_images(args.source)
    output = ensure_safe_output(args.source, args.output)
    output.mkdir(parents=True, exist_ok=True)
    # Delay importing Ultralytics until after validating source and model paths.
    from ultralytics import YOLO
    model = YOLO(str(model_path))
    names = model.names
    if not isinstance(names, dict):
        names = dict(enumerate(names))
    print(f'Model: {model_path}\nSource: {args.source}\nMode: {args.mode}\n'
          f'Device: {args.device}\nImages: {len(images)}\nOutput: {output}')
    rows = []
    for i, path in enumerate(images, 1):
        image = imread_unicode(path)
        if image is None:
            print(f'[SKIP] Unable to read image: {path}')
            continue
        preds = predict_image(model, image, path.name, args)
        annotated = draw_predictions(image, preds, names)
        if not imwrite_unicode(output / path.name, annotated):
            raise OSError(f'Unable to save image: {output / path.name}')
        rows.extend(preds)
        print(f'[{i}/{len(images)}] {path.name}: {len(preds)} detections')
    with (output / 'predictions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Finished. {len(rows)} detections; CSV: {output / "predictions.csv"}')


if __name__ == '__main__':
    main()
