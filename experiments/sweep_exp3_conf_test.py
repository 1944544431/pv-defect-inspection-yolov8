from _errors import note_swallowed
from pathlib import Path
import csv
import sys
import traceback

from ultralytics import YOLO


# ============================================================
# Exp3 Confidence Sweep on Test
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_YAML = PROJECT_ROOT / r"dataset\processed\v1_clean\data.yaml"

# 优先使用我们后期的 Exp3 权重
CANDIDATE_MODELS = [
    PROJECT_ROOT / r"runs\detect\runs\yolov8s_exp3_capacity-2\weights\best.pt",
    PROJECT_ROOT / r"runs\detect\runs\yolov8s_exp3_capacity\weights\best.pt",
]

IMG_SIZE = 640
BATCH = 8
DEVICE = 0
WORKERS = 4

# 先做这一组，已经覆盖常用工作点
CONF_LIST = [
    0.001,
    0.005,
    0.010,
    0.020,
    0.030,
    0.050,
    0.080,
    0.100,
    0.150,
    0.200,
    0.300,
    0.500,
]

CRACKED_CLASS_ID = 1

OUTPUT_DIR = PROJECT_ROOT / "analysis_exp3_conf_sweep"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "exp3_conf_sweep_test.csv"


def find_model():
    print("=" * 100)
    print("寻找 Exp3 best.pt")
    print("=" * 100)

    for path in CANDIDATE_MODELS:
        print(f"检查: {path}")
        if path.exists():
            print(f"\n已找到 Exp3 模型:")
            print(path)
            return path

    # 再做一次全局搜索，防止实际目录名不同
    print("\n候选路径没有找到，开始搜索所有 Exp3 best.pt ...")

    search_patterns = [
        "yolov8s_exp3_capacity*/weights/best.pt",
        "yolov8s_exp3*/weights/best.pt",
        "*exp3*/weights/best.pt",
    ]

    found = []
    runs_root = PROJECT_ROOT / "runs"

    for pattern in search_patterns:
        try:
            found.extend(runs_root.glob(pattern))
        except Exception as exc:
            note_swallowed("exp3_conf_sweep.glob", exc)
            pass

    # 去重并排序
    unique = []
    seen = set()

    for p in found:
        key = str(p.resolve()).lower()
        if key not in seen:
            seen.add(key)
            unique.append(p)

    if unique:
        print("\n搜索到以下 Exp3 相关模型:")
        for i, p in enumerate(unique, 1):
            print(f"{i}. {p}")

        # 优先 capacity-2
        for p in unique:
            if "capacity-2" in p.parent.parent.name:
                print(f"\n自动选择:")
                print(p)
                return p

        print(f"\n自动选择第一项:")
        print(unique[0])
        return unique[0]

    raise FileNotFoundError(
        "没有找到 Exp3 best.pt，请检查 runs\\detect\\runs 下的实验目录。"
    )


def safe_float(value):
    try:
        return float(value)
    except Exception:
        return None


def extract_class_metrics(metrics, class_id):
    """
    尽量兼容 Ultralytics 不同版本的 metrics 对象。
    返回：
        precision
        recall
        map50
        map50_95
    """
    box = metrics.box

    # 方式1：class_result()
    try:
        result = box.class_result(class_id)
        if result is not None and len(result) >= 4:
            return (
                safe_float(result[0]),
                safe_float(result[1]),
                safe_float(result[2]),
                safe_float(result[3]),
            )
    except Exception as exc:
        note_swallowed("exp3_conf_sweep.parse_results", exc)
        pass

    # 方式2：从 maps / mp / mr 等属性取
    precision = None
    recall = None
    map50 = None
    map50_95 = None

    try:
        if hasattr(box, "p"):
            arr = box.p
            precision = safe_float(arr[class_id])
    except Exception as exc:
        note_swallowed("exp3_conf_sweep.precision_attr", exc)
        pass

    try:
        if hasattr(box, "r"):
            arr = box.r
            recall = safe_float(arr[class_id])
    except Exception as exc:
        note_swallowed("exp3_conf_sweep.recall_attr", exc)
        pass

    try:
        if hasattr(box, "maps"):
            arr = box.maps
            map50_95 = safe_float(arr[class_id])
    except Exception as exc:
        note_swallowed("exp3_conf_sweep.map_attr", exc)
        pass

    # 某些版本没有 per-class mAP50 暴露出来
    # 这种情况下留空，不伪造数据。

    return precision, recall, map50, map50_95


def run_one_conf(model, conf):
    print("\n" + "=" * 100)
    print(f"CONF = {conf}")
    print("=" * 100)

    results = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        conf=conf,
        verbose=False,
        plots=False,
    )

    metrics = results

    # Overall
    overall_p = safe_float(metrics.box.mp)
    overall_r = safe_float(metrics.box.mr)
    overall_map50 = safe_float(metrics.box.map50)
    overall_map = safe_float(metrics.box.map)

    # Cracked
    cracked_p, cracked_r, cracked_map50, cracked_map = extract_class_metrics(
        metrics,
        CRACKED_CLASS_ID,
    )

    # F1
    cracked_f1 = None
    if cracked_p is not None and cracked_r is not None:
        if cracked_p + cracked_r > 0:
            cracked_f1 = 2 * cracked_p * cracked_r / (cracked_p + cracked_r)

    print(
        f"Overall  P={overall_p:.4f} "
        f"R={overall_r:.4f} "
        f"mAP50={overall_map50:.4f} "
        f"mAP50-95={overall_map:.4f}"
        if all(v is not None for v in [
            overall_p, overall_r, overall_map50, overall_map
        ])
        else "Overall metrics partially unavailable."
    )

    print(
        f"Cracked  P={cracked_p:.4f} "
        f"R={cracked_r:.4f} "
        f"mAP50={cracked_map50 if cracked_map50 is not None else float('nan'):.4f} "
        f"mAP50-95={cracked_map if cracked_map is not None else float('nan'):.4f} "
        f"F1={cracked_f1:.4f}"
        if cracked_f1 is not None
        else "Cracked metrics partially unavailable."
    )

    return {
        "conf": conf,

        "overall_precision": overall_p,
        "overall_recall": overall_r,
        "overall_map50": overall_map50,
        "overall_map50_95": overall_map,

        "cracked_precision": cracked_p,
        "cracked_recall": cracked_r,
        "cracked_map50": cracked_map50,
        "cracked_map50_95": cracked_map,
        "cracked_f1": cracked_f1,
    }


def print_summary(rows):
    print("\n")
    print("=" * 120)
    print("Exp3 Test Confidence Sweep 汇总")
    print("=" * 120)

    header = (
        f"{'CONF':>8} "
        f"{'Crk P':>10} "
        f"{'Crk R':>10} "
        f"{'Crk F1':>10} "
        f"{'Overall P':>10} "
        f"{'Overall R':>10} "
        f"{'mAP50':>10} "
        f"{'mAP50-95':>10}"
    )

    print(header)
    print("-" * 120)

    for r in rows:
        def fmt(v):
            return f"{v:.4f}" if v is not None else "N/A"

        print(
            f"{r['conf']:>8.3f} "
            f"{fmt(r['cracked_precision']):>10} "
            f"{fmt(r['cracked_recall']):>10} "
            f"{fmt(r['cracked_f1']):>10} "
            f"{fmt(r['overall_precision']):>10} "
            f"{fmt(r['overall_recall']):>10} "
            f"{fmt(r['overall_map50']):>10} "
            f"{fmt(r['overall_map50_95']):>10}"
        )

    # 最大 cracked F1
    valid_f1 = [r for r in rows if r["cracked_f1"] is not None]

    if valid_f1:
        best_f1 = max(valid_f1, key=lambda x: x["cracked_f1"])

        print("\n" + "-" * 120)
        print(
            "Cracked 最大 F1:\n"
            f"  CONF = {best_f1['conf']}\n"
            f"  Precision = {best_f1['cracked_precision']:.4f}\n"
            f"  Recall = {best_f1['cracked_recall']:.4f}\n"
            f"  F1 = {best_f1['cracked_f1']:.4f}"
        )

    # Precision >= 0.60 时 Recall 最大
    eligible = [
        r for r in rows
        if r["cracked_precision"] is not None
        and r["cracked_recall"] is not None
        and r["cracked_precision"] >= 0.60
    ]

    if eligible:
        best_recall = max(eligible, key=lambda x: x["cracked_recall"])

        print("\nCracked Precision >= 60% 时 Recall 最大:")
        print(
            f"  CONF = {best_recall['conf']}\n"
            f"  Precision = {best_recall['cracked_precision']:.4f}\n"
            f"  Recall = {best_recall['cracked_recall']:.4f}\n"
            f"  F1 = {best_recall['cracked_f1']:.4f}"
        )

    # Precision >= 0.65 时 Recall 最大
    eligible = [
        r for r in rows
        if r["cracked_precision"] is not None
        and r["cracked_recall"] is not None
        and r["cracked_precision"] >= 0.65
    ]

    if eligible:
        best_recall = max(eligible, key=lambda x: x["cracked_recall"])

        print("\nCracked Precision >= 65% 时 Recall 最大:")
        print(
            f"  CONF = {best_recall['conf']}\n"
            f"  Precision = {best_recall['cracked_precision']:.4f}\n"
            f"  Recall = {best_recall['cracked_recall']:.4f}\n"
            f"  F1 = {best_recall['cracked_f1']:.4f}"
        )


def main():
    print("\n" + "=" * 100)
    print("Exp3 Test Confidence Sweep")
    print("=" * 100)

    print(f"\nDATA:")
    print(DATA_YAML)

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"找不到 data.yaml:\n{DATA_YAML}")

    model_path = find_model()

    print("\n加载模型...")
    model = YOLO(str(model_path))

    rows = []

    for idx, conf in enumerate(CONF_LIST, 1):
        print(f"\n[{idx}/{len(CONF_LIST)}] 开始测试 CONF={conf}")

        try:
            row = run_one_conf(model, conf)
            rows.append(row)
        except Exception as e:
            print(f"\nCONF={conf} 运行失败：{e}")
            traceback.print_exc()

    if not rows:
        raise RuntimeError("所有 CONF 都运行失败，没有结果。")

    # CSV
    fieldnames = [
        "conf",
        "overall_precision",
        "overall_recall",
        "overall_map50",
        "overall_map50_95",
        "cracked_precision",
        "cracked_recall",
        "cracked_map50",
        "cracked_map50_95",
        "cracked_f1",
    ]

    with CSV_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow(row)

    print_summary(rows)

    print("\n" + "=" * 100)
    print("完成")
    print("=" * 100)
    print(f"CSV:")
    print(CSV_PATH)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n程序失败：")
        print(e)
        sys.exit(1)