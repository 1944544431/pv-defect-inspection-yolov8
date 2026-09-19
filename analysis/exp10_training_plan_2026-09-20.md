# Exp10 Hard-case Oversampling — Training Plan (2026-09-20)

## Experimental question

Can modest oversampling of images where the current Exp3 model actually misses cracked targets improve cracked detection on the unchanged independent Test set without degrading overall performance?

## Single changed factor

Compared with Exp3, only the training dataset changes:

- Exp3: `dataset/processed/v1_clean`
- Exp10: `dataset/processed/v1_exp10_hard5`
- Original train images: 4,500
- Added hard-case copies: 225
- Final train images: 4,725
- Added ratio: 5.00%
- Hard-case source: 109 training images containing at least one actual Exp3 cracked miss
- No copy-paste
- No validation/test augmentation or replacement

## Exp3 training configuration reproduced

Read from Exp3 `args.yaml`:

- Model initialization: `yolov8s.pt`
- imgsz: 640
- epochs: 100
- batch: 8
- device: 0
- workers: 2
- optimizer: auto
- lr0: 0.01
- lrf: 0.01
- momentum: 0.937
- weight_decay: 0.0005
- warmup_epochs: 3.0
- patience: 100
- close_mosaic: 10
- seed: 0
- deterministic: True

Therefore Exp10 must **not** initialize from Exp3 `best.pt`; using `yolov8s.pt` keeps the training initialization consistent with Exp3.

## Evaluation rule

Keep Valid and Test unchanged.

The primary comparison remains the official Ultralytics Test evaluation:

- Overall Precision
- Overall Recall
- Overall mAP50
- Overall mAP50-95
- Cracked Precision
- Cracked Recall
- Cracked mAP50
- Cracked mAP50-95

Primary improvement target: cracked Recall, with cracked mAP50 and overall metrics used as guardrails.

## Planned training command

```cmd
yolo detect train ^
model="D:\Other\pv-defect-inspection-yolov8\yolov8s.pt" ^
data="D:\Other\pv-defect-inspection-yolov8\dataset\processed\v1_exp10_hard5\data.yaml" ^
imgsz=640 ^
epochs=100 ^
batch=8 ^
device=0 ^
workers=2 ^
optimizer=auto ^
lr0=0.01 ^
lrf=0.01 ^
momentum=0.937 ^
weight_decay=0.0005 ^
warmup_epochs=3 ^
patience=100 ^
close_mosaic=10 ^
seed=0 ^
deterministic=True ^
project="runs" ^
name="yolov8s_exp10_hard5"
```

## Promotion rule

Do not replace Exp3 automatically.

Exp10 should only become the new reference if its independent Test results show a meaningful cracked improvement while maintaining acceptable overall performance. Otherwise retain Exp3.

