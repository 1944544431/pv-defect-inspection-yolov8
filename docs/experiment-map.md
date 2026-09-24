# Experiment Map

This document summarizes the experiment logic behind the project. Detailed raw outputs remain in the corresponding analysis directories.

## 1. Baseline

**Exp3 — YOLOv8s + 640×640 full-image inference**

Purpose: establish a fixed reference model and a consistent evaluation protocol.

Independent Test set:

- 921 images
- 2,528 ground-truth boxes
- 1,370 cracked instances

Exp3 is retained as the historical baseline for all later comparisons.

## 2. Experiments Closed by Evidence

### Exp5 — Generic Local Crop

**Hypothesis:** generic local crops could improve small-object detection.

**Observation:** recall improved in some analyses, but Precision and overall mAP did not show a stable improvement.

**Decision:** stop.

### Exp6 — 1280×1280

**Hypothesis:** increasing input resolution would make small cracks easier to detect.

**Observation:** cracked recall improved, but per-image comparison showed that the higher-resolution model also lost some cases detected by Exp3.

**Decision:** stop broad 1280 expansion.

### Exp7 / Exp8 — Tiled Inference

**Hypothesis:** local tiles could increase effective resolution for small cracks.

- Exp7: tile-only
- Exp8: full-image 640 + 320×320 tiles
- 20% tile overlap
- tile inputs resized to 640×640

**Observation:** tiled inference recovered difficult small targets, but tile-only inference degraded large-target localization. The hybrid design restored global context, yet the low-confidence candidate count and false-positive burden became too large for a clean deployment strategy.

**Decision:** stop global and selective tile expansion.

### Exp9 — Small-Crack-Aware Training

**Hypothesis:** explicitly adding small-crack crops to the training set would improve crack detection.

Training set:

- Original: 4,500 images
- Added local crops: 1,451
- Final: 5,951 images

**Observation:** cracked Recall improved on the independent Test set, but overall mAP and cracked mAP decreased relative to Exp3.

**Decision:** stop this training route.

## 3. Error Analysis → Hard-case Mining

After the broad approaches above showed clear trade-offs, the project shifted from global changes to targeted error analysis.

Baseline analysis on the 4,500-image training split identified:

- 6,486 cracked ground truths
- 241 missed cracked GTs
- 1,094 weak-confidence cracked GTs
- 109 selected hard-case images

Hard-case composition:

| Group | Images | Share |
|---|---:|---:|
| cracked only | 11 | 10.1% |
| cracked + panel | 90 | 82.6% |
| cracked + dusty | 8 | 7.3% |

## 4. Exp10 — Hard-case 5% Oversampling

**Hypothesis:** repeatedly exposing the model to the baseline's difficult cracked scenes could improve the primary failure mode without changing the backbone or inference resolution.

Configuration:

- YOLOv8s
- 640×640
- 100 epochs
- batch size 8
- 225 hard-case copies
- final training set: 4,725 images
- seed 0
- deterministic training

Independent Test result on the unchanged Test set:

- Overall Recall: 0.576 → 0.645
- Overall mAP50: 0.626 → 0.649
- Cracked Recall: 0.552 → 0.604
- Cracked mAP50: 0.543 → 0.553

Trade-offs:

- Overall Precision: 0.737 → 0.686
- Overall mAP50-95: 0.401 → 0.399
- Dusty Recall decreases substantially

The paired GT-level analysis also found:

- Both models found: 989
- Recovered by Exp10: 110
- Lost by Exp10: 56
- Missed by both: 215
- Exact McNemar p = 3.36e-05

The paired gain is concentrated in cracks smaller than 0.5% of image area.

## 5. Current Interpretation

The project is now experimentally converged.

The main result is not simply a higher number from a larger model. The main engineering pattern is:

**detect → inspect failures → isolate a hard subset → target the training distribution → validate on unchanged Test data**

Exp10 is therefore kept as the **crack-focused final candidate**, while Exp3 remains the common historical baseline.

## Detailed Records

- [Experiment convergence](../analysis/experiment_convergence_2026-09-17.md)
- [Exp10 training](../analysis/exp10_training_result_2026-09-20.md)
- [Exp10 independent Test](../analysis/exp10_test_result_2026-09-20.md)
- [Exp3 vs Exp10 paired analysis](../analysis/exp10_paired_test_analysis_2026-09-20.md)
- [Final Test protocol and GT-level evaluation](../analysis/final_test_results.md)
