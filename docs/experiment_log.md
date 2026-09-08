# Experiment Log

## Dataset v1 — Final Clean Dataset

### Source
- Dataset: Solar PV Maintenance Combined Dataset
- Export: Roboflow v3, YOLOv8 export
- Raw dataset location: `dataset/raw/v3`

### Raw dataset audit
- Images: 6437
- Source groups: 608
- Exact duplicate groups: 66
- Cross-split exact duplicate groups in the raw export: 51
- Cross-source exact duplicate groups: 8
- Annotation rows: 16904
- Original 5-column detection rows: 15756
- Polygon rows: 1148
- Unexpected annotation rows: 0

### Cleaning method
1. Keep `dataset/raw/v3` immutable.
2. Convert variable-length polygon annotations to standard YOLO 5-column detection boxes.
3. Treat source groups and exact image hashes as joint connected components for split planning.
4. Use a class-aware 70/15/15 target split with explicit handling for the rare `bird_drop` class.
5. Review exact-duplicate annotation conflicts visually before selecting a representative.
6. Select one representative image per exact hash.

### Manual annotation review
Thirteen exact-duplicate conflict groups were visually reviewed. The user selected the preferred annotation copy for each group; the final builder records these decisions in `cleanup_manifest.csv`.

### Final dataset
Location: `dataset/processed/v1_clean`

- Images: 6371
- Train: 4500
- Valid: 950
- Test: 921

### Final class counts
| Split | bird_drop | cracked | dusty | panel |
|---|---:|---:|---:|---:|
| Train | 33 | 6486 | 854 | 4339 |
| Valid | 30 | 1457 | 177 | 892 |
| Test | 30 | 1370 | 178 | 950 |

### Final validation
- Unique exact hashes: 6371
- Cross-split exact duplicate groups: 0
- Within-split exact duplicate groups: 0
- Missing labels: 0
- Invalid/orphan annotation issues: 0
- Source-group overlap: 0 for all split pairs
- Exact-hash overlap: 0 for all split pairs
- Final audit status: VALID

## Next experiment
YOLOv8 baseline training on `dataset/processed/v1_clean/data.yaml`.
