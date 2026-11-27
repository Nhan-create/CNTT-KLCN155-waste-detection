# Implementation Plan: V11 Model-by-Model Upgrade (CNTT-KLCN155)

## Overview
Upgrade all 5 model components of `CNTT-KLCN155-waste-detection` (Shared V11 Data + Cluster-Box Post-Processing, MobileNetV3-Large, SSDLite320 Small-Anchor, YOLOv8n, YOLOv8s, and WBF/Two-Stage) to fix real-world indoor glossy-floor misclassifications (`plastic` vs `glass` vs `metal`), cluster boxes swallowing multiple objects, zero-recall classes in `yolov8s_v9_1_balanced`, and overly conservative suppression near trash bins — while keeping Locked Test (`363` images) and original Production checkpoints (`E4`, `official_run`) 100% intact.

## Architecture Decisions
- Keep original Production checkpoints (`official_run/best_model.pt`, `detection_v4_expanded/*`) untouched with SHA-256 verification.
- Never apply manual per-class logit bias hacks; fix root causes via balanced data (`V11`), architecture training, score calibration, and general geometric post-processing (`suppress_coincident_cross_class` + `suppress_cluster_boxes`).
- Keep `D:\Hinh_Anh_Rac` (including user's 5 phone photos `179*`) 100% excluded from training as an unseen visual QA benchmark.
- Run each model upgrade as an independent, verifiable slice with Git commit checkpoints between phases.

## Task List

### Phase 1: Shared Foundation (Post-Processing & V11 Dataset)
- [x] Task 0: Add `suppress_cluster_boxes` in `src/detection/fusion.py`, wire into `yolo.py`, `ssdlite.py` & `fuse_detections`, shorten `MODEL_NAMES` in `streamlit_app.py`, add unit tests.
- [x] Task 1: Build `scripts/build_v11_dataset.py` -> `data/detection_v11_balanced` (audit & clean `public_trash_bin` hard negatives, add indoor top-down + scarce-class real samples with zero leakage against Val/Locked Test/`D:\Hinh_Anh_Rac`).

### Checkpoint: Phase 1
- [x] `compileall` and `pytest -v` pass 100%.
- [x] Cluster box on `1793936071257` eliminated; zero dataset leakage verified.

### Phase 2: Per-Model Retraining
- [x] Task 2: Fine-tune `MobileNetV3-Large V11` on V11 field crops + `processed_v2` studio data with EMA + Temperature Scaling (`Studio Test 94.47%`, `FieldVal 69.33%` vs `65.87%`, `ECE 0.0498` vs `0.0964`, `T*=1.38`).
- [x] Task 3: Retrain `SSDLite320 Small-Anchor V11` (Ep 6 EMA: Val `mAP@0.5:0.95 16.75%` vs `16.25%`, Locked Test `16.76%` vs `16.38%`, 40 HN `0.525` vs `0.600 FP/img`).
- [x] Task 4: Retrain `YOLOv8n V11-sharp` (`degrees=0`, Val `mAP@0.5 = 36.31%`, `Recall = 40.67%`, Locked Test `mAP@0.5 = 20.80%` / `mAP@0.5:0.95 = 14.50%`, `10/10` classes active on BOTH Val & Test, recovered `images (17)` & `1793934358083`).
- [x] Task 5: Retrain `YOLOv8s V11` cleanly from `S2_yolov8s_v9` (`yolov8s_v11_s2`: Val `mAP@0.5 = 33.29%` vs `24.47%`, `mAP@0.5:0.95 = 21.68%` vs `15.17%`, Locked Test `15.65%` with `10/10` active classes, 40 HN `0.225 FP/img`).

### Checkpoint: Phase 2
- [x] All 4 trained V11 models pass strict consumer validation and improve cleanly over their unbiased bases.

### Phase 3: Fusion Calibration & Final Acceptance
- [x] Task 6: Add Val-calibrated score scaling before WBF (`weights=(0.40, 0.60)`, `score_powers=(2.2, 1.0)`), default `Two-Stage` to `blend` mode (`0.55:0.45`) with high-confidence detector guard, wire V11 defaults with safe fallback, run full 18-image visual QA + Locked Test + 40 Hard Negatives + `pytest` (`18/18` pass).

### Checkpoint: Complete
- [x] All V11 models upgraded, verified, and wired; protected Production SHA-256 (`3/3`) & Locked Test (`363/363`) 100% intact; clean commits on `feat/v10-upgrade`.
