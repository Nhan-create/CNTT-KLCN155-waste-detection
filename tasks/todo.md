# Task Checklist — V11 Model-by-Model Upgrade

## Phase 1: Shared Foundation
- [x] **Task 0:** Implement `suppress_cluster_boxes` in `src/detection/fusion.py`, integrate into `yolo.py`, `ssdlite.py` & WBF, shorten `MODEL_NAMES` in `streamlit_app.py`, add tests (`tests/test_detection_pipeline.py`).
  - Acceptance: Cluster box swallowing >=2 separate child boxes removed; normal overlapping boxes preserved; dropdown labels unclipped; `pytest -v` passes.
- [x] **Task 1:** Create `scripts/build_v11_dataset.py` and build `data/detection_v11_balanced`.
  - Acceptance: Clean `public_trash_bin` hard negatives; >=550 effective boxes/class; `0` SHA-256 overlap with V9 Val (`259`), Locked Test (`363`), and `D:\Hinh_Anh_Rac`.

### Checkpoint 1
- [x] `pytest -v` passes; `1793936071257` cluster box gone; `v11_summary.json` zero-leakage verified.

## Phase 2: Per-Model Retraining
- [x] **Task 2:** Train `MobileNetV3-Large V11` (`scripts/train_v11_classifier.py`) with 72/28 field crops + studio + EMA + Temperature Scaling (`T*=1.38`).
  - Result: Studio Test `94.47%` (`>= 94%`), Real Field Crops Val `69.33%` (up from `65.87%`, Plastic F1 `+7.5%`, Metal `+4.3%`, Glass `+3.1%`), `ECE = 0.0498` (halved from `0.0964`).
- [x] **Task 3:** Train `SSDLite320 Small-Anchor V11` (`scripts/train_v11_ssdlite.py`, AMP bs=24, frozen BN, EMA, ZoomOut, background HN loss).
  - Result (Ep 6 EMA): Val `mAP@0.5:0.95 = 16.75%` (vs `16.25%`), Val `mAP@0.5 = 30.51%`, Locked Test `mAP@0.5 = 16.76%` (vs `16.38%`), 40 HN `0.525 FP/img` (down from `0.600` S2 / `1.25` E4). Note: `trash` stays hard at 320px single-stage without FPN.
- [x] **Task 4:** Train `YOLOv8n V11` (`scripts/train_v11_detector.py --arch yolov8n`, 22 epochs, bs=16).
  - Result: Val `mAP@0.5 = 38.46%` (up `+2.40%` from V10 `36.06%`), recovered `images (17)` (`0 -> 3` boxes) and `1793934358083` metal tin (`1 -> 3` boxes); diagnosed `degrees=15` AABB box-bloat causing `mAP@0.5:0.95` dip (`24.45% -> 22.46%`), applied sharp-box fix (`--sharp`, `degrees=0`) for YOLOv8s V11 & sharp polish.
- [ ] **Task 5:** Train `YOLOv8s V11` cleanly from `S2_yolov8s_v9` on V11 (25–30 epochs, stamp `phase2_metadata`).
  - Acceptance: Val `mAP@0.5 >= 40%`, Locked Test `>= 23%`, `Macro F1 >= 31%`, `0` dead classes on Val.

### Checkpoint 2
- [ ] Every single-model checkpoint passes `WasteDetector`/`SSDLiteWasteDetector`/`MobileNetClassifier` strict validation and beats previous version on Val & Locked Test.

## Phase 3: Fusion Calibration & Final Acceptance
- [ ] **Task 6:** Calibrate SSDLite vs YOLO score scale in WBF, switch `Two-Stage` default to `blend`, wire V11 defaults with safe fallback, verify on 18 real images + Locked Test + 40 Hard Negatives + full `pytest`.
  - Acceptance: `WBF V11` beats both components; `1793934358083` & `1793936071257` clean; `100%` protected SHA-256 intact; `pytest -v` passes.
