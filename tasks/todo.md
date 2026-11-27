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
- [x] **Task 4:** Train `YOLOv8n V11` + `YOLOv8n V11-sharp` (`scripts/train_v11_detector.py --arch yolov8n --sharp`, 18 epochs, bs=16, `degrees=0`).
  - Result (`yolov8n_v11_sharp`): Val `mAP@0.5 = 36.31%`, `Recall = 40.67%`, `mAP@0.5:0.95 = 24.18%`, Locked Test `mAP@0.5 = 20.80%` & `mAP@0.5:0.95 = 14.50%` (new record!), `0` zero-recall classes (`10/10` active on BOTH Val & Locked Test!), recovered `images (17)` & `1793934358083`.
- [x] **Task 5:** Train `YOLOv8s V11` cleanly from `S2_yolov8s_v9` (`yolov8s_v11` + `yolov8s_v11_s2`, 38 total sharp epochs, zero manual bias hacking, stamped `phase2_metadata`).
  - Result (`yolov8s_v11_s2`): Val `mAP@0.5 = 33.29%` (up `+8.82%` from `S2_yolov8s_v9` `24.47%`), `mAP@0.5:0.95 = 21.68%` (`+6.51%`), `Macro F1 = 39.32%`, Locked Test `15.65%` with `0` dead classes (`10/10` active!), 40 HN `0.225 FP/img` at `0.35`.

### Checkpoint 2
- [x] Every single-model V11 checkpoint passes `WasteDetector`/`SSDLiteWasteDetector`/`MobileNetClassifier` strict validation and improves cleanly over its unbiased base without manual logit-bias hacking.

## Phase 3: Fusion Calibration & Final Acceptance
- [x] **Task 6:** Calibrate SSDLite vs YOLO score scale in WBF (`weights=(0.40, 0.60)`, `score_powers=(2.2, 1.0)`), switch `Two-Stage` default to `blend` (`0.55:0.45`) with high-confidence detector guard (`>=0.80 / <0.45`), wire V11 defaults with safe fallback, verify on 18 real images + Locked Test + 40 Hard Negatives + full `pytest`.
  - Result: `WBF V11` beats both components on Val (`34.60%` vs `30.99%` / `27.93%`) and Locked Test (`20.34%` vs `17.74%` / `14.91%`); `WBF V11 + Two-Stage blend` gets `3/3` perfect on `1793934358083`, removes cluster box & fixes plastic on `1793936071257`, recovers 5 items in `images (17)`; `100%` protected SHA-256 intact; `18/18 pytest` passed in `13.3s`.
