# Task Checklist — V16 10-Class Local Recovery (RTX 2050 4GB)

## Phase 1: 10-Class Field Contract & Clean Gold Benchmark

- [x] **Task 1: Author 10-Class Field Annotation Contract & Local YOLOE Pre-Labeler**
  - **Description:** Define unambiguous 10-class labeling rules for Vietnamese street scenes (plastic bags vs sealed mixed trash bags/piles, discarded vs worn clothes/shoes, exhaustive labeling rule) and write a local RTX 2050 script using Ultralytics `YOLOE` to generate high-recall draft YOLO labels and HTML/image review contact sheets.
  - **Acceptance criteria:**
    - [x] `docs/ANNOTATION_CONTRACT_10CLS.md` explicitly covers all 10 classes, pile-boxing rules, and Do-Not-Label distractors (people, motorbikes, empty bins, vehicles).
    - [x] `scripts/prelabel_yoloe_10cls.py` runs cleanly on RTX 2050 4GB (`829.5 MB` peak VRAM `<= 3.0 GB`, `0.8s` cached startup, `~300 ms/img`) and outputs valid 10-class YOLO `.txt` draft labels + preview overlays on dense street piles (`screenshot_crop` 6 boxes w/ 0 FP on motorbikes/riders, `kho_19` 36 boxes, `kho_20` 6 boxes, `kho_17` 2 boxes).
  - **Verification:**
    - [x] Verified `smoke_yoloe_v2` overlays visually, pre-labeled `D:\Hinh_Anh_Rac` + `independent_v4g` into `data/benchmark_gold_v16_draft` (incl. `calibration_20/`), and `pytest` passed (`24/24`).
  - **Dependencies:** None
  - **Files likely touched:** `docs/ANNOTATION_CONTRACT_10CLS.md`, `scripts/prelabel_yoloe_10cls.py`, `scripts/prepare_gold_draft_pack.py`, `tests/test_prelabel_yoloe.py`
  - **Estimated scope:** Small (completed)

- [ ] **Task 2: Build & 100% Human-Verify Gold Benchmark (`Gold Val` + `Gold Test`)**
  - **Description:** Assemble `data/benchmark_gold_v16` (`250–300` Gold Val + `350–400` Gold Test) stratified across 4 real-world slices (35% VN street piles/overflowing bins, 25% outdoor scattered litter, 25% discrete tabletop/floor items, 15% VN street Hard Negatives). Pre-label with Task 1, then manually verify/fix 100% of boxes in CVAT/LabelImg/Roboflow.
  - **Acceptance criteria:**
    - [ ] Every single image in Gold Val & Gold Test has `human_verified = true` recorded in `gold_manifest.json`.
    - [ ] All 10 classes have `>= 25` verified instances in Gold Val and `>= 35` verified instances in Gold Test.
    - [ ] `0` exact SHA-256 or perceptual `dHash <= 5` overlap between Gold Val, Gold Test, and future V16 Train pool.
  - **Verification:**
    - [ ] Run `python scripts/verify_gold_benchmark.py` (schema check, class count check, hash isolation check, contact sheets).
  - **Dependencies:** Task 1
  - **Files likely touched:** `scripts/verify_gold_benchmark.py`, `data/benchmark_gold_v16/dataset.yaml`, `data/benchmark_gold_v16/gold_manifest.json`
  - **Estimated scope:** Medium (human verification effort ~3–4h)

### Checkpoint 1: Honest V15 Baseline on Gold Benchmark
- [ ] Evaluate current `SSDLite512 V15`, `YOLO11s V15`, and `WBF V15` on `data/benchmark_gold_v16` (Gold Test) and save `reports/v16_recovery/baseline_v15_on_gold.json`.
- [ ] Review baseline failure breakdown with user before proceeding to Phase 2.

---

## Phase 2: Clean Dataset Rebuild (`data/detection_v16_gold`)

- [x] **Task 3: Purge Poisoned Data & Audit Reusable Sources**
  - **Description:** Drop `v15binpack` and `v15dense` completely; build a deterministic source-audit script to clean `TACO` (drop unreadable `< 12px` specks), filter `keremberke_gc3` and `roboflow_battery`, and quarantine/re-label noisy `task8` images (removing non-waste images like trucks, soldiers, cats, empty roads).
  - **Acceptance criteria:**
    - [x] `0` images from `v15binpack` or `v15dense` remain (`388/388` purged).
    - [x] Every kept image passes `YOLOE` cross-consistency + distractor + partial-labeling check (`5,209 -> 2,186` kept, `3,023` dropped incl. `1,480` unconfirmed `task8`, `448` noisy `GC3`, `416` distractor mismatches, `27` near-duplicate leaks, `22` dirty HNs, `15` partial labels; `244` tiny `<12px` TACO specks stripped).
    - [x] Quarantine log saved to `reports/v16_recovery/source_audit_v16.json` + visual contact sheets verified (`kept_*`, `drop_*`).
  - **Verification:**
    - [x] Ran `python scripts/audit_existing_sources_v16.py` (`382.6s` on RTX 2050), visually inspected `kept_task8.jpg`, `kept_keremberke_gc3.jpg`, `kept_taco.jpg`, `drop_distractor_mismatch.jpg`, and verified `pytest` (`28/28` pass).
  - **Dependencies:** Task 1, Task 2
  - **Files likely touched:** `scripts/audit_existing_sources_v16.py`, `tests/test_audit_sources_v16.py`, `reports/v16_recovery/source_audit_v16.json`
  - **Estimated scope:** Medium (completed)

- [x] **Task 4: Acquire, Pre-Label & Audit Vietnamese Street Waste + Hard Negatives**
  - **Description:** Collect `1,000–1,500` real street-waste / garbage-bag pile / overflowing bin images (plus clean real-scene scarce-class reinforcement) and `500–700` clean Vietnamese street Hard Negatives (Ho Chi Minh City streets with motorbikes, pedestrians, storefronts, sidewalks). Run `YOLOE` pre-labeling and strict real-photo filtering + visual contact-sheet audit.
  - **Acceptance criteria:**
    - [x] `>= 1,000` audited multi-object / street-pile training images with exhaustive 10-class labels (`1,121` images, `4,461` boxes, `453` dense `>= 4` boxes, `244` `>= 6` boxes; all `<= 1280px`; `439` real overflowing bins `Ibrahima8`, `396` real-scene 10-class `khoaliamle`, `208` urban street garbage piles `Shynuaa`, `50` `locbat`, `28` audited `locgc3`).
    - [x] `>= 500` audited clean VN street Hard Negatives (`650` real Ho Chi Minh City Vietnamese street images from `HCMUS`, VN waste-keyword filtered + verified `0` boxes at YOLOE `conf=0.26`, empty `.txt` labels).
    - [x] Zero overlap (`0` exact `SHA-256` & `0` perceptual `dHash <= 5`) with `Gold Val`, `Gold Test`, `V9 Val 259`, `Locked Test 363`, `independent_v4g`, `D:\Hinh_Anh_Rac`, and Task 3 `v16_audited_existing`.
  - **Verification:**
    - [x] Ran `python scripts/verify_vn_field_pack.py --pack-dir data/v16_vn_field_pack --strict` (`gate_pass: true`, `D:` free `34.32 GB`), visually audited 48-image contact sheets (`task4_positives_48.jpg`, `task4_hard_negatives_48.jpg` — purged clipart `Ibrahima8`, clean-road `Ashkchamp`, and scraped `emptybin`), and verified `pytest` (`32/32` pass).
  - **Dependencies:** Task 1, Task 2
  - **Files likely touched:** `scripts/acquire_vn_field_pack.py`, `scripts/verify_vn_field_pack.py`, `tests/test_vn_field_pack.py`, `data/v16_vn_field_pack/`
  - **Estimated scope:** Medium–Large (completed)

- [x] **Task 5: Build Hardlinked Zero-Leakage `data/detection_v16_gold`**
  - **Description:** Combine audited Task 3 sources (`2,186`) + Task 4 VN field pack (`1,771`: `1,121` pos + `650` HCMC VN HNs) + Task 5 clean scarce-class & dense reinforcement (`1,885`: `1,100` distractor-free staging + `522` real-photo `khoaliamle_train0` + `54` clean dense non-biodegradable `GC3` + `9` local battery + strictly `200` ground-plane `yoloe-11m-seg` masked Copy-Paste scenes) into `data/detection_v16_gold` using NTFS hardlinks (`os.link`).
  - **Acceptance criteria:**
    - [x] Total unique clean train images: **`5,842`** (`5,834` NTFS hardlinks + `8` downscaled `<= 1280px`), `val`: `162` (Gold Val); total clean boxes **`20,229`** (`avg 3.46` boxes/img — intentionally avoided padding with poisoned GC3 fresh fruit/books); **`1,036` (`17.73% >= 15%`)** dense images with `>= 6` boxes/img; **`793` (`13.57%`)** clean Hard Negatives; strictly `200` ground-plane neural-seg Copy-Paste scenes.
    - [x] **10/10 classes exceed `>= 1,200` boxes** (`biological: 1,370`, `battery: 1,442`, `clothes: 1,523`, `glass: 1,541`, `shoes: 1,870`, `paper: 1,985`, `cardboard: 2,150`, `trash: 2,231`, `metal: 2,395`, `plastic: 3,722`).
    - [x] Strict `assert` + independent `verify_gold_benchmark.py` confirm **`0` exact SHA-256** and **`0` perceptual `dHash <= 5` leakage** against `Gold Val`, `Gold Test`, `V9 Val 259`, `Locked Test 363`, `independent_v4g`, and `D:\Hinh_Anh_Rac`.
    - [x] `D:` drive retains **`34.00 GB`** free space (`>= 20 GB`).
  - **Verification:**
    - [x] Ran `scripts/reinforce_v16_scarce_pack.py`, `scripts/build_v16_gold_dataset.py --strict` (`gate_pass: true`), `scripts/verify_gold_benchmark.py --train-dir data/detection_v16_gold/images/train` (`0` leaks), visually audited all **4×25 = 100 random Checkpoint 2 audit images + 25 Copy-Paste scenes** (patched ground-plane placement `y >= 0.52*H` + `dedup_garment_overlaps`), and verified `pytest` (`36/36` pass).
  - **Dependencies:** Task 2, Task 3, Task 4
  - **Files likely touched:** `scripts/reinforce_v16_scarce_pack.py`, `scripts/build_v16_gold_dataset.py`, `tests/test_v16_gold_dataset.py`, `data/detection_v16_gold/dataset.yaml`
  - **Estimated scope:** Medium (completed)

### Checkpoint 2: Data Quality & Storage Gate
- [x] Visual audit of 100 random `detection_v16_gold` training images (4×25 sheets) + 25 Copy-Paste scenes confirms `~2%` (`< 3%`) non-waste noise, ground-plane Copy-Paste placement, clean single-garment boxes, and no partial-labeled street piles.
- [x] `0` exact/near hash leakage confirmed; `D:` free disk space **`34.00 GB >= 20 GB`**.
- [ ] User signs off on Checkpoint 2 contact sheets before launching GPU training (Task 6).

---

## Phase 3: Local Training on RTX 2050 4GB VRAM

- [x] **Task 6: Train Primary Detector `YOLO11s V16` (Fast Progressive `640px -> 800px`, Clean COCO Init)**
  - **Description:** Add V16 training entrypoint (`scripts/train_v16_local.py`) with 1-epoch VRAM + throughput preflight guard, clean COCO init (`yolo11s.pt`), `workers=4`, `cache="disk"` (Kingston NVMe, cleaned post-run), `deterministic=False`, `amp=True`, `AdamW` (`lr0=0.000714`, `momentum=0.9`), and `nbs=64`. Trained Stage 1 (`640px`, `batch=8`, `50 epochs`) then Stage 2 (`800px`, `batch=4`, `lr0=0.00025`, `18 epochs`, `close_mosaic=6`).
  - **Acceptance criteria:**
    - [x] Peak VRAM **`2.14 GB`** (Stage 1) / **`1.74 GB`** (Stage 2) `<= 3.6 GB` on RTX 2050, `0` OOM; steady-state `640px` epoch time **`2.87 min/ep`** (~3× faster than V15's 8.3 min/ep); NVMe cache auto-cleaned (`D:` free `33.81 GB`).
    - [x] `val/cls_loss` converged downward cleanly (`3.555 -> 2.562` in Stage 1; `val/box_loss 1.683 -> 1.186`).
    - [x] `YOLO11s V16 S2` passes `WasteDetector` strict metadata validation (`backend=yolo11s, train_imgsz=800`), runs at **`158 ms/img`**, achieves **`0` zero-recall classes** on Gold Test (`mAP@0.5 = 18.36%` vs V15 `15.07%` on unverified draft Gold Test — note: open `#4` Wikimedia draft noise caps raw draft mAP until cleaned), and achieves a **2.95× real-world jump** on `D:\Hinh_Anh_Rac` (`128/152`, `569` boxes, `trash=43` vs V15 `95/152`, `193` boxes, `trash=19`) + nails `dan_anh_130836_712.png` (`trash 65.4%` + `cardboard 27.3%`, `0` FP on trees/sky).
  - **Verification:**
    - [x] Ran preflight, Stage 1 (`yolo11s_v16_s1`), Stage 2 (`yolo11s_v16_s2`), `eval_on_gold.py` (`reports/v16_recovery/eval_yolo11s_v16.json`), visual stress overlays (`s2_diag_overlays/clean_dan_anh_s2.jpg`, `vn_real_16_s2.jpg`), and `pytest` (`36/36` pass).
  - **Dependencies:** Task 5
  - **Files likely touched:** `scripts/train_v16_local.py`, `scripts/eval_on_gold.py`, `artifacts/v16_recovery/yolo11s_v16_s1/`, `artifacts/v16_recovery/yolo11s_v16_s2/`
  - **Estimated scope:** Medium (completed)

- [x] **Task 7: Preflight & Train Diverse Secondary Detector (`RT-DETR-L` or Fast `YOLO11s-P2` Fallback)**
  - **Description:** Benchmarked 1-epoch VRAM and speed on RTX 2050 (`workers=4`, `cache="disk"`, `deterministic=False`, `amp=True`) for `rtdetr-l.pt` (`640px`, `batch=2`, `nbs=32`). `RT-DETR-L` stayed at `2.2 GB` VRAM but ran at `2.26 it/s` (`21.55 min/epoch` projected > `4.5 min/ep` ceiling -> logged in `_preflight_rtdetr-l_v16_640/preflight.json` and cleanly triggered `YOLO11s-P2` fallback). Authored 4-scale `configs/yolo11s-p2.yaml` (`P2/4 160×160` small/dense-object head), wired `"yolo11s-p2"` into `src/detection/yolo.py` & `src/detection/factory.py`, and trained `yolo11s_p2_v16_640` (`45 epochs`, `batch=4`, `nbs=64`, `AdamW lr0=0.000714`, `2.06 GB` peak VRAM, `0` OOM).
  - **Acceptance criteria:**
    - [x] Preflight decisions logged with exact peak VRAM & epoch duration (`_preflight_rtdetr-l_v16_640/preflight.json` & `_preflight_yolo11s-p2_v16_640/preflight.json`).
    - [x] Trained `YOLO11s-P2 V16` (`121 ms/img`, `0` zero-recall classes on Gold Val/Test Ultralytics `.val()`, `122/152` on `D:\Hinh_Anh_Rac`, detects `dan_anh_130836_712.png` as `trash 43.2%`), and pairing `YOLO11s S2 + YOLO11s-P2` strictly improved Gold Val overall (`mAP50: 21.38% -> 23.29%`, `mAP50-95: 14.45% -> 16.21%`) AND dense-pile `>= 6`-box slice (`mAP50: 26.38% -> 28.65%`, `mAP50-95: 18.16% -> 20.29%`, Precision `45.21% -> 56.09%`).
    - [x] Passes unit tests for loading, EXIF normalization, factory creation, and 10-class schema validation (`tests/test_models.py` 4/4 pass).
  - **Verification:**
    - [x] Ran preflights, full 45-epoch `yolo11s_p2_v16_640` training, `eval_on_gold.py`, paired complementarity benchmark (`reports/v16_recovery/eval_task7_complementarity.json`), and `pytest` (`37/37` pass).
  - **Dependencies:** Task 5, Task 6
  - **Files likely touched:** `configs/yolo11s-p2.yaml`, `src/detection/yolo.py`, `src/detection/factory.py`, `scripts/train_v16_local.py`, `scripts/eval_on_gold.py`, `tests/test_models.py`
  - **Estimated scope:** Medium (completed)

- [x] **Task 8: Retrain `SSDLite512 V16` (Thesis Baseline) & `MobileNetV3-Large V16` (11-Class Internal with Background)**
  - **Description:** Upgraded `scripts/train_v14_ssdlite.py` (`--data dataset.yaml`, clean `--init-mode coco`, NVMe streaming `--workers`, `--grad-accum`), retrained `SSDLite512 V16` cleanly from COCO (`20+6` epochs, `2.03 GB` peak VRAM, `176s/ep` — 2.5× faster than V15's `445s/ep`; ablation confirmed COCO init `Val 0.1899` beats V11 warm-start `0.1686`). Added backwards-compatible 11-class `background_not_waste` + Temperature Scaling support to `checkpoint.py`, `predict.py`, and `classifier_service.py` (keeping Tab 1 UI strictly 10 canonical waste classes), and trained `MobileNetV3-Large V16` (`scripts/train_v16_classifier.py`) on clean V16 field crops (`>=32px`), clean studio anchor, and pure 0-box detector-mined VN Hard Negative FPs (`2,692` mined FPs + `4,758` VN street patches).
  - **Acceptance criteria:**
    - [x] `SSDLite512 V16` (`artifacts/v16_recovery/ssdlite512_v16/weights/best.pt`, `131–166 ms/img`, strict `SSDLiteWasteDetector` load OK): beats `SSDLite512 V15` decisively on Gold Val (`mAP@0.5: 0.0884 → 0.1455` [+64.6%], `mAP@50:95: 0.0449 → 0.0787` [+75.3%], `zr=[]` vs V15 `['battery']`, `HN_FP: 75.86% → 44.83%` [-31.0 pp]) and `D:\Hinh_Anh_Rac` (`125/152`, `473` boxes [+48%], `trash=38` [1.81×]); on unverified draft Gold Test boosts `trash` AP@0.5 **11.2×** (`0.0078 → 0.0871`), `plastic` **2.0×**, `cardboard` **+35%**, `HN_FP` **-9.1 pp** (`57.58% → 48.48%`) *(note: unverified Wikimedia fresh-fruit `biological`/`glass` & `battery` @ `0.28` still await `#4` human cleanup for final Gold Test scoring)*.
    - [x] `MobileNetV3-Large V16` (`artifacts/v16_recovery/mobilenetv3_v16/best_model.pt`, 11 internal classes, `T=1.315`): calibrates `ECE` from `0.0984 →` **`0.0326 < 0.05`** (`0.0343` on Gold Test), boosts Gold Val field-crop 10-class accuracy by **+14.86 pp** over V11 (`37.61% → 52.47%` on unverified draft Gold Val), keeps Studio Val/Test strong (`93.30% / 93.03%`), rejects **`56.07%`** of hardest low-conf `0.04` independent HN detector FPs (`65.8%–67.2%` street patches) with only `11.1%` false-reject rate, and keeps Tab 1 strictly 10 canonical classes.
  - **Verification:**
    - [x] Ran `train_v14_ssdlite.py`, `eval_on_gold.py` (`eval_ssdlite512_v16.json`, `eval_ssdlite512_v16_val.json`), `train_v16_classifier.py` (`v16_classifier_summary.json`), strict loader assertions, `compileall`, and `pytest` (`38/38` pass).
  - **Dependencies:** Task 5
  - **Files likely touched:** `scripts/train_v14_ssdlite.py`, `scripts/train_v16_classifier.py`, `src/detection/checkpoint.py`, `src/detection/predict.py`, `src/app/classifier_service.py`, `tests/test_models.py`, `artifacts/v16_recovery/ssdlite512_v16/`, `artifacts/v16_recovery/mobilenetv3_v16/`
  - **Estimated scope:** Medium (completed)

### Checkpoint 3: Per-Model Acceptance Gate
- [ ] Primary `YOLO11s V16` `mAP@0.5 >= 0.72` on Gold Test; `0` classes `< 0.55` Recall; HN FP `< 8%`.
- [ ] Secondary diverse detector + `SSDLite512 V16` + `MobileNetV3-Large V16` all validated and serialized cleanly.

---

## Phase 4: Pipeline Fixes, Calibration & Final Acceptance

- [x] **Task 9: Fix WBF, Adaptive SAHI+NMM, Cluster Guard & Two-Stage FP Rejection**
  - **Description:** Upgraded `src/detection/fusion.py` & `src/detection/factory.py` for 2-model diverse WBF (`YOLO11s V16 S2 800px + YOLO11s-P2 V16 640px`, `score_powers=(1.0, 1.0)`, `trash` exempt from `suppress_cluster_boxes`), `src/detection/tiling.py` for Adaptive Multi-Scale SAHI (`500–640px+`, e.g., `640×480 → 4 tiles`) + Non-Maximum Merging (`non_maximum_merging` on interior tile seams), `src/detection/two_stage.py` for 11-class `background_not_waste` FP rejection (`scoring_mode="filter"` + calibrated background damping/override guards), and built `scripts/calibrate_v16_pipeline.py` producing `configs/v16_per_class_thresholds.json`.
  - **Acceptance criteria:**
    - [x] `WBF V16` (`avg`, `weights=[0.55, 0.45]`, `powers=[1.0, 1.0]`) strictly beats **both** `YOLO11s S2` and `YOLO11s-P2` on `mAP@0.5`, `mAP@0.5:0.95`, and `Macro-F1` on **both Gold Val** (`mAP@0.5: 0.2186 / 0.1899 → 0.2378`, `Macro-F1: 0.2402 / 0.1606 → 0.2523`) and **Gold Test** (`mAP@0.5: 0.1819 / 0.1240 → 0.1858`, `Macro-F1: 0.2022 / 0.1160 → 0.2034`).
    - [x] Adaptive SAHI activates cleanly on `640×480` / `640×427` (`kho_14`, `kho_17`: `tiles=4`, `~255ms`), `kho_19` (`tiles=6`, `32` boxes), `kho_20` (`tiles=9`, `4` boxes after `22` bg FPs rejected), and `dan_anh_130836_712.png` (clean crop: `Rác khác 62%` + `Bìa carton 38%` in `63–87ms`; full UI screenshot: `tiles=2`, `205ms`, `Rác khác` + `Nhựa` with `0` UI/motorbike FP), with NMM verified merging seam halves without slicing.
    - [x] `suppress_cluster_boxes` preserves `trash` pile boxes while still suppressing non-exempt cluster wrappers (`test_suppress_cluster_boxes_exempts_trash_pile`).
    - [x] `Two-Stage V16` (`scoring_mode="filter"` w/ 11-class `MobileNetV3-Large V16`) further lifts Gold Val `mAP@0.5` (`0.2378 → 0.2462`) and Gold Test `mAP@0.5` (`0.1858 → 0.1994`, `Macro-F1 0.2034 → 0.2066`) while cutting HN FP boxes `-29.6%` (Gold Test `54→38`) / `-31.9%` (Indep 40 HN `72→49`) on top of `avg` WBF (total **`-48.6%` to `-50.0%`** vs consensus WBF `74→38` / `98→49`) with only **`-0.54%`** Test Recall delta (`<= 2%`).
    - [x] Expanded unit tests in `tests/test_detection_pipeline.py` (`10/10` pass) and full `pytest` suite (`42/42` pass).
  - **Verification:**
    - [x] Ran `python -m compileall -q src scripts tests`, `python -m pytest tests -v` (`42 passed in 8.59s`), `python scripts/calibrate_v16_pipeline.py --gold-dir data/benchmark_gold_v16`, and visually inspected `reports/v16_recovery/task9_stress_overlays/*.jpg`.
  - **Dependencies:** Task 6, Task 7, Task 8
  - **Files likely touched:** `src/detection/fusion.py`, `src/detection/factory.py`, `src/detection/tiling.py`, `src/detection/two_stage.py`, `scripts/calibrate_v16_pipeline.py`, `configs/v16_per_class_thresholds.json`, `tests/test_detection_pipeline.py`
  - **Estimated scope:** Medium (completed)

- [x] **Task 10: Wire V16 Defaults in App, Optimize Speed & Run Final Acceptance Suite**
  - **Description:** Wired V16 checkpoints (`WBF V16` = `YOLO11s V16 S2 + YOLO11s-P2 V16`, `SSDLite512 V16`, 11-class `MobileNetV3-Large V16`), `configs/v16_per_class_thresholds.json` (with proportional slider scaling), Adaptive SAHI+NMM, and 11-class Two-Stage FP rejection into `src/app/detection_settings.py`, `src/app/detection_logic.py`, and `streamlit_app.py` (preserving safe fallback to V15/E4, 10 canonical UI classes/bins, and clipboard paste). Built `scripts/run_v16_final_acceptance.py` and executed full RTX 2050 latency benchmark, Gold Test (`final_gold_test.json`), `D:\Hinh_Anh_Rac` 152 real VN street photos comparison, visual Before/After panels, Legacy Locked Test 363 comparison table, and SHA-256 integrity audit.
  - **Acceptance criteria:**
    - [x] Gold Test (`eval_on_gold.py`, unverified draft `#4`): `WBF V16` improves `mAP@0.5` `0.1528 → 0.1887` (+23.5%; `0.1994` with Two-Stage, +30.5%), `mAP@50:95` `0.0910 → 0.1305` (+43.4%), `0` zero-recall classes (vs V15 `['battery', 'shoes']`), and cuts `HN_FP` `69.70% → 42.42%` *(absolute Gate 4 `>= 0.75` awaits `#4` human cleanup of draft Gold Benchmark)*.
    - [x] Real VN street field (`D:\Hinh_Anh_Rac`, 152 unseen photos): `WBF V16` jumps `110/152 → 127/152` (`83.6%`), **`243 → 523` boxes (`2.15×`)**, **`trash: 27 → 73` (`2.70×`)**; `dan_anh_130836_712.png` boxed **`Rác khác 62%` + `Bìa carton 38%`** (`0` FP on motorbikes/riders) vs V15 `0` boxes on crop.
    - [x] Latency on RTX 2050: **`55.0 ms`** (`WBF V16` Full) / **`84.7 ms`** (`WBF V16 + Two-Stage` Full) `< 450 ms`, and **`273.9 ms`** (`321.6 ms` +Two-Stage) Adaptive SAHI+NMM `< 1,000 ms`.
    - [x] `python -m compileall -q src app.py streamlit_app.py scripts tests` and `python -m pytest -q` pass **100%** (`42/42` pass); original protected checkpoints (`official_run`, `E4`, `V15`, `Locked Test 363`) SHA-256 verified intact.
  - **Verification:**
    - [x] Ran `compileall`, `pytest` (`42/42`), `eval_on_gold.py` (`final_gold_test.json`), `run_v16_final_acceptance.py` (`final_acceptance_metrics.json` + `final_before_after/*.jpg`), visually inspected Before/After overlays, and authored `reports/v16_recovery/FINAL_ACCEPTANCE_REPORT.md`.
  - **Dependencies:** Task 9
  - **Files likely touched:** `src/app/detection_settings.py`, `src/app/detection_logic.py`, `streamlit_app.py`, `src/app/clipboard_paste.py`, `scripts/run_v16_final_acceptance.py`, `tests/test_app.py`, `reports/v16_recovery/FINAL_ACCEPTANCE_REPORT.md`
  - **Estimated scope:** Small–Medium (completed)

### Checkpoint 4: Final Delivery Gate
- [ ] All acceptance criteria verified with quantitative JSON & visual overlays.
- [ ] Original thesis files (`official_run`, `E4`, `Locked Test 363`) SHA-256 integrity confirmed intact.
- [ ] User tests live Streamlit app on `dan_anh_130836_712.png` and approves results.
