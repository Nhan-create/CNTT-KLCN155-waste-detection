# Implementation Plan: V16 10-Class Local Recovery (RTX 2050 4GB — CNTT-KLCN155)

## Overview
Rebuild the 10-class waste detection pipeline (`battery`, `biological`, `cardboard`, `clothes`, `glass`, `metal`, `paper`, `plastic`, `shoes`, `trash`) so that it detects accurately in real-world Vietnamese conditions — including both discrete recyclable items and dense street garbage piles (`dan_anh_130836_712.png`, `kho_14`, `kho_17`, `kho_19`, `kho_20`) — while keeping **100% local training on the user's machine** (`AMD Ryzen 5 6600H`, `15.3 GB RAM`, `NVIDIA GeForce RTX 2050 4GB VRAM`, `35.3 GB free on D:`).

## Root Causes Addressed
1. **Poisoned labels across Train/Val/Locked Test:** `task8` unverified auto-labels (`human_verified_count = 0`) occupy 43.2% of V15 Train, 51.4% of V9 Val 259, and 66.9% of Locked Test 363, introducing severe mislabeling and partial labeling (penalizing real waste piles as background).
2. **Severe domain shift & broken synthetic data:** V15 Train median is 2.0 boxes/image (mostly single items or sparse TACO litter), with zero realistic Vietnamese street garbage-bag piles; `v15binpack` and `v15dense` synthetic pastes create unnatural cutout artifacts.
3. **Semantic collapse on `trash` (0% Recall) & ambiguous bags:** No consistent annotation rule for sealed plastic trash bags vs mixed waste piles.
4. **Over-conservative WBF V15 & post-processing:** Consensus WBF (`weights=(0.62, 0.95, 1.00)`, `powers=(1.5, 1.0, 1.0)`, `single_factor=0.78`) drops single-model SSDLite predictions below `0.70` and YOLO predictions below `0.36`, ensembles two correlated YOLO11s models, and `suppress_cluster_boxes` deletes valid pile boxes.
5. **Under-converged training on 4GB VRAM:** Chained fine-tuning (V9→V15) for 8–16 epochs on noisy labels stalled `val/cls_loss` at `2.42–2.45`.

## Architecture Decisions
- **Strict 10-class external contract preserved:** Keep exact `DETECTION_CLASS_NAMES` order (`0..9`) for thesis compatibility (`CNTT-KLCN155`), backed by a strict field annotation contract (`plastic` for clearly visible plastic bags/bottles/packaging; `trash` for sealed opaque mixed trash bags, unseparable mixed waste piles, foam/masks/butts).
- **Separate clean Gold Benchmark from legacy Locked Test:** Build human-verified **Gold Val (`250–300` imgs)** and **Gold Test (`350–400` imgs)** for all model selection and calibration. Keep legacy `Locked Test 363` read-only strictly for historical thesis comparison tables.
- **Local Pre-Labeling with installed `YOLOE` (Ultralytics 8.4.171):** Use `YOLOE` text-prompted open-vocabulary detection locally on RTX 2050 to generate high-recall draft annotations, followed by 100% human verification/correction on Gold benchmarks and audited contact-sheet cleanup on Train.
- **RTX 2050 4GB VRAM-safe & 3–4× faster training strategy:**
  - Always train **from clean COCO pretrained weights** (stop chained V9→V15 warm-starts).
  - **Eliminate CPU/IO bottleneck (measured `12.3 ms/img` × 4 Mosaic = `320s/epoch` wasted under `workers=0`):** Set `workers=4` (Ryzen 5 6600H 12T), `cache="disk"` on Kingston NVMe SSD (auto-cleaned post-run), `deterministic=False` (re-enables cuDNN autotuner `+15–20%`), `amp=True`, `channels_last=True`, and pre-resize any new `>1280px` photos once at dataset build time.
  - **Stop Streamlit / GPU apps before training** and keep laptop plugged in (Performance power mode) so RTX 2050 runs at full TDP and full 4GB VRAM.
  - Use **Gradient Accumulation (`nbs=64`)** with Tensor-Core-friendly batch multiples (`batch=8/12` at `640px`, `batch=4/8` at `800px`).
  - Use **Progressive Resolution** for primary detector (`YOLO11s`: Stage 1 `640px` `45–55ep` → Stage 2 `800px` `15–20ep`, total **~2.5–3h** instead of 7–8h).
  - Use **genuinely diverse secondary architecture** for 2-model WBF: preflight **`RT-DETR-L`** (`640px`, `batch=2`, `nbs=32`) vs **`YOLO11s-P2`** (stride-4 small/dense head, fast on 4GB VRAM) on RTX 2050; require `VRAM <= 3.6 GB` AND `<= 4.5 min/epoch` (total **~2.5–3.5h**).
  - **Decouple `SSDLite512`** from main WBF (retrain cleanly on V16 with `workers=4`, `pin_memory=True`, `cudnn.benchmark=True`, ~45 min, solely as the lightweight thesis baseline).
  - **11-class internal Two-Stage classifier (`MobileNetV3-Large V16`):** Add internal class #10 (`background_not_waste`) trained on Vietnamese street hard-negative crops (~15–20 min on RTX 2050) so Two-Stage rejects false positives while exposing only the 10 canonical waste classes to the UI.
- **Disk hygiene (`35.3 GB` free on `D:`):** Use NTFS hardlinks (`os.link`) for all reused images; keep only `best.pt` / `last.pt` weights; do not duplicate raw image trees.

## Dependency Graph
```text
Task 1 (10-Class Contract + YOLOE Pre-labeler)
   │
   ├──> Task 2 (Gold Val 300 + Gold Test 400 — 100% Human Verified)
   │       │
   │       └──> [Checkpoint 1: Honest V15 Baseline on Gold Test]
   │
   ├──> Task 3 (Purge Poisoned Sources & Audit TACO / GC3 / Task8)
   │       │
   └──> Task 4 (Collect & Verify 1,000-1,500 VN Street Waste + 500-700 HN)
           │
           └──> Task 5 (Build Hardlinked data/detection_v16_gold)
                   │
                   └──> [Checkpoint 2: Data Audit Gate (<3% label error, 0% leak)]
                           │
                           ├──> Task 6 (Train Primary YOLO11s V16: 640px -> 800px)
                           ├──> Task 7 (Preflight & Train Diverse #2: RT-DETR-L / YOLO11s-P2)
                           └──> Task 8 (Train SSDLite512 V16 Baseline + 11-cls MobileNetV3 V16)
                                   │
                                   └──> [Checkpoint 3: Per-Model Acceptance Gate]
                                           │
                                           └──> Task 9 (Fix WBF, Adaptive SAHI+NMM, Cluster Guard, Two-Stage FP Reject)
                                                   │
                                                   └──> Task 10 (Wire UI, ONNX/Speed Benchmark, Full Gold & Stress Eval)
                                                           │
                                                           └──> [Checkpoint 4: Final Delivery Gate]
```

## Task List

### Phase 1: 10-Class Field Contract & Clean Gold Benchmark
- [x] Task 1: Author `docs/ANNOTATION_CONTRACT_10CLS.md` and build local `YOLOE` pre-labeler (`scripts/prelabel_yoloe_10cls.py` + `scripts/prepare_gold_draft_pack.py`)
- [ ] Task 2: Build and 100% human-verify `data/benchmark_gold_v16` (`Gold Val 250-300` + `Gold Test 350-400`)

### Checkpoint 1: Honest Baseline on Gold Benchmark
- [ ] Run V15 models (`SSDLite512`, `YOLO11s`, `WBF`) on `Gold Test` and record true baseline metrics before retraining.

### Phase 2: Clean Dataset Rebuild (`data/detection_v16_gold`)
- [x] Task 3: Purge broken synthetic sets (`v15binpack`, `v15dense`) and audit/filter existing sources (`TACO`, `keremberke_gc3`, `roboflow_battery`, `task8`) — `5,209 -> 2,186` clean images kept (`3,023` poisoned/synthetic/leaked dropped)
- [x] Task 4: Acquire, pre-label (`YOLOE`), and audit `1,121` real-world street-waste/overflowing-bin/10-class images (`4,461` boxes) + `650` clean Ho Chi Minh City Vietnamese street Hard Negatives (`HCMUS`), verified `0` leakage & `34.32 GB` free on `D:`
- [x] Task 5: Build hardlinked, zero-leakage `data/detection_v16_gold` (`5,842` clean train imgs / `5,834` hardlinks / `20,229` boxes / `17.73%` dense `>=6` boxes / 10/10 classes `>= 1,370` boxes / strictly `200` ground-plane `yoloe-11m-seg` masked Copy-Paste / `0` leaks / `34.00 GB` free on `D:`)

### Checkpoint 2: Data Quality & Storage Gate
- [x] Visual contact-sheet audit of 100 random V16 Train images (4×25 sheets) + 25 Copy-Paste scenes confirms `~2%` (`< 3%`) noise, ground-plane placement, `0` SHA-256/dHash overlap with Gold Val/Gold Test/Locked Test/`D:\Hinh_Anh_Rac`, and `34.00 GB` (`> 20 GB`) free on `D:`.

### Phase 3: Local Training on RTX 2050 4GB VRAM
- [x] Task 6: Train primary `YOLO11s V16` from clean COCO (`yolo11s.pt`) via Progressive Resolution (`640px` 50ep `AdamW lr0=0.000714` → `800px` 18ep `lr0=0.00025`, `nbs=64`, AMP, `2.14 GB`/`1.74 GB` VRAM, `158 ms/img`, `0` zero-recall classes, **2.95×** more boxes on `D:\Hinh_Anh_Rac`, `dan_anh_130836_712.png` boxed `trash 65.4%` + `cardboard 27.3%`)
- [x] Task 7: Run RTX 2050 VRAM/speed preflight (`RT-DETR-L` `21.55 min/ep > 4.5 min/ep` → clean fallback to 4-scale `YOLO11s-P2` `configs/yolo11s-p2.yaml`), train `yolo11s_p2_v16_640` (`45ep`, `batch=4`, `2.06 GB` VRAM, `121 ms/img`), and confirm paired `S2 + P2` boosts Gold Val `mAP@0.5` (`21.38% → 23.29%`) & dense-pile `>= 6`-box `mAP@0.5` (`26.38% → 28.65%`)
- [x] Task 8: Retrain `SSDLite512 V16` (clean COCO init, standalone thesis baseline: `2.03 GB` VRAM, `176s/ep` 2.5× faster than V15, Gold Val `mAP@0.5: 0.0884 → 0.1455` [+64.6%], `zr=[]`, `HN_FP: 75.86% → 44.83%`, `D:\Hinh_Anh_Rac` `125/152`, `473` boxes [+48%], `trash` 11.2× on Gold Test) and `MobileNetV3-Large V16` (11 internal classes `10 waste + background_not_waste` + Temperature Scaling `T=1.315`, Gold Val `ECE 0.0984 → 0.0326 < 0.05`, Gold Val Waste `+14.86 pp` over V11 `37.61% → 52.47%`, Studio `93.30%/93.03%`, pure 0-box HN FP rejection `56.1%` / patches `65.8%–67.2%`; Tab 1 UI strictly 10 classes)

### Checkpoint 3: Per-Model Acceptance Gate
- [ ] Primary detector reaches `mAP@0.5 >= 0.72` on Gold Test, `0` classes with Recall `< 0.55`, Hard Negative FP `< 8%`, zero OOM crashes.

### Phase 4: Inference Pipeline Fix, Calibration & Final Acceptance
- [x] Task 9: Upgrade `fusion.py` & `factory.py` (2-model diverse WBF `YOLO11s S2 + YOLO11s-P2` `avg [0.55, 0.45]`, `powers=[1.0, 1.0]`, `trash` exempt from `suppress_cluster_boxes`, beats both individual models on Val `0.2186 → 0.2378` & Test `0.1819 → 0.1858` + Macro-F1), `tiling.py` (Adaptive Multi-Scale SAHI activating on `500–640px+` `640×480 → 4 tiles` + NMM seam merging), `two_stage.py` (`background_not_waste` filter boosts Val `mAP@0.5` to `0.2462` & Test to `0.1994` while cutting HN FP boxes `29–32%` on top of avg WBF / `~49–50%` vs solo/consensus with only `-0.54%` Test Recall delta), and `configs/v16_per_class_thresholds.json` (`42/42` pytest pass)
- [x] Task 10: Wire V16 defaults in `detection_settings.py`, `detection_logic.py` & `streamlit_app.py` (with safe V15/E4 fallback, automatic `configs/v16_per_class_thresholds.json` loading, clipboard paste preserved), benchmark RTX 2050 latency (`55.0 ms` WBF Full, `84.7 ms` WBF+TwoStage, `273.9–321.6 ms` Adaptive SAHI+NMM), run `compileall` & `pytest` (`42/42` pass), Gold Test (`eval_on_gold.py`: WBF V16 `0.1887` vs V15 `0.1528`, `0` zero-recall, `HN_FP 69.7% → 42.4%`), `D:\Hinh_Anh_Rac` (`2.15×` boxes, `2.70×` `trash`), Stress Test (`dan_anh_130836_712.png` `Rác khác 62% + Bìa carton 38%`, 0 FP), Legacy Locked Test 363 table, SHA-256 integrity audit, and `reports/v16_recovery/FINAL_ACCEPTANCE_REPORT.md`

### Checkpoint 4: Final Delivery Gate
- [ ] Gold Test `mAP@0.5 >= 0.75`, `mAP@0.5:0.95 >= 0.55`, every class Recall `>= 0.60`, VN Hard Negative FP `< 5%`, street-pile stress tests cover `>= 80%` waste area with `0` FP on motorbikes/people, latency `< 450 ms` (Full), `pytest` 100% pass.

## Risks and Mitigations
| Risk | Impact | Mitigation |
| --- | --- | --- |
| RTX 2050 4GB VRAM OOM during `RT-DETR-L` or `800px` training | High | Mandatory 1-epoch VRAM preflight script before every long run; keep `multi_scale=False`, `amp=True`, `workers=2`, `cache=False`, and `nbs=64` gradient accumulation; pre-defined fallback to `YOLO11s-P2`. |
| Incomplete human labeling of dense street piles (Partial Labeling) | High | Enforce Exhaustive Labeling Rule in Task 1 contract (unseparable pile background MUST be boxed as `trash`); verify 100% of Gold Val/Test and 100-image Train audit sample before training. |
| Running out of disk space (`35.3 GB` free on `D:`) | Medium | Hardlink all reused datasets (`os.link`), avoid `.cache` image copies in Ultralytics (`cache=False`), prune intermediate non-best checkpoints. |
| Class confusion between `plastic` bags vs `trash` bags | Medium | Lock single unambiguous visual rule in `ANNOTATION_CONTRACT_10CLS.md` and apply identically across Gold Val, Gold Test, and Train. |
| Regression in existing thesis scripts/tests (`pytest`) | Low | Keep all 10 canonical class names/indices untouched; preserve original `E4` / `official_run` / `Locked Test 363` files read-only; run `pytest` after every code task. |
