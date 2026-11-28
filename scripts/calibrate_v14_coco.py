"""Exact COCO mAP@50 / mAP@75 / mAP@50:95 calibration for V14 (best.pt & last.pt) and WBF V14 recipes."""

from __future__ import annotations

import io
import json
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.app.classifier_service import MobileNetClassifier
from src.data.detection_manifest import read_yolo_labels
from src.detection.fusion import fuse_consensus_detections, fuse_detections
from src.detection.schema import DETECTION_CLASS_NAMES
from src.detection.ssdlite import SSDLiteWasteDetector
from src.detection.two_stage import MobileNetBatchAdapter, TwoStageDetector
from src.detection.types import BoundingBox, Detection, DetectionResult
from src.detection.visualization import draw_detections
from src.detection.yolo import WasteDetector

V9_VAL_IMG = REPO / "data" / "detection_v9_quality_improved" / "images" / "val"
V9_VAL_LBL = REPO / "data" / "detection_v9_quality_improved" / "labels" / "val"
TEST_IMG = REPO / "data" / "detection_v8_working_task2_v2_rc" / "images" / "test"
TEST_LBL = REPO / "data" / "detection_v8_working_task2_v2_rc" / "labels" / "test"
HN_DIR = REPO / "data" / "benchmarks" / "independent_v4g" / "negatives"
REAL_DIR = Path(r"D:\Hinh_Anh_Rac")

SSD_CKPT = REPO / "artifacts/v11_upgrade/ssdlite320_v11/weights/best.pt"
V8N_CKPT = REPO / "artifacts/v11_upgrade/yolov8n_v11_sharp/weights/best.pt"
Y12_CKPT = REPO / "artifacts/v11_upgrade/yolo11s_v12/weights/best.pt"
Y13_CKPT = REPO / "artifacts/v11_upgrade/yolo11s_v13/weights/best.pt"
Y14B_CKPT = REPO / "artifacts/v11_upgrade/yolo11s_v14_s2/weights/best.pt"
Y14L_CKPT = REPO / "artifacts/v11_upgrade/yolo11s_v14_s2/weights/last.pt"
CLS_CKPT = REPO / "artifacts/v11_upgrade/mobilenetv3_v11/best_model.pt"

OUT_JSON = REPO / "artifacts/v11_upgrade/yolo11s_v14_s2/wbf_v14_coco_calibration.json"
QA_DIR = Path(r"C:\Users\ad\.gemini\antigravity\brain\a74aea4b-0d5c-459c-a7b6-dae77b55385c\scratch\v14_qa_final")


def load_split(img_dir: Path, lbl_dir: Path) -> list[tuple[Path, int, int, tuple[Detection, ...]]]:
    rows = []
    for p in sorted(img_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        with Image.open(p) as opened:
            im = ImageOps.exif_transpose(opened)
            w, h = im.size
        lp = lbl_dir / f"{p.stem}.txt"
        targets = tuple(
            Detection(
                cls,
                DETECTION_CLASS_NAMES[cls],
                1.0,
                BoundingBox((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h),
            )
            for cls, cx, cy, bw, bh in (read_yolo_labels(lp) if lp.is_file() else ())
        )
        rows.append((p, w, h, targets))
    return rows


def collect(det, items) -> list[DetectionResult]:
    out = []
    for item in items:
        p = item[0] if isinstance(item, tuple) else item
        with Image.open(p) as opened:
            im = ImageOps.exif_transpose(opened).convert("RGB")
        out.append(det.detect_pil(im))
    return out


def coco_eval(items, results: list[DetectionResult]) -> dict:
    images, annotations, predictions = [], [], []
    for img_id, ((_, w, h, targets), res) in enumerate(zip(items, results, strict=True), start=1):
        images.append({"id": img_id, "width": w, "height": h})
        for t in targets:
            bw, bh = t.box.x2 - t.box.x1, t.box.y2 - t.box.y1
            annotations.append({
                "id": len(annotations) + 1,
                "image_id": img_id,
                "category_id": t.class_index + 1,
                "bbox": [t.box.x1, t.box.y1, bw, bh],
                "area": bw * bh,
                "iscrowd": 0,
            })
        for d in res.detections:
            bw, bh = d.box.x2 - d.box.x1, d.box.y2 - d.box.y1
            predictions.append({
                "image_id": img_id,
                "category_id": d.class_index + 1,
                "score": float(d.confidence),
                "bbox": [d.box.x1, d.box.y1, bw, bh],
            })
    if not predictions or not annotations:
        return {"map50": 0.0, "map75": 0.0, "map50_95": 0.0}
    with redirect_stdout(io.StringIO()):
        truth = COCO()
        truth.dataset = {
            "info": {},
            "images": images,
            "annotations": annotations,
            "categories": [{"id": i, "name": n} for i, n in enumerate(DETECTION_CLASS_NAMES, 1)],
        }
        truth.createIndex()
        ev = COCOeval(truth, truth.loadRes(predictions), "bbox")
        ev.params.imgIds = list(range(1, len(images) + 1))
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {
        "map50": round(max(0.0, float(ev.stats[1])), 4),
        "map75": round(max(0.0, float(ev.stats[2])), 4),
        "map50_95": round(max(0.0, float(ev.stats[0])), 4),
    }


def hn_rate(results: list[DetectionResult], thr: float) -> dict:
    fp_imgs = sum(1 for r in results if any(d.confidence >= thr for d in r.detections))
    fp_boxes = sum(sum(1 for d in r.detections if d.confidence >= thr) for r in results)
    n = max(1, len(results))
    return {"fp_imgs": fp_imgs, "fp_rate": round(fp_imgs / n, 4), "fp_per_img": round(fp_boxes / n, 4)}


def main() -> None:
    t0 = time.perf_counter()
    val_items = load_split(V9_VAL_IMG, V9_VAL_LBL)
    test_items = load_split(TEST_IMG, TEST_LBL)
    hn_paths = sorted(p for p in HN_DIR.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))

    detectors = {
        "ssd": SSDLiteWasteDetector(SSD_CKPT, device="auto", confidence_threshold=0.06, iou_threshold=0.55),
        "v8n": WasteDetector(V8N_CKPT, device="auto", confidence_threshold=0.06, iou_threshold=0.55, expected_backend="yolov8n"),
        "y12": WasteDetector(Y12_CKPT, device="auto", confidence_threshold=0.06, iou_threshold=0.55, expected_backend="yolo11s"),
        "y13": WasteDetector(Y13_CKPT, device="auto", confidence_threshold=0.06, iou_threshold=0.55, expected_backend="yolo11s"),
        "y14_best": WasteDetector(Y14B_CKPT, device="auto", confidence_threshold=0.06, iou_threshold=0.55, expected_backend="yolo11s"),
        "y14_last": WasteDetector(Y14L_CKPT, device="auto", confidence_threshold=0.06, iou_threshold=0.55, expected_backend="yolo11s"),
    }

    raw_val, raw_test, raw_hn = {}, {}, {}
    for k, d in detectors.items():
        print(f"Collecting {k}...", flush=True)
        raw_val[k] = collect(d, val_items)
        raw_test[k] = collect(d, test_items)
        raw_hn[k] = collect(d, hn_paths)

    singles = {
        k: {
            "val": coco_eval(val_items, raw_val[k]),
            "test": coco_eval(test_items, raw_test[k]),
            "hn28": hn_rate(raw_hn[k], 0.28),
            "hn35": hn_rate(raw_hn[k], 0.35),
        }
        for k in detectors
    }

    candidates = [
        ("V13_current_cons_ssd_y12_y13", "consensus", ("ssd", "y12", "y13"), dict(weights=(0.58, 0.88, 1.00), score_powers=(2.2, 1.0, 1.0), coord_weights=(0.10, 0.42, 0.48), single_factor=0.75, agree_bonus=0.22, iou_threshold=0.55, confidence_threshold=0.06)),
        ("V14_avg_ssd_y12_y14last", "avg", ("ssd", "y12", "y14_last"), dict(weights=(0.24, 0.32, 0.44), score_powers=(2.2, 1.0, 1.0), coord_reference_index=2, coord_snap_alpha=0.70, iou_threshold=0.55, confidence_threshold=0.06)),
        ("V14_avg_ssd_y12_y14best", "avg", ("ssd", "y12", "y14_best"), dict(weights=(0.24, 0.32, 0.44), score_powers=(2.2, 1.0, 1.0), coord_reference_index=2, coord_snap_alpha=0.70, iou_threshold=0.55, confidence_threshold=0.06)),
        ("V14_avg_ssd_v8n_y14last", "avg", ("ssd", "v8n", "y14_last"), dict(weights=(0.24, 0.30, 0.46), score_powers=(2.2, 1.0, 1.0), coord_reference_index=2, coord_snap_alpha=0.70, iou_threshold=0.55, confidence_threshold=0.06)),
        ("V14_cons_ssd_y12_y14last_sf58", "consensus", ("ssd", "y12", "y14_last"), dict(weights=(0.52, 0.86, 1.00), score_powers=(2.2, 1.0, 1.0), coord_weights=(0.08, 0.37, 0.55), single_factor=0.58, agree_bonus=0.24, iou_threshold=0.55, confidence_threshold=0.06)),
        ("V14_cons_ssd_y12_y14last_sf52", "consensus", ("ssd", "y12", "y14_last"), dict(weights=(0.52, 0.86, 1.00), score_powers=(2.2, 1.0, 1.0), coord_weights=(0.08, 0.37, 0.55), single_factor=0.52, agree_bonus=0.26, iou_threshold=0.55, confidence_threshold=0.06)),
        ("V14_cons_ssd_y12_y14last_sf48", "consensus", ("ssd", "y12", "y14_last"), dict(weights=(0.52, 0.86, 1.00), score_powers=(2.2, 1.0, 1.0), coord_weights=(0.08, 0.37, 0.55), single_factor=0.48, agree_bonus=0.28, iou_threshold=0.55, confidence_threshold=0.06)),
        ("V14_cons_ssd_y12_y14best_sf55", "consensus", ("ssd", "y12", "y14_best"), dict(weights=(0.52, 0.86, 1.00), score_powers=(2.2, 1.0, 1.0), coord_weights=(0.08, 0.37, 0.55), single_factor=0.55, agree_bonus=0.25, iou_threshold=0.55, confidence_threshold=0.06)),
        ("V14_cons_ssd_v8n_y14last_sf55", "consensus", ("ssd", "v8n", "y14_last"), dict(weights=(0.52, 0.82, 1.00), score_powers=(2.2, 1.0, 1.0), coord_weights=(0.08, 0.32, 0.60), single_factor=0.55, agree_bonus=0.25, iou_threshold=0.55, confidence_threshold=0.06)),
    ]

    def run_fusion(mode: str, keys: tuple[str, ...], opts: dict, split_dict: dict) -> list[DetectionResult]:
        n = len(split_dict[keys[0]])
        out = []
        for i in range(n):
            inputs = [split_dict[k][i] for k in keys]
            out.append(fuse_consensus_detections(inputs, **opts) if mode == "consensus" else fuse_detections(inputs, **opts))
        return out

    wbf_results = []
    for name, mode, keys, opts in candidates:
        fv = run_fusion(mode, keys, opts, raw_val)
        ft = run_fusion(mode, keys, opts, raw_test)
        fh = run_fusion(mode, keys, opts, raw_hn)
        wbf_results.append({
            "name": name,
            "mode": mode,
            "models": list(keys),
            "val": coco_eval(val_items, fv),
            "test": coco_eval(test_items, ft),
            "hn28": hn_rate(fh, 0.28),
            "hn35": hn_rate(fh, 0.35),
        })

    # Render side-by-side QA for V13 vs V14_last vs WBF_V14(ssd,y12,y14_last,sf52) vs WBF_V14+TwoStage
    QA_DIR.mkdir(parents=True, exist_ok=True)
    qa_images = [
        REAL_DIR / "images (17).jpg",
        REAL_DIR / "kho_03_don_loai_kim_loai.jpg",
        REAL_DIR / "rac_online_099.jpg",
        REAL_DIR / "1793934358083_2751854583387926042_2751854583387926042_14eb9b5b10ce60a5d5c0e84b306cae82.jpg",
        REAL_DIR / "1793936071257_2751854583387926042_2751854583387926042_a7c9789b0de22139a4f8459794c5938b.jpg",
    ]
    clf = MobileNetBatchAdapter(MobileNetClassifier(CLS_CKPT, device="auto", prefer_onnx=False))

    class _WbfWrap:
        def detect_pil(self, image: Image.Image) -> DetectionResult:
            outs = [detectors["ssd"].detect_pil(image), detectors["y12"].detect_pil(image), detectors["y14_last"].detect_pil(image)]
            return fuse_consensus_detections(
                outs,
                weights=(0.52, 0.86, 1.00),
                score_powers=(2.2, 1.0, 1.0),
                coord_weights=(0.08, 0.37, 0.55),
                single_factor=0.52,
                agree_bonus=0.26,
                iou_threshold=0.55,
                confidence_threshold=0.06,
                output_threshold=0.12,
            )

    wbf_ts = TwoStageDetector(_WbfWrap(), clf, pad_ratio=0.10, iou_threshold=0.55, scoring_mode="blend", blend_weight=0.55, min_score=0.28)
    real_qa = {}
    for p in qa_images:
        if not p.is_file():
            continue
        with Image.open(p) as opened:
            im = ImageOps.exif_transpose(opened).convert("RGB")
        r13 = DetectionResult(tuple(d for d in detectors["y13"].detect_pil(im).detections if d.confidence >= 0.28), *im.size)
        r14l = DetectionResult(tuple(d for d in detectors["y14_last"].detect_pil(im).detections if d.confidence >= 0.28), *im.size)
        outs = [detectors["ssd"].detect_pil(im), detectors["y12"].detect_pil(im), detectors["y14_last"].detect_pil(im)]
        rwbf = fuse_consensus_detections(
            outs, weights=(0.52, 0.86, 1.00), score_powers=(2.2, 1.0, 1.0),
            coord_weights=(0.08, 0.37, 0.55), single_factor=0.52, agree_bonus=0.26,
            iou_threshold=0.55, confidence_threshold=0.06, output_threshold=0.28,
        )
        rwbf_ts = wbf_ts.detect_pil(im)
        real_qa[p.name] = {
            "y13": [(d.class_id, round(d.confidence, 3)) for d in r13.detections],
            "y14_last": [(d.class_id, round(d.confidence, 3)) for d in r14l.detections],
            "wbf_v14": [(d.class_id, round(d.confidence, 3)) for d in rwbf.detections],
            "wbf_v14_ts": [(d.class_id, round(d.confidence, 3)) for d in rwbf_ts.detections],
        }
        panels = []
        for title, res in [("YOLO11s V13", r13), ("YOLO11s V14", r14l), ("WBF V14", rwbf), ("WBF V14 + TwoStage", rwbf_ts)]:
            vis = draw_detections(im.copy(), res, style="highlight")
            vis.thumbnail((520, 520), Image.Resampling.BILINEAR)
            pw, ph = vis.size
            framed = Image.new("RGB", (pw, ph + 26), (20, 24, 30))
            framed.paste(vis, (0, 26))
            ImageDraw.Draw(framed).text((8, 6), f"{title} ({len(res.detections)})", fill=(255, 255, 255))
            panels.append(framed)
        grid = Image.new("RGB", (sum(pl.width for pl in panels), max(pl.height for pl in panels)), (20, 24, 30))
        x = 0
        for pl in panels:
            grid.paste(pl, (x, 0))
            x += pl.width
        grid.save(QA_DIR / f"final_{p.stem[:26]}.jpg", quality=88)

    report = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "singles": singles,
        "wbf": wbf_results,
        "real_qa": real_qa,
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
