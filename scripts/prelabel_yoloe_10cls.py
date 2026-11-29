"""Local RTX 2050 10-class waste pre-labeler using Ultralytics YOLOE open-vocabulary detection.

Follows docs/ANNOTATION_CONTRACT_10CLS.md:
- Maps rich real-world prompts (including plastic trash bags and dense garbage piles) to the exact
  10 canonical classes (src.detection.schema.DETECTION_CLASS_NAMES).
- Uses explicit distractor prompts (person, motorcycle, car, empty trash bin, etc.) and suppresses
  clothes/shoes boxes worn by detected people.
- Keeps valid dense garbage-pile boxes in class `trash` (exempt from cluster-box removal).
- Emits YOLO .txt draft labels, visual overlays, contact sheet, and VRAM/throughput JSON summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.detection.schema import DETECTION_CLASS_NAMES

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Prompt -> canonical class index (0..9), or None for explicit distractor (discarded).
PROMPT_TO_CLASS: dict[str, int | None] = {
    # 0: battery
    "battery": 0,
    "AA battery": 0,
    "car battery": 0,
    "discarded battery": 0,
    # 1: biological
    "food waste": 1,
    "fruit peel": 1,
    "rotten fruit": 1,
    "vegetable scraps": 1,
    "organic waste": 1,
    # 2: cardboard
    "cardboard box": 2,
    "flattened cardboard": 2,
    "corrugated cardboard": 2,
    "broken cardboard box": 2,
    "stack of cardboard": 2,
    "egg carton": 2,
    "milk carton": 2,
    # 3: clothes (discarded only — person-overlap guard applied below)
    "discarded clothes": 3,
    "pile of old clothes": 3,
    "rag cloth": 3,
    "fabric scrap": 3,
    # 4: glass
    "glass bottle": 4,
    "glass jar": 4,
    "broken glass": 4,
    "wine bottle": 4,
    "beer bottle": 4,
    # 5: metal
    "aluminum soda can": 5,
    "tin can": 5,
    "crushed metal can": 5,
    "scrap metal": 5,
    "aerosol can": 5,
    # 6: paper
    "crumpled paper": 6,
    "newspaper litter": 6,
    "paper bag": 6,
    "paper cup": 6,
    "tissue paper trash": 6,
    # 7: plastic (includes plastic bags, sacks, bottles, styrofoam per 10-class contract)
    "plastic bottle": 7,
    "plastic bag": 7,
    "plastic grocery bag": 7,
    "white plastic bag": 7,
    "blue plastic bag": 7,
    "plastic trash bag": 7,
    "pile of plastic bags": 7,
    "woven plastic sack": 7,
    "plastic sack": 7,
    "plastic container": 7,
    "plastic cup": 7,
    "styrofoam box": 7,
    "plastic wrapper": 7,
    # 8: shoes (discarded only — person-overlap guard applied below)
    "discarded shoe": 8,
    "old sneaker": 8,
    "discarded sandal": 8,
    "flip flop": 8,
    # 9: trash (sealed garbage bags, dense mixed garbage piles, masks, butts)
    "garbage bag": 9,
    "trash bag": 9,
    "rubbish bag": 9,
    "black garbage bag": 9,
    "tied trash bag": 9,
    "sack of garbage": 9,
    "pile of garbage": 9,
    "garbage pile": 9,
    "rubbish pile": 9,
    "trash heap": 9,
    "mound of trash": 9,
    "street garbage": 9,
    "dumped garbage": 9,
    "overflowing trash": 9,
    "mixed litter": 9,
    "disposable face mask": 9,
    "cigarette butt": 9,
    # Explicit non-waste distractors (discarded; person boxes also suppress worn clothes/shoes)
    "person": None,
    "motorcycle": None,
    "motorbike": None,
    "car": None,
    "truck": None,
    "bicycle": None,
    "tree": None,
    "building": None,
    "backpack": None,
    "helmet": None,
    "street trash can": None,
    "dumpster": None,
    "dog": None,
    "cat": None,
}

CLASS_COLORS = [
    (180, 83, 9),    # battery
    (21, 128, 61),   # biological
    (146, 64, 14),   # cardboard
    (126, 34, 206),  # clothes
    (3, 105, 161),   # glass
    (71, 85, 105),   # metal
    (37, 99, 235),   # paper
    (15, 118, 110),  # plastic
    (157, 23, 77),   # shoes
    (220, 38, 38),   # trash (red highlight for visibility in review)
]

PROMPT_LIST = list(PROMPT_TO_CLASS.keys())
PERSON_PROMPT_IDX = PROMPT_LIST.index("person")


def _box_area(b: tuple[float, float, float, float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 0 else 0.0


def _containment(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> float:
    ia = _box_area(inner)
    if ia <= 0:
        return 0.0
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1) / ia


def filter_and_dedup(
    raw_boxes: list[tuple[int | None, float, tuple[float, float, float, float], str]],
    width: int,
    height: int,
    *,
    same_class_iou: float = 0.55,
    cross_class_iou: float = 0.72,
    min_px: int = 14,
) -> list[tuple[int, float, tuple[float, float, float, float], str]]:
    """Apply 10-class contract filtering: drop distractors, suppress worn clothes/shoes, dedup."""
    person_boxes: list[tuple[float, float, float, float]] = []
    vehicle_boxes: list[tuple[float, float, float, float]] = []
    candidates: list[tuple[int, float, tuple[float, float, float, float], str]] = []

    for cls_idx, conf, box, prompt in raw_boxes:
        x1 = max(0.0, min(float(width), box[0]))
        y1 = max(0.0, min(float(height), box[1]))
        x2 = max(0.0, min(float(width), box[2]))
        y2 = max(0.0, min(float(height), box[3]))
        if (x2 - x1) < min_px or (y2 - y1) < min_px:
            continue
        norm_box = (x1, y1, x2, y2)
        if cls_idx is None:
            if prompt == "person" and conf >= 0.25:
                person_boxes.append(norm_box)
            elif prompt in ("motorcycle", "motorbike", "car", "truck", "bicycle") and conf >= 0.30:
                vehicle_boxes.append(norm_box)
            continue
        candidates.append((cls_idx, conf, norm_box, prompt))

    # Drop clothes (3) / shoes (8) overlapping a detected person, and metal/glass on vehicles
    cleaned: list[tuple[int, float, tuple[float, float, float, float], str]] = []
    for cls_idx, conf, box, prompt in candidates:
        if cls_idx in (3, 8) and any(_containment(box, pb) >= 0.55 for pb in person_boxes):
            continue
        if cls_idx in (4, 5) and any(_containment(box, vb) >= 0.65 for vb in vehicle_boxes):
            continue
        cleaned.append((cls_idx, conf, box, prompt))

    # Sort descending by confidence; run class-wise NMS then cross-class coincident dedup
    cleaned.sort(key=lambda r: -r[1])
    kept: list[tuple[int, float, tuple[float, float, float, float], str]] = []
    for cand in cleaned:
        c_cls, _, c_box, _ = cand
        drop = False
        for prev in kept:
            p_cls, _, p_box, _ = prev
            ov = _box_iou(c_box, p_box)
            if c_cls == p_cls and ov >= same_class_iou:
                drop = True
                break
            if c_cls != p_cls and ov >= cross_class_iou:
                drop = True
                break
            # Suppress redundant same-class sub-box (except trash piles which may nest bags)
            if c_cls == p_cls and c_cls != 9 and _containment(c_box, p_box) >= 0.85:
                drop = True
                break
        if not drop:
            kept.append(cand)
    return kept


def run_yoloe_on_image(
    model,
    rgb: Image.Image,
    *,
    imgsz: int = 640,
    conf: float = 0.18,
    device: str = "0",
    enable_tile: bool = False,
) -> list[tuple[int, float, tuple[float, float, float, float], str]]:
    w, h = rgb.size
    bgr_full = np.asarray(rgb)[:, :, ::-1].copy()
    raw: list[tuple[int | None, float, tuple[float, float, float, float], str]] = []

    def _collect(bgr_crop: np.ndarray, ox: int, oy: int) -> None:
        res = model.predict(
            source=bgr_crop,
            conf=conf,
            iou=0.60,
            imgsz=imgsz,
            max_det=150,
            device=device,
            verbose=False,
        )[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return
        xyxy = boxes.xyxy.detach().cpu().numpy()
        scores = boxes.conf.detach().cpu().numpy()
        cls_ids = boxes.cls.detach().cpu().numpy()
        for coords, sc, cid in zip(xyxy, scores, cls_ids, strict=True):
            p_idx = int(cid)
            if not (0 <= p_idx < len(PROMPT_LIST)):
                continue
            prompt = PROMPT_LIST[p_idx]
            mapped = PROMPT_TO_CLASS[prompt]
            raw.append(
                (
                    mapped,
                    float(sc),
                    (
                        float(coords[0]) + ox,
                        float(coords[1]) + oy,
                        float(coords[2]) + ox,
                        float(coords[3]) + oy,
                    ),
                    prompt,
                )
            )

    _collect(bgr_full, 0, 0)

    if enable_tile and max(w, h) >= 220:
        # 2x2 overlapping grid (25% overlap) for dense street garbage piles
        tw = int(round(w * 0.625))
        th = int(round(h * 0.625))
        xs = [0, max(0, w - tw)]
        ys = [0, max(0, h - th)]
        for y0 in ys:
            for x0 in xs:
                crop = bgr_full[y0 : min(h, y0 + th), x0 : min(w, x0 + tw)]
                if crop.shape[0] >= 64 and crop.shape[1] >= 64:
                    _collect(crop, x0, y0)

    return filter_and_dedup(raw, w, h)


def write_yolo_txt(
    path: Path,
    dets: list[tuple[int, float, tuple[float, float, float, float], str]],
    width: int,
    height: int,
) -> None:
    lines = []
    for cls_idx, _, (x1, y1, x2, y2), _ in dets:
        xc = ((x1 + x2) / 2.0) / width
        yc = ((y1 + y2) / 2.0) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        lines.append(f"{cls_idx} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def draw_overlay(
    rgb: Image.Image,
    dets: list[tuple[int, float, tuple[float, float, float, float], str]],
) -> Image.Image:
    im = rgb.copy()
    w, h = im.size
    # Cap preview size so overlays stay fast and crisp
    scale = min(1.0, 1280.0 / max(w, h))
    if scale < 1.0:
        im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(im)
    lw = max(2, int(min(im.size) / 260))
    font = ImageFont.load_default()
    for cls_idx, conf, (x1, y1, x2, y2), prompt in dets:
        sx1, sy1, sx2, sy2 = x1 * scale, y1 * scale, x2 * scale, y2 * scale
        color = CLASS_COLORS[cls_idx % len(CLASS_COLORS)]
        draw.rectangle([sx1, sy1, sx2, sy2], outline=color, width=lw)
        tag = f"{DETECTION_CLASS_NAMES[cls_idx]} {conf:.0%}"
        tb = draw.textbbox((sx1, max(0, sy1 - 14)), tag, font=font)
        draw.rectangle([tb[0] - 2, tb[1] - 1, tb[2] + 2, tb[3] + 1], fill=color)
        draw.text((tb[0], tb[1]), tag, fill=(255, 255, 255), font=font)
    return im


def build_contact_sheet(overlay_paths: list[Path], out_path: Path, cols: int = 4, tw: int = 360, th: int = 270) -> None:
    if not overlay_paths:
        return
    rows = (len(overlay_paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), (20, 20, 20))
    font = ImageFont.load_default()
    for idx, p in enumerate(overlay_paths):
        with Image.open(p) as im:
            tile = ImageOps.contain(im.convert("RGB"), (tw, th - 18), Image.Resampling.BILINEAR)
        x0 = (idx % cols) * tw
        y0 = (idx // cols) * th
        sheet.paste(tile, (x0 + (tw - tile.width) // 2, y0 + 18 + (th - 18 - tile.height) // 2))
        draw = ImageDraw.Draw(sheet)
        draw.text((x0 + 4, y0 + 2), p.stem[:42], fill=(235, 235, 235), font=font)
    sheet.save(out_path, quality=88)


def resolve_input_images(input_paths: list[Path], limit: int) -> list[Path]:
    collected: list[Path] = []
    for p in input_paths:
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            collected.append(p)
        elif p.is_dir():
            for f in sorted(p.iterdir()):
                if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                    collected.append(f)
    if limit > 0:
        collected = collected[:limit]
    return collected


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-label waste images into 10 canonical classes with YOLOE.")
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Image file(s) or directory(s)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for labels & overlays")
    parser.add_argument("--model", type=str, default="yoloe-11m-seg.pt", help="YOLOE checkpoint name or path")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.14)
    parser.add_argument("--tile", action="store_true", help="Enable 2x2 overlapping tiling for dense piles")
    parser.add_argument("--limit", type=int, default=0, help="Optional max images to process (0 = all)")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-overlays", action="store_true", help="Skip saving overlay images")
    args = parser.parse_args()

    from ultralytics import YOLOE

    images = resolve_input_images(args.input, args.limit)
    if not images:
        raise SystemExit("No input images found.")

    weights_dir = REPO / "artifacts" / "v16_recovery" / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    model_arg = Path(args.model)
    model_path = model_arg if model_arg.is_file() else (weights_dir / args.model)

    device = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_load = time.perf_counter()
    model = YOLOE(str(model_path))
    if device != "cpu" and torch.cuda.is_available():
        model.to(f"cuda:{device}" if device.isdigit() else device)

    # Cache prompt embeddings keyed by model + prompt vocabulary so mobileclip_blt.ts is only read once
    prompt_sig = hashlib.sha256(
        f"{model_path.name}|{'||'.join(PROMPT_LIST)}".encode("utf-8")
    ).hexdigest()[:12]
    pe_cache = weights_dir / f"yoloe_pe_{prompt_sig}.pt"
    if pe_cache.is_file():
        text_pe = torch.load(pe_cache, map_location="cpu", weights_only=True)
        if device != "cpu" and torch.cuda.is_available():
            text_pe = text_pe.to(f"cuda:{device}" if device.isdigit() else device)
    else:
        prev_cwd = os.getcwd()
        try:
            os.chdir(weights_dir)
            text_pe = model.get_text_pe(PROMPT_LIST)
        finally:
            os.chdir(prev_cwd)
        torch.save(text_pe.detach().cpu(), pe_cache)
    model.set_classes(PROMPT_LIST, text_pe)
    load_s = time.perf_counter() - t_load
    print(
        f"Loaded {model_path.name} on device={device} in {load_s:.1f}s "
        f"({len(PROMPT_LIST)} prompts, pe_cache={pe_cache.name})",
        flush=True,
    )

    lbl_dir = args.out_dir / "labels"
    ov_dir = args.out_dir / "overlays"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_overlays:
        ov_dir.mkdir(parents=True, exist_ok=True)

    cls_counts = Counter()
    zero_imgs: list[str] = []
    per_image: list[dict] = []
    overlay_files: list[Path] = []

    t0 = time.perf_counter()
    for idx, img_path in enumerate(images, start=1):
        with Image.open(img_path) as opened:
            rgb = ImageOps.exif_transpose(opened).convert("RGB")
        w, h = rgb.size
        t_img = time.perf_counter()
        dets = run_yoloe_on_image(
            model, rgb, imgsz=args.imgsz, conf=args.conf, device=device, enable_tile=args.tile
        )
        ms = (time.perf_counter() - t_img) * 1000.0
        write_yolo_txt(lbl_dir / f"{img_path.stem}.txt", dets, w, h)
        if not dets:
            zero_imgs.append(img_path.name)
        for cls_idx, _, _, _ in dets:
            cls_counts[DETECTION_CLASS_NAMES[cls_idx]] += 1
        per_image.append(
            {
                "file": img_path.name,
                "size": [w, h],
                "num_boxes": len(dets),
                "ms": round(ms, 1),
                "classes": dict(Counter(DETECTION_CLASS_NAMES[d[0]] for d in dets)),
                "top_prompts": [f"{DETECTION_CLASS_NAMES[d[0]]}({d[3]}):{d[1]:.2f}" for d in dets[:6]],
            }
        )
        if not args.no_overlays:
            ov_path = ov_dir / f"{img_path.stem}.jpg"
            draw_overlay(rgb, dets).save(ov_path, quality=88)
            overlay_files.append(ov_path)
        print(
            f"[{idx:03d}/{len(images):03d}] {img_path.name} ({w}x{h}) -> {len(dets)} boxes ({ms:.0f}ms) | "
            + ", ".join(f"{k}:{v}" for k, v in Counter(DETECTION_CLASS_NAMES[d[0]] for d in dets).items()),
            flush=True,
        )

    total_s = time.perf_counter() - t0
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    )
    if overlay_files:
        build_contact_sheet(overlay_files[:24], args.out_dir / "contact_sheet.jpg")

    summary = {
        "model": model_path.name,
        "device": device,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "tile": args.tile,
        "num_images": len(images),
        "total_boxes": sum(cls_counts.values()),
        "zero_box_images": zero_imgs,
        "class_counts": dict(sorted(cls_counts.items())),
        "elapsed_s": round(total_s, 2),
        "avg_ms_per_image": round(total_s * 1000.0 / max(1, len(images)), 1),
        "peak_vram_mb": peak_vram_mb,
        "per_image": per_image,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\nDONE: {len(images)} imgs, {summary['total_boxes']} boxes, "
        f"avg={summary['avg_ms_per_image']} ms/img, peak_vram={peak_vram_mb} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
