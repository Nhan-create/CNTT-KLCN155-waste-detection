"""Fast local Streamlit tool for human verification of 10-class Gold Benchmark labels.

Usage:
    streamlit run scripts/review_gold_app.py --server.port 8502 -- --gold-dir data/benchmark_gold_v16 --split val
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.app.presentation import DISPLAY_NAMES_VI
from src.detection.schema import DETECTION_CLASS_NAMES

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLASS_COLORS = [
    (180, 83, 9), (21, 128, 61), (146, 64, 14), (126, 34, 206), (3, 105, 161),
    (71, 85, 105), (37, 99, 235), (15, 118, 110), (157, 23, 77), (220, 38, 38),
]

st.set_page_config(page_title="Gold Label Reviewer (10-Class V16)", layout="wide")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gold-dir", type=Path, default=REPO / "data" / "benchmark_gold_v16")
    parser.add_argument("--split", choices=("val", "test", "calibration_20"), default="calibration_20")
    args, _ = parser.parse_known_args(sys.argv[1:])
    return args


def load_manifest(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    records = raw.get("records", []) if isinstance(raw, dict) else raw
    return {r["key"]: r for r in records if isinstance(r, dict) and "key" in r}


def save_manifest(path: Path, data: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"records": [data[k] for k in sorted(data.keys())]}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_boxes(lbl_path: Path) -> list[tuple[int, float, float, float, float]]:
    if not lbl_path.is_file():
        return []
    out = []
    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ps = line.strip().split()
        if len(ps) >= 5:
            out.append((int(ps[0]), float(ps[1]), float(ps[2]), float(ps[3]), float(ps[4])))
    return out


def write_boxes(lbl_path: Path, boxes: list[tuple[int, float, float, float, float]]) -> None:
    lbl_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for c, xc, yc, bw, bh in boxes]
    lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def draw_numbered_boxes(im: Image.Image, boxes: list[tuple[int, float, float, float, float]]) -> Image.Image:
    out = im.copy()
    w, h = out.size
    scale = min(1.0, 1200.0 / max(w, h))
    if scale < 1.0:
        out = out.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
    sw, sh = out.size
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    lw = max(2, int(min(sw, sh) / 240))
    for i, (cid, xc, yc, bw, bh) in enumerate(boxes, start=1):
        x1 = (xc - bw / 2) * sw
        y1 = (yc - bh / 2) * sh
        x2 = (xc + bw / 2) * sw
        y2 = (yc + bh / 2) * sh
        col = CLASS_COLORS[cid % 10]
        draw.rectangle([x1, y1, x2, y2], outline=col, width=lw)
        tag = f"#{i} {DETECTION_CLASS_NAMES[cid]}"
        tb = draw.textbbox((x1, max(0, y1 - 14)), tag, font=font)
        draw.rectangle([tb[0] - 2, tb[1] - 1, tb[2] + 2, tb[3] + 1], fill=col)
        draw.text((tb[0], tb[1]), tag, fill=(255, 255, 255), font=font)
    return out


def main() -> None:
    args = parse_args()
    st.title("Kiểm duyệt nhãn 10 lớp — Gold Benchmark V16")

    with st.sidebar:
        gold_dir = Path(st.text_input("Thư mục Gold Benchmark", value=str(args.gold_dir)))
        split_opts = ("calibration_20", "val", "test")
        split = st.selectbox(
            "Tập dữ liệu",
            split_opts,
            index=split_opts.index(args.split) if args.split in split_opts else 0,
        )
        only_unverified = st.checkbox("Chỉ hiện ảnh chưa duyệt", value=True)

    if split == "calibration_20":
        img_dir = gold_dir / "calibration_20" / "images"
        lbl_dir = gold_dir / "calibration_20" / "labels"
    else:
        img_dir = gold_dir / "images" / split
        lbl_dir = gold_dir / "labels" / split
    manifest_path = gold_dir / "gold_manifest.json"
    if not img_dir.is_dir():
        st.warning(f"Chưa tìm thấy thư mục ảnh: {img_dir}")
        st.stop()

    manifest = load_manifest(manifest_path)
    all_imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    verified_total = sum(1 for p in all_imgs if manifest.get(f"{split}/{p.name}", {}).get("human_verified") is True)
    st.sidebar.metric("Đã duyệt", f"{verified_total} / {len(all_imgs)}")

    # Per-class verified counter
    cls_cnt = Counter()
    for p in all_imgs:
        if manifest.get(f"{split}/{p.name}", {}).get("human_verified") is True:
            for cid, *_ in read_boxes(lbl_dir / f"{p.stem}.txt"):
                cls_cnt[DETECTION_CLASS_NAMES[cid]] += 1
    st.sidebar.json({n: cls_cnt.get(n, 0) for n in DETECTION_CLASS_NAMES})

    queue = [
        p for p in all_imgs
        if not only_unverified or manifest.get(f"{split}/{p.name}", {}).get("human_verified") is not True
    ]
    if not queue:
        st.success(f"Đã duyệt 100% ({len(all_imgs)} ảnh) trong tập `{split}`!")
        st.stop()

    idx = st.number_input("Chỉ số ảnh", min_value=0, max_value=len(queue) - 1, value=0, step=1)
    img_path = queue[int(idx)]
    lbl_path = lbl_dir / f"{img_path.stem}.txt"
    key = f"{split}/{img_path.name}"
    boxes = read_boxes(lbl_path)

    with Image.open(img_path) as opened:
        rgb = ImageOps.exif_transpose(opened).convert("RGB")

    col_img, col_edit = st.columns([3, 2])
    rec = manifest.get(key, {})
    slice_tag = rec.get("slice", "n/a")
    src_tag = rec.get("source", "n/a")
    with col_img:
        st.subheader(f"{img_path.name} ({rgb.size[0]}x{rgb.size[1]}) — {len(boxes)} khung")
        st.caption(f"Slice: `{slice_tag}` · Nguồn: `{src_tag}` · Đã duyệt: `{rec.get('human_verified', False)}`")
        st.image(draw_numbered_boxes(rgb, boxes), use_container_width=True)

    with col_edit:
        st.subheader("Chỉnh sửa nhanh từng khung")
        updated_boxes: list[tuple[int, float, float, float, float]] = []
        for i, (cid, xc, yc, bw, bh) in enumerate(boxes):
            c1, c2 = st.columns([3, 1])
            new_cls = c1.selectbox(
                f"Khung #{i + 1}",
                options=list(range(len(DETECTION_CLASS_NAMES))),
                index=cid,
                format_func=lambda k: f"{DETECTION_CLASS_NAMES[k]} ({DISPLAY_NAMES_VI[DETECTION_CLASS_NAMES[k]]})",
                key=f"cls_{key}_{i}",
            )
            drop = c2.checkbox("Xóa", key=f"del_{key}_{i}")
            if not drop:
                updated_boxes.append((int(new_cls), xc, yc, bw, bh))

        with st.expander("Thêm khung mới (tọa độ chuẩn hóa 0..1)"):
            ac1, ac2, ac3, ac4, ac5 = st.columns(5)
            add_cls = ac1.selectbox("Lớp", list(range(10)), format_func=lambda k: DETECTION_CLASS_NAMES[k], key=f"add_c_{key}")
            ax1 = ac2.number_input("x1", 0.0, 1.0, 0.05, 0.05, key=f"ax1_{key}")
            ay1 = ac3.number_input("y1", 0.0, 1.0, 0.25, 0.05, key=f"ay1_{key}")
            ax2 = ac4.number_input("x2", 0.0, 1.0, 0.95, 0.05, key=f"ax2_{key}")
            ay2 = ac5.number_input("y2", 0.0, 1.0, 0.95, 0.05, key=f"ay2_{key}")
            if st.button("Thêm khung này", key=f"add_btn_{key}"):
                if ax2 > ax1 + 0.01 and ay2 > ay1 + 0.01:
                    boxes.append((int(add_cls), (ax1 + ax2) / 2, (ay1 + ay2) / 2, ax2 - ax1, ay2 - ay1))
                    write_boxes(lbl_path, boxes)
                    st.rerun()

        b1, b2, b3 = st.columns(3)
        if b1.button("Lưu & Duyệt", type="primary", use_container_width=True):
            write_boxes(lbl_path, updated_boxes)
            manifest[key] = {**rec, "key": key, "split": split, "file": img_path.name, "human_verified": True, "num_boxes": len(updated_boxes)}
            save_manifest(manifest_path, manifest)
            st.rerun()
        if b2.button("Hard Negative (0 box)", use_container_width=True):
            write_boxes(lbl_path, [])
            manifest[key] = {**rec, "key": key, "split": split, "file": img_path.name, "human_verified": True, "num_boxes": 0, "hard_negative": True}
            save_manifest(manifest_path, manifest)
            st.rerun()
        if b3.button("Loại bỏ ảnh", use_container_width=True):
            img_path.unlink(missing_ok=True)
            lbl_path.unlink(missing_ok=True)
            manifest.pop(key, None)
            save_manifest(manifest_path, manifest)
            st.rerun()


if __name__ == "__main__":
    main()
