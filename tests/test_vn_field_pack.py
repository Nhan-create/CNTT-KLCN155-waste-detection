"""Unit tests for Task 4 Vietnamese street waste & Hard Negative pack tooling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from scripts.acquire_vn_field_pack import has_vn_waste_keyword, is_clean_gc3_real_scene
from scripts.verify_vn_field_pack import dhash64_im, evaluate_pack_gates, render_48_sheet


def test_evaluate_pack_gates_pass_and_fail_conditions() -> None:
    ok = evaluate_pack_gates(
        pos_count=1200,
        hn_count=600,
        min_pos=1000,
        min_hn=500,
        exact_leaks=0,
        near_leaks=0,
        oversized=0,
        max_side=1280,
        schema_error_count=0,
        empty_pos=0,
        nonempty_hn=0,
    )
    assert ok == []

    bad = evaluate_pack_gates(
        pos_count=900,
        hn_count=400,
        min_pos=1000,
        min_hn=500,
        exact_leaks=1,
        near_leaks=2,
        oversized=3,
        max_side=1280,
        schema_error_count=1,
        empty_pos=2,
        nonempty_hn=1,
    )
    assert len(bad) == 5
    assert any("Positive images" in msg for msg in bad)
    assert any("Hard Negative images" in msg for msg in bad)
    assert any("Protected leakage" in msg for msg in bad)
    assert any("Oversized images" in msg for msg in bad)
    assert any("Label issues" in msg for msg in bad)


def test_is_clean_gc3_real_scene_filters_white_cutout() -> None:
    white_cutout = Image.new("RGB", (256, 256), (252, 252, 252))
    assert not is_clean_gc3_real_scene(white_cutout)

    flat_icon = Image.new("RGB", (256, 256), (40, 120, 220))
    assert not is_clean_gc3_real_scene(flat_icon)

    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:256, 0:256]
    street_arr = np.stack(
        [
            np.clip((xx * 0.7 + rng.integers(0, 40, size=(256, 256))), 15, 220),
            np.clip((yy * 0.7 + rng.integers(0, 40, size=(256, 256))), 15, 220),
            np.clip(((255 - xx) * 0.6 + rng.integers(0, 40, size=(256, 256))), 15, 220),
        ],
        axis=-1,
    ).astype(np.uint8)
    street_img = Image.fromarray(street_arr, mode="RGB")
    assert is_clean_gc3_real_scene(street_img)


def test_has_vn_waste_keyword() -> None:
    assert has_vn_waste_keyword("Một đống rác thải bên vỉa hè TP.HCM")
    assert has_vn_waste_keyword("Có thùng rác màu xanh gần gốc cây")
    assert not has_vn_waste_keyword("Người phụ nữ chạy xe máy qua ngã tư đông đúc")


def test_dhash_and_render_48_sheet(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()
    lbl_dir.mkdir()

    rng = np.random.default_rng(7)
    arr = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
    im = Image.fromarray(arr, mode="RGB")
    p = img_dir / "sample_0001.jpg"
    im.save(p, quality=90)
    (lbl_dir / "sample_0001.txt").write_text("9 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    h1 = dhash64_im(im)
    h2 = dhash64_im(Image.open(p))
    assert (h1 ^ h2).bit_count() <= 2

    out_sheet = tmp_path / "sheet.jpg"
    render_48_sheet([p], lbl_dir, out_sheet)
    assert out_sheet.is_file()
    with Image.open(out_sheet) as sh:
        assert sh.size[0] > 0 and sh.size[1] > 0
