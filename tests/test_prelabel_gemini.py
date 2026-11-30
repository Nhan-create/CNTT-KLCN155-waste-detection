from __future__ import annotations

from pathlib import Path

from scripts.prelabel_gemini_10cls import load_gemini_api_key, parse_gemini_detections
from scripts.prelabel_yoloe_10cls import filter_and_dedup


def test_parse_gemini_detections_maps_1000_scale_and_filters_invalid():
    raw = """```json
    [
      {"label": "plastic", "box_2d": [100, 200, 300, 500], "confidence": 0.92},
      {"label": "trash", "box_2d": [50, 50, 990, 990], "confidence": 0.85},
      {"label": "unknown_class", "box_2d": [10, 10, 100, 100], "confidence": 0.9},
      {"label": "paper", "box_2d": [100, 100, 102, 102], "confidence": 0.9},
      {"label": "plastic", "box_2d": [0, 0, 1000, 1000], "confidence": 0.9}
    ]
    ```"""
    parsed = parse_gemini_detections(raw, width=1000, height=800)
    # Keeps valid plastic + full-frame trash pile; drops unknown_class, tiny 2px paper, and full-frame non-trash
    assert len(parsed) == 2
    cls0, conf0, box0, _ = parsed[0]
    assert cls0 == 7  # plastic
    assert abs(conf0 - 0.92) < 1e-6
    assert box0 == (200.0, 80.0, 500.0, 240.0)
    assert parsed[1][0] == 9  # trash


def test_parse_gemini_dedup_keeps_nested_foreground_on_trash_pile():
    raw = """[
      {"label": "trash", "box_2d": [200, 100, 800, 900], "confidence": 0.88},
      {"label": "plastic", "box_2d": [300, 200, 450, 350], "confidence": 0.91},
      {"label": "plastic", "box_2d": [305, 205, 448, 348], "confidence": 0.72}
    ]"""
    raw_dets = parse_gemini_detections(raw, width=1000, height=1000)
    cleaned = filter_and_dedup(raw_dets, width=1000, height=1000, min_px=12)
    # Duplicate plastic removed; distinct foreground plastic + background trash pile both preserved
    assert len(cleaned) == 2
    assert {d[0] for d in cleaned} == {7, 9}


def test_load_gemini_api_key_reads_env_local(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    (tmp_path / ".env.local").write_text('GEMINI_API_KEY="test-key-123"\n', encoding="utf-8")
    assert load_gemini_api_key(tmp_path) == "test-key-123"
