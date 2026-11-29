"""Unit tests for YOLOE 10-class pre-labeler filtering and contract rules."""

from __future__ import annotations

from scripts.prelabel_yoloe_10cls import PROMPT_TO_CLASS, filter_and_dedup
from src.detection.schema import DETECTION_CLASS_NAMES


def test_prompt_mapping_stays_within_canonical_10_classes() -> None:
    mapped = {v for v in PROMPT_TO_CLASS.values() if v is not None}
    assert mapped == set(range(len(DETECTION_CLASS_NAMES)))
    assert PROMPT_TO_CLASS["person"] is None
    assert PROMPT_TO_CLASS["motorcycle"] is None
    assert PROMPT_TO_CLASS["plastic bag"] == DETECTION_CLASS_NAMES.index("plastic")
    assert PROMPT_TO_CLASS["pile of plastic bags"] == DETECTION_CLASS_NAMES.index("plastic")
    assert PROMPT_TO_CLASS["garbage pile"] == DETECTION_CLASS_NAMES.index("trash")
    assert PROMPT_TO_CLASS["garbage bag"] == DETECTION_CLASS_NAMES.index("trash")
    assert PROMPT_TO_CLASS["street garbage"] == DETECTION_CLASS_NAMES.index("trash")


def test_filter_suppresses_worn_clothes_and_keeps_discarded_pile() -> None:
    raw = [
        # Person riding motorbike on the right
        (None, 0.85, (500, 100, 700, 500), "person"),
        (None, 0.80, (480, 250, 720, 540), "motorcycle"),
        # Worn clothes/shoes inside person box -> must be dropped
        (3, 0.65, (530, 180, 670, 380), "discarded clothes"),
        (8, 0.60, (560, 440, 640, 495), "discarded shoe"),
        # Vehicle headlight misread as glass -> must be dropped
        (4, 0.55, (510, 300, 580, 360), "glass bottle"),
        # Real street garbage pile + foreground plastic bag + nested black bag -> all kept
        (9, 0.72, (20, 200, 420, 580), "garbage pile"),
        (9, 0.68, (60, 320, 180, 460), "black garbage bag"),
        (7, 0.78, (190, 340, 310, 480), "plastic bag"),
    ]
    kept = filter_and_dedup(raw, width=800, height=600)
    kept_classes = sorted(d[0] for d in kept)
    # Only plastic(7) + two trash(9) boxes survive; worn clothes(3), shoes(8), vehicle glass(4) dropped
    assert kept_classes == [7, 9, 9]
