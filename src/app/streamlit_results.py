"""Streamlit status, classification, and detection result panels."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import streamlit as st
from PIL import Image

from src.app.classifier_service import ClassificationOutput, summarize_bin_guidance
from src.app.detection_logic import (
    ImageDetectionOutput,
    annotated_filename,
    count_rows,
    detection_rows,
)
from src.app.style import StatusTone, status_markup


def render_status(message: str, tone: StatusTone = "neutral", target=None) -> None:
    container = st if target is None else target
    container.markdown(status_markup(message, tone), unsafe_allow_html=True)


def _rows_to_csv_bytes(rows: list[dict[str, object]]) -> bytes:
    columns = list(rows[0]) if rows else ["Loại rác", "Độ tin cậy", "Vị trí (x1, y1, x2, y2)"]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def render_classification_result(
    image: Image.Image, output: ClassificationOutput, filename: str
) -> None:
    st.subheader(f"Kết quả phân loại: {filename}")
    preview, details = st.columns([3, 2], gap="large")
    with preview:
        st.caption("Ảnh đã tải lên")
        st.image(image, width="stretch")
        st.caption(f"Kích thước gốc: {image.width} x {image.height} px | Định dạng: RGB")
    with details:
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Loại rác dự đoán", output.class_name_vi)
        with m2:
            st.metric("Độ tin cậy", f"{output.confidence:.1%}")
        with m3:
            st.metric("Thời gian xử lý", f"{output.processing_ms:.0f} ms")
        st.markdown("**Hướng dẫn phân loại rác tại nguồn:**")
        render_status(
            f"{output.bin_name}: {output.bin_guide}",
            "success" if "Tái chế" in output.bin_name or "hữu cơ" in output.bin_name else "neutral",
        )

        st.markdown("**Phân phối xác suất Top 5 lớp rác liên quan (Softmax):**")
        for _, cls_vi, prob in output.top_probabilities:
            st.write(f"• **{cls_vi}**: `{prob:.2%}`")
            st.progress(float(prob))


def _short_display_name(filename: str, max_len: int = 40) -> str:
    if len(filename) <= max_len:
        return filename
    p = Path(filename)
    stem = p.stem
    suffix = p.suffix
    keep_head = max(12, max_len - len(suffix) - 11)
    return f"{stem[:keep_head]}...{stem[-7:]}{suffix}"


def render_detection_result(output: ImageDetectionOutput, index: int) -> None:
    short_name = _short_display_name(output.original_name)
    st.subheader(f"Ảnh {index + 1}: {short_name}")
    if short_name != output.original_name:
        st.caption(f"Tệp gốc: `{output.original_name}` ({output.result.image_width} × {output.result.image_height} px)")
    preview, details = st.columns([3, 2], gap="large")
    with preview:
        st.image(output.annotated_png, width="stretch")
        st.download_button(
            "Tải ảnh kết quả (.PNG)",
            data=output.annotated_png,
            file_name=annotated_filename(output.original_name),
            mime="image/png",
            key=f"download-image-{index}",
            on_click="ignore",
        )
    with details:
        m1, m2 = st.columns(2)
        with m1:
            st.metric("Số khung dự đoán", len(output.result.detections))
        with m2:
            st.metric("Thời gian xử lý", f"{output.processing_ms:.0f} ms")
        rows = detection_rows(output.result, output.details)
        if rows:
            compact_rows = [
                {"Loại rác": r["Loại rác"], "Độ tin cậy": r["Độ tin cậy"]}
                for r in rows
            ]
            st.dataframe(compact_rows, width="stretch", hide_index=True)
            st.dataframe(count_rows(output.result), width="stretch", hide_index=True)
            for message, tone in summarize_bin_guidance(
                detection.class_id for detection in output.result.detections
            ):
                render_status(message, tone)
        else:
            render_status("Không có khung dự đoán đạt ngưỡng tin cậy.", "warning")

        st.download_button(
            "Tải bảng phát hiện (.CSV)",
            data=_rows_to_csv_bytes(rows),
            file_name=f"{Path(annotated_filename(output.original_name)).stem}.csv",
            mime="text/csv",
            key=f"download-csv-{index}",
            on_click="ignore",
        )
    if rows:
        with st.expander("Bảng tọa độ & chi tiết phân loại đầy đủ", expanded=False):
            st.dataframe(rows, width="stretch", hide_index=True)
