"""Trang scan: đo cỡ chữ, chữ đậm, dải màu trên ảnh và che chữ gốc."""

from __future__ import annotations

import pymupdf
import pytest

from app.core.config import PaddleLayoutSettings
from app.documents import scanned_page
from app.documents.paddle_layout import _parse_ocr_lines, render_page_rgb_array
from app.documents.pdf_slots import _slots_from_scan

BODY = [
    "The committee reviewed every application that arrived before",
    "the end of March and wrote to each applicant about the result",
    "of the review, including the reasons for each decision made.",
]


@pytest.fixture
def scan(monkeypatch):
    page = pymupdf.open().new_page(width=595, height=842)
    page.draw_rect((40, 60, 555, 100), color=None, fill=(0.0, 0.3, 0.5))
    page.insert_text((60, 88), "Annual report", fontsize=22, fontname="helv", color=(1, 1, 1))
    page.insert_text((60, 140), "Review of applications", fontsize=10, fontname="hebo")
    for i, text in enumerate(BODY):
        page.insert_text((60, 153 + i * 12), text, fontsize=10, fontname="helv")

    rendered = render_page_rgb_array(page, scanned_page.SCAN_DPI)
    scale = rendered[1]
    # OCR giả: đúng chữ và khung như trên trang
    found = [
        (tuple(v * scale for v in line["bbox"]), line["spans"][0]["text"], 0.99)
        for block in page.get_text("dict")["blocks"]
        for line in block["lines"]
    ]
    monkeypatch.setattr(scanned_page, "_read_text", lambda image, lang: found)
    return page.rect, scanned_page.read_scanned_page(page.rect, PaddleLayoutSettings(), "auto", rendered)


def test_heading_right_above_a_paragraph_stays_bold(scan):
    _, result = scan
    bold = {line.text: line.bold for line in result.lines}
    assert bold["Review of applications"]
    assert not any(bold[text] for text in BODY)


def test_paragraph_lines_share_one_size(scan):
    _, result = scan
    assert len({line.size for line in result.lines if line.text in BODY}) == 1


def test_coloured_band_is_measured(scan):
    _, result = scan
    assert len(result.bands) == 1
    band = result.bands[0][0]
    assert band.y0 == pytest.approx(60, abs=1.5) and band.y1 == pytest.approx(100, abs=1.5)


def test_slots_cover_the_scanned_letters(scan):
    frame, result = scan
    slots = _slots_from_scan(frame, 0, result, [])
    assert " ".join(BODY) in [slot.text for slot in slots]
    for line in result.lines:
        middle = ((line.rect.x0 + line.rect.x1) / 2, (line.rect.y0 + line.rect.y1) / 2)
        assert any(area.contains(middle) for slot in slots for area, _ in slot.cover)


def _ocr_result(*items):
    return [{
        "rec_texts": [text for text, _ in items],
        "rec_scores": [0.99] * len(items),
        "rec_polys": [points for _, points in items],
        "rec_boxes": [
            [min(p[0] for p in points), min(p[1] for p in points), max(p[0] for p in points), max(p[1] for p in points)]
            for _, points in items
        ],
    }]


WATERMARK = ("DRAFT", [[324, 1694], [798, 1354], [898, 1495], [424, 1835]])


def test_slanted_watermark_is_left_in_the_picture() -> None:
    # Dòng bình thường của trang scan đặt hơi lệch
    line = ("Order form", [[133, 800], [302, 806], [301, 844], [132, 838]])
    assert [text for _, text, _ in _parse_ocr_lines(_ocr_result(line, WATERMARK))] == ["Order form"]


def test_page_scanned_at_an_angle_is_still_read() -> None:
    assert [text for _, text, _ in _parse_ocr_lines(_ocr_result(WATERMARK))] == ["DRAFT"]
