"""Trang PDF nằm ngang phải được dịch và giữ nguyên hướng xem."""

import asyncio

import pymupdf
import pytest

from app.documents.pdf_translator import translate_pdf_bytes
from app.documents.pdf_upright import make_upright, turn_norm_rect

LINES = ("Quarterly report on the harbour", "The harbour was closed for repairs in March")


def _page(text_angle, flag, crop=False):
    """Trang có hai dòng chữ vẽ xoay `text_angle` độ và cờ `/Rotate` bằng `flag`."""
    doc = pymupdf.open()
    page = doc.new_page(width=500, height=600)
    if crop:
        page.set_cropbox(pymupdf.Rect(20, 30, 480, 560))
    x, y, dx, dy = {
        0: (80, 100, 0, 60), 90: (100, 450, 60, 0), 180: (400, 450, 0, -60), 270: (380, 80, -60, 0)
    }[text_angle]
    for n, text in enumerate(LINES):
        page.insert_text((x + dx * n, y + dy * n), text, fontsize=11, rotate=text_angle)
    words = page.search_for("harbour was closed")[0]
    page.insert_link({"kind": pymupdf.LINK_URI, "from": words, "uri": "https://example.com/a"})
    page.set_rotation(flag)
    return pymupdf.open(stream=doc.tobytes())


def _translate(doc, change, **callbacks):
    class _Fake:
        async def translate_segments(self, segments, segment_cb=None, **_):
            out = [change(text) for text in segments]
            for n, text in enumerate(out if segment_cb else []):
                segment_cb(n, text)
            return out, None

    out, _, _, metas = asyncio.run(
        translate_pdf_bytes(doc.tobytes(), batch_translator=_Fake(), **callbacks)
    )
    return pymupdf.open(stream=out), metas


def _directions(page):
    return {
        tuple(round(v) for v in line["dir"])
        for block in page.get_text("dict")["blocks"] for line in block.get("lines") or []
    }


@pytest.mark.parametrize("crop", [False, True])
@pytest.mark.parametrize("flag", [0, 90, 180, 270])
@pytest.mark.parametrize("text_angle", [0, 90, 180, 270])
def test_turning_upright_and_back_changes_nothing(text_angle, flag, crop) -> None:
    doc = _page(text_angle, flag, crop)
    before = doc[0].get_pixmap()
    turn = make_upright(doc, 0)
    page = doc[0]
    assert page.rotation == 0 and _directions(page) == {(1, 0)}
    (link,) = page.get_links()
    assert "harbour was closed" in " ".join(page.get_textbox(link["from"] + (-1, 0, 1, 0)).split())
    page.set_rotation(turn)
    after = page.get_pixmap()
    assert (before.width, before.height) == (after.width, after.height)
    assert before.samples == after.samples


@pytest.mark.parametrize("text_angle, flag", [(90, 90), (90, 0), (270, 0), (0, 90), (180, 0)])
def test_sideways_page_is_translated_and_keeps_its_look(text_angle, flag) -> None:
    doc = _page(text_angle, flag)
    shown = doc[0].rect
    out, (meta,) = _translate(doc, lambda text: f"Dịch {len(text)} chữ sang tiếng Việt")
    page = out[0]
    text = " ".join(page.get_text().split())
    assert "harbour" not in text and text.count("tiếng Việt") == 2
    assert page.rect == shown and (meta.width, meta.height) == (shown.width, shown.height)
    assert [link["uri"] for link in page.get_links()] == ["https://example.com/a"]
    # Chữ dịch nằm đúng chỗ chữ gốc và cùng hướng xem
    before = [pymupdf.Rect(b[:4]) * doc[0].rotation_matrix for b in doc[0].get_text("blocks")]
    after = [pymupdf.Rect(b[:4]) * page.rotation_matrix for b in page.get_text("blocks")]
    assert all(any(new.intersects(old) for new in after) for old in before)
    for box in meta.boxes:
        x, y, w, h = box.orig_norm_rect
        rect = pymupdf.Rect(x, y, x + w, y + h) * pymupdf.Matrix(shown.width, shown.height)
        assert any(rect.contains((old.tl + old.br) / 2) for old in before)


def test_longer_translation_grows_a_sideways_page_across() -> None:
    doc = _page(90, 0)
    for n in range(2, 7):
        doc[0].insert_text((100 + 60 * n, 450), f"Extra paragraph number {n} in the report", fontsize=11, rotate=90)
    out, (meta,) = _translate(doc, lambda text: "Bản dịch này dài hơn bản gốc rất nhiều lần. " * 12)
    page = out[0]
    assert page.rect.height == 600 and page.rect.width > 500
    assert (meta.width, meta.height) == (round(page.rect.width, 2), 600)
    assert abs(meta.width / meta.original_height - 500 / 600) < 0.001


def test_side_label_does_not_turn_the_page() -> None:
    doc = _page(0, 0)
    doc[0].insert_text((20, 500), "Side label", fontsize=9, rotate=90)
    assert make_upright(doc, 0) == 0
    assert (0, -1) in _directions(doc[0])


def test_preview_blocks_skip_sideways_pages() -> None:
    def shown(doc):
        seen = []
        _translate(doc, lambda text: f"Dịch {text}", on_blocks=seen.extend)
        return seen

    assert shown(_page(90, 90)) and not shown(_page(90, 0))


def test_turned_rectangle() -> None:
    rect = (0.1, 0.2, 0.3, 0.05)
    assert turn_norm_rect(rect, 0) == rect
    assert turn_norm_rect(rect, 90) == (0.75, 0.1, 0.05, 0.3)
    assert turn_norm_rect(turn_norm_rect(rect, 90), 270) == rect
    assert turn_norm_rect(rect, 180) == (0.6, 0.75, 0.3, 0.05)
