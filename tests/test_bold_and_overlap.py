"""Test chữ đậm, chữ công thức không đọc được và bản dịch đè lên nhau."""

from __future__ import annotations

import asyncio
import io

import docx
import pymupdf
import pytest

from app.documents.batch_translator import BatchTranslationStats
from app.documents.docx_translator import _apply_translated_slot, _extract_paragraph_slot
from app.documents.inline_math import tokenize_spans
from app.documents.inline_tags import (
    bold_pieces,
    close_tags,
    from_markdown,
    strip_tags,
    to_markdown,
)
from app.documents.page_text import _letter_of, read_page_text
from app.documents.pdf_translator import _extract_page_slots, translate_pdf_bytes


class _Translator:
    """Giữ các thẻ và làm mọi đoạn dài ra, như khi dịch sang tiếng Việt."""

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def translate_segments(self, segments, **_kwargs):
        self.sent.extend(segments)
        stats = BatchTranslationStats("en", "en", False, "vi", "private", False)
        return [s + " va them mot doan nua" for s in segments], stats


def _page(*texts: tuple[float, float, str, str]):
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    for x, y, text, font in texts:
        page.insert_text((x, y), text, fontsize=10, fontname=font)
    return doc


# ---- dấu gửi cho model ----


def test_bold_marks_make_a_round_trip() -> None:
    source = "<r100>Abstract: </r100>We train <r101>less</r101><r2> and win.</r2>"
    marked, numbers = to_markdown(source)
    assert marked == "**Abstract:** We train **less** and win."
    assert numbers == [100, 101]
    translated = from_markdown("**Tóm tắt:** Chúng tôi huấn luyện **ít hơn**.", numbers, marked)
    assert translated == "<r100>Tóm tắt:</r100> Chúng tôi huấn luyện <r101>ít hơn</r101>."


def test_text_without_partial_bold_is_sent_plain() -> None:
    assert to_markdown("<r0>one</r0><r1> two</r1>") == ("one two", [])
    assert to_markdown("<r100>one</r100><r101> two</r101>") == ("one two", [])
    assert to_markdown("<r100>2</r100> ** 3") == ("2 ** 3", [])


def test_lost_or_damaged_marks_never_reach_the_page() -> None:
    assert from_markdown("Từ khóa: mạng", [100], "**Keywords:** nets") == "<r100>Từ khóa:</r100> mạng"
    title = "**参考文献**(References)"
    assert from_markdown("* Tài liệu", [100], title) == "<r100>Tài liệu</r100>"
    assert from_markdown("Mạng ** này", [100], "This **net**") == "Mạng  này"
    assert bold_pieces("<r100>a b") == [("a b", False)]


def test_text_cut_between_two_columns_stays_bold() -> None:
    assert close_tags(["x <r100>a", "b</r100> y"]) == ["x <r100>a</r100>", "<r100>b</r100> y"]


# ---- phần PDF ----


def test_partly_bold_paragraph_keeps_its_bold_words() -> None:
    doc = _page((60, 100, "Results.", "hebo"), (102, 100, "The method needs far less time to train.", "helv"))
    slot = _extract_page_slots(doc[0], 0)[0]
    assert not slot.is_bold
    assert slot.tagged_text.startswith("<r100>Results.</r100> The method")

    out = asyncio.run(translate_pdf_bytes(doc.tobytes(), batch_translator=_Translator()))[0]
    spans = [
        span
        for block in pymupdf.open(stream=out)[0].get_text("dict")["blocks"]
        for line in block.get("lines", [])
        for span in line["spans"]
    ]
    assert "Results." in "".join(s["text"] for s in spans if s["flags"] & 16)
    assert "method" in "".join(s["text"] for s in spans if not s["flags"] & 16)
    assert "<r" not in "".join(s["text"] for s in spans)


def test_outlined_letters_count_as_bold() -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((60, 100), "Abstract:", fontsize=10, render_mode=2, border_width=0.03)
    page.insert_text((108, 100), "ordinary words", fontsize=10)
    spans = [s for b in read_page_text(page)["blocks"] for ln in b["lines"] for s in ln["spans"]]
    assert [s["text"].strip() for s in spans if s["flags"] & 16] == ["Abstract:"]


def test_line_beside_another_text_gets_its_own_box() -> None:
    doc = _page(
        (60, 700, "Received date:", "helv"),
        (200, 700, "Revised date:", "helv"),
        (60, 712, "Project funded by the national science foundation of the country", "helv"),
    )
    slots = _extract_page_slots(doc[0], 0)
    assert len(slots) == 3
    for i, a in enumerate(slots):
        for b in slots[i + 1 :]:
            shared = a.insert_rect & b.insert_rect
            assert shared.is_empty or shared.width <= 0.5 or shared.height <= 3.0  # khoảng cách dòng


def test_stamp_text_above_the_page_is_not_translated() -> None:
    doc = _page((60, 200, "Ordinary sentence of the page", "helv"))
    doc[0].add_freetext_annot(pymupdf.Rect(60, 20, 300, 40), "Signed by the office", fontsize=10)
    translator = _Translator()
    asyncio.run(translate_pdf_bytes(doc.tobytes(), batch_translator=translator))
    assert translator.sent == ["Ordinary sentence of the page"]


# ---- chữ trong công thức ----


@pytest.mark.parametrize(
    ("glyph", "letter"), [(0x72B, "𝐼"), (0x725, "𝐶"), (0x72E, "𝐿"), (0x745, "𝑖"), (0x744, "ℎ"), (0xBBA, "𝐴"), (0xDCD, "∑")]
)
def test_half_written_letters_are_recovered_from_the_glyph(glyph: int, letter: str) -> None:
    assert _letter_of("ABCDEF+CambriaMath", glyph) == letter
    assert _letter_of("Arial", glyph) is None


def test_apostrophe_in_a_formula_is_not_shown_as_a_code() -> None:
    span = {"font": "CambriaMath", "size": 10.0, "bbox": (0, 0, 10, 10), "origin": (0, 8)}
    store: list = []
    tokenize_spans([("𝐿'", span)], store)
    assert store[0].markup == "<i>L</i>'"


# ---- phần Word ----


def _bold_text(paragraph) -> str:
    return "".join(run.text for run in paragraph.runs if run.bold)


def test_word_bold_survives_translation() -> None:
    paragraph = docx.Document().add_paragraph()
    paragraph.add_run("Article 1.").bold = True
    paragraph.add_run(" The buyer pays within ")
    paragraph.add_run("30 days").bold = True
    slot = _extract_paragraph_slot(paragraph)
    marked, numbers = to_markdown(slot.serialized_text)
    assert marked == "**Article 1.** The buyer pays within **30 days**"
    _apply_translated_slot(
        slot, from_markdown("**Điều 1.** Bên mua trả trong **30 ngày**", numbers, marked)
    )
    assert paragraph.text == "Điều 1. Bên mua trả trong 30 ngày"
    assert _bold_text(paragraph) == "Điều 1.30 ngày"


def test_word_bold_survives_many_styles_and_tabs() -> None:
    document = docx.Document()
    many = document.add_paragraph()
    many.add_run("Note:").bold = True
    for n in range(10):
        many.add_run(f" word{n}").italic = bool(n % 2)
    slot = _extract_paragraph_slot(many)
    assert strip_tags(slot.serialized_text) == many.text
    assert slot.serialized_text.startswith("<r100>Note:</r100>")

    tabbed = document.add_paragraph()
    tabbed.add_run("Party A:\t")
    tabbed.add_run("Sunrise Company").bold = True
    slot = _extract_paragraph_slot(tabbed)
    _apply_translated_slot(slot, "Bên A:\tCông ty Bình Minh")
    assert tabbed.text == "Bên A:\tCông ty Bình Minh"
    assert _bold_text(tabbed).strip() == "Công ty Bình Minh"
    document.save(io.BytesIO())
