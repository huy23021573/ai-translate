"""Bản dịch dài hơn thì xuống dòng và đẩy phần dưới xuống, không được thu nhỏ chữ."""

import asyncio

import pymupdf

from app.documents.page_reflow import TextBox, plan_page
from app.documents.pdf_translator import translate_pdf_bytes


class _Longer:
    async def translate_segments(self, segments, **_):
        return [f"{text} " + "bản dịch dài hơn " * 12 for text in segments], None


def _translate(doc):
    out, _, _, metas = asyncio.run(
        translate_pdf_bytes(doc.tobytes(), batch_translator=_Longer())
    )
    return pymupdf.open(stream=out), metas


def _lines(page):
    return [
        (pymupdf.Rect(line["bbox"]), line["spans"][0]["size"], "".join(s["text"] for s in line["spans"]))
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines", [])
    ]


def _full_page():
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    for n in range(12):
        page.insert_text((40, 40 + 20 * n), f"Sentence number {n} of the page.", fontsize=10)
    page.draw_line((30, 270), (370, 270))
    page.draw_line((30, 20), (30, 270))
    page.insert_link(
        {"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(340, 250, 368, 264), "uri": "https://example.com"}
    )
    return doc


def test_long_translation_wraps_at_the_original_size() -> None:
    out, metas = _translate(_full_page())
    lines = _lines(out[0])
    assert {round(size, 1) for _, size, _ in lines} == {10.0}
    assert "".join(text for *_, text in lines).count("Sentence") == 12
    assert out[0].rect.height > 300
    assert metas[0].original_height == 300 and metas[0].height > 300


def test_lines_do_not_overlap_and_the_rest_moves_down() -> None:
    page = _translate(_full_page())[0][0]
    boxes = sorted((rect for rect, *_ in _lines(page)), key=lambda r: r.y0)
    # Khung dòng của font cao hơn chữ một chút
    assert all(b.y0 - a.y0 > 9.0 for a, b in zip(boxes, boxes[1:]))
    rules = [d["rect"] for d in page.get_drawings()]
    assert max(r.y1 for r in rules) > boxes[-1].y1 - 3.0
    link = page.get_links()[0]["from"]
    assert any(
        abs(rect.y0 - link.y0) < 12 for rect, _, text in _lines(page) if "number 11" in text
    )


def test_short_translation_keeps_the_page_unchanged() -> None:
    class _Same:
        async def translate_segments(self, segments, **_):
            return ["Câu ngắn." for _ in segments], None

    out = asyncio.run(translate_pdf_bytes(_full_page().tobytes(), batch_translator=_Same()))[0]
    assert pymupdf.open(stream=out)[0].rect.height == 300


def test_paragraph_gap_matches_the_original() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=500)
    y = 60
    for name in ("First", "Second", "Third"):
        for n in range(4):
            start = name if n == 0 else "and"
            page.insert_text((40, y), f"{start} some plain words that fill this line of the text", fontsize=10)
            y += 12
        y += 8
    for translate in (_Longer(), _Shorter()):
        out = asyncio.run(translate_pdf_bytes(doc.tobytes(), batch_translator=translate))[0]
        lines = sorted(_lines(pymupdf.open(stream=out)[0]), key=lambda item: item[0].y0)
        for name in ("Second", "Third"):
            at = next(i for i, item in enumerate(lines) if name in item[2])
            step = lines[at][0].y0 - lines[at - 1][0].y0
            # Hai dòng gốc ở chỗ ngắt đoạn cách nhau 20pt
            assert 17.0 <= step <= 24.0, (name, step)


class _Shorter:
    async def translate_segments(self, segments, **_):
        return [" ".join(text.split()[:14]) for text in segments], None


def test_short_numbers_in_tables_are_kept() -> None:
    from app.documents.batch_translator import is_translatable_segment

    assert not any(map(is_translatable_segment, ("100K", "1.5M", "~20 B")))
    assert all(map(is_translatable_segment, ("100 km", "12 months", "K-means")))


def _table_page():
    """Bảng ba cột kẻ ngang: nhãn dài phải dịch, hai cột số giữ nguyên."""
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    for n in range(8):
        y = 60 + 14 * n
        page.insert_text((40, y), f"Label number {n} here", fontsize=10)
        page.insert_text((200, y), f"{n}.4{n}", fontsize=10)
        page.insert_text((300, y), f"{n}7.1{n}%", fontsize=10)
        page.draw_line((30, y + 3), (370, y + 3))
    return doc


def _dark_rows(page, clip) -> list[int]:
    pixels = page.get_pixmap(clip=clip, dpi=144, colorspace=pymupdf.csGRAY)
    return [
        sum(value < 128 for value in pixels.samples[y * pixels.stride : y * pixels.stride + pixels.width])
        for y in range(pixels.height)
    ]


def test_kept_numbers_are_not_cut_or_printed_twice_when_the_page_grows() -> None:
    source = _table_page()
    before = _dark_rows(source[0], pymupdf.Rect(195, 0, 240, 300))
    page = _translate(source)[0][0]
    assert page.rect.height > 300
    after = _dark_rows(page, pymupdf.Rect(195, 0, 240, page.rect.height))
    # Lượng mực của cột số không đổi: không mất nét nào, không nét nào in hai lần
    assert abs(sum(before) - sum(after)) <= sum(before) * 0.05


def test_kept_number_overlapped_by_the_next_translated_line_survives() -> None:
    """Dòng dịch bên dưới có khung font chạm vào số ở dòng trên."""
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((300, 100), "6.", fontsize=10)
    page.insert_text((40, 108.5), "A long sentence that runs the whole way under that number, right here", fontsize=10)
    text = _translate(doc)[0][0].get_text()
    assert "6." in text.split()


def test_watermark_does_not_bring_the_old_text_back() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    turn = pymupdf.Matrix(45)
    page.insert_text(
        (150, 200), "2022", fontsize=80, color=(0.9, 0.9, 0.9),
        morph=(pymupdf.Point(150, 200), turn),
    )
    for n in range(4):
        page.insert_text((60, 100 + 20 * n), f"Original words of sentence {n}.", fontsize=10)

    class _Vietnamese:
        async def translate_segments(self, segments, **_):
            return ["Câu đã dịch." for _ in segments], None

    out = asyncio.run(translate_pdf_bytes(doc.tobytes(), batch_translator=_Vietnamese()))[0]
    page = pymupdf.open(stream=out)[0]
    assert "Original" not in page.get_text()
    assert sorted(c for c in page.get_text() if c.isdigit()) == ["0", "2", "2", "2"]


def test_blank_space_of_a_scan_does_not_include_unread_ink() -> None:
    drawn = pymupdf.open().new_page(width=400, height=500)
    drawn.insert_text((40, 60), "A line that OCR can read", fontsize=10)
    # Dấu chìm nhạt mà OCR bỏ qua, và khung viền cả trang
    drawn.draw_rect((100, 200, 300, 330), color=None, fill=(0.85, 0.85, 0.85))
    drawn.draw_rect((10, 10, 390, 490))
    page = pymupdf.open().new_page(width=400, height=500)
    page.insert_image(page.rect, stream=drawn.get_pixmap(dpi=150).tobytes("png"))

    box = pymupdf.Rect(40, 48, 200, 64)
    plan = plan_page(page, [TextBox(box, 40.0)], [], [])
    assert plan.inserts and plan.removals
    assert all(at >= 330 or at + amount <= 200 for at, amount in plan.removals)
