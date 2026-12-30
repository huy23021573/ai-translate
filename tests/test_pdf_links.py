"""Liên kết trong PDF phải còn và nằm trên chữ đã dịch."""

import asyncio

import pymupdf

from app.documents.pdf_translator import translate_pdf_bytes


def _translate(doc, change):
    class _Fake:
        async def translate_segments(self, segments, **_):
            return [change(text) for text in segments], None

    out = asyncio.run(translate_pdf_bytes(doc.tobytes(), batch_translator=_Fake()))[0]
    return pymupdf.open(stream=out)


def _uri(page, rect, uri="https://example.com/a"):
    page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(rect), "uri": uri})


def _page(*texts):
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=500)
    for n, text in enumerate(texts):
        page.insert_text((40, 60 + 60 * n), text, fontsize=10)
    return doc, page


def test_link_covers_the_translated_words() -> None:
    doc, page = _page("Visit our website for details")
    _uri(page, page.search_for("Visit our website for details")[0])
    out = _translate(doc, lambda _: "Truy cập trang web để biết thêm thông tin chi tiết")[0]
    (link,) = out.get_links()
    assert link["uri"] == "https://example.com/a"
    words = [pymupdf.Rect(w[:4]) for w in out.get_text("words")]
    assert all(link["from"].contains((w.tl + w.br) / 2) for w in words)


def test_unchanged_words_keep_their_own_link() -> None:
    doc, page = _page("Send all your questions to help.example.com today")
    _uri(page, page.search_for("help.example.com")[0])
    out = _translate(doc, lambda _: "Vào help.example.com để gửi mọi câu hỏi của bạn ngay hôm nay")[0]
    (link,) = out.get_links()
    where = out.search_for("help.example.com")[0]
    assert abs(link["from"].x0 - where.x0) < 2 and abs(link["from"].x1 - where.x1) < 2


def test_link_to_another_page_and_order_survive() -> None:
    doc, page = _page("Read the second chapter", "Nothing is linked here")
    doc.new_page(width=400, height=500).insert_text((40, 60), "Second chapter", fontsize=10)
    page = doc[0]
    page.insert_link(
        {"kind": pymupdf.LINK_GOTO, "from": page.search_for("Read the second chapter")[0], "page": 1, "to": pymupdf.Point(0, 0)}
    )
    out = _translate(doc, lambda text: f"Bản dịch: {text}")
    assert [link["page"] for link in out[0].get_links()] == [1]


def test_link_follows_text_pushed_down_by_a_longer_paragraph() -> None:
    doc, page = _page("The first paragraph gets longer", "Open the order form")
    _uri(page, page.search_for("Open the order form")[0])
    out = _translate(
        doc, lambda text: "Đoạn này dài hơn nhiều. " * 40 if "first" in text else "Mở biểu mẫu đặt hàng"
    )[0]
    (link,) = out.get_links()
    where = out.search_for("Mở biểu mẫu đặt hàng")[0]
    assert where.y0 > 125
    assert link["from"].contains((where.tl + where.br) / 2)
