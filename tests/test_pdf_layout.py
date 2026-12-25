"""Test PDF đầu ra: font nhúng, bố cục hai cột và chú thích."""

from __future__ import annotations

import io
import unittest

import docx
import pymupdf

from app.documents.batch_translator import is_translatable_segment
from app.documents.pdf_translator import (
    _extract_page_slots,
    _join_inline_fragments,
    translate_pdf_bytes,
)
from app.documents.word_copy import build_word_from_pictures, iter_page_pictures

JA = "本研究では数式の意味を扱うデータセットを構築し結果を"


class _Translator:
    """Trả về đoạn tiếng Việt cố định dài xấp xỉ chữ gốc."""

    async def translate_segments(self, segments, **_kwargs):
        return ["Phân tích dữ liệu đã được xây dựng " * max(1, len(s) // 25) for s in segments], None


def _two_column_page():
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    for x in (57, 308):
        for n in range(8):
            # Dòng đầu thụt vào, một dòng nhô ra, như tiếng Nhật căn đều hai bên
            indent = 10 if n == 0 else 0
            page.insert_text((x + indent, 100 + 15 * n), JA[: 22 if n else 21], fontsize=10, fontname="japan")
    page.insert_text((57, 400), "表 2", fontsize=9, fontname="japan")
    page.insert_text((90, 400), "アノテーション結果の一覧", fontsize=9, fontname="japan")
    return doc


class TestPdfLayout(unittest.IsolatedAsyncioTestCase):
    def test_columns_stay_left_aligned_and_apart(self) -> None:
        slots = _extract_page_slots(_two_column_page()[0], 0)
        body = [s for s in slots if len(s.text) > 100]
        self.assertEqual([s.align for s in body], ["left", "left"])
        self.assertLess(body[0].insert_rect.x1, body[1].insert_rect.x0)

    def test_caption_label_is_joined(self) -> None:
        texts = [s.text for s in _extract_page_slots(_two_column_page()[0], 0)]
        self.assertIn("表 2 アノテーション結果の一覧", texts)

    def test_table_labels_are_kept(self) -> None:
        self.assertFalse(is_translatable_segment("A"))
        self.assertTrue(is_translatable_segment("表"))

    def test_inline_pieces_rejoin_only_in_running_text(self) -> None:
        def frag(x0, y0, x1, text, region):
            return {
                "rect": pymupdf.Rect(x0, y0, x1, y0 + 10), "text": text, "size": 10.0,
                "bold": False, "italic": False, "cat": "sans", "color": 0,
                "cell_idx": None, "region_id": region,
            }

        text = [frag(50, 100 + 15 * n, 280, "line", 1) for n in range(3)]
        split = [frag(50, 145, 120, "written as", 1), frag(135, 145, 200, "$sin$", 1)]
        label = [frag(50, 300, 90, "Total", 2), frag(105, 300, 150, "Value", 2)]
        out = [f["text"] for f in _join_inline_fragments(text + split + label)]
        self.assertIn("written as $sin$", out)
        self.assertEqual(out[-2:], ["Total", "Value"])

    def test_word_copy_has_one_fixed_picture_per_page(self) -> None:
        source = _two_column_page()
        source.new_page(width=842, height=595)
        word = docx.Document(io.BytesIO(build_word_from_pictures(list(iter_page_pictures(source.tobytes())))))
        xml = word.element.xml
        self.assertEqual(xml.count("<wp:anchor "), 2)
        self.assertNotIn("<wp:inline", xml)
        self.assertEqual([round(s.page_width.pt) for s in word.sections], [595, 842])

    async def test_unchanged_text_keeps_original_font(self) -> None:
        class Same:
            async def translate_segments(self, segments, **_kwargs):
                return list(segments), None

        source = _two_column_page()
        out, *_ = await translate_pdf_bytes(source.tobytes(), batch_translator=Same())
        fonts = [{f[3] for f in d[0].get_fonts()} for d in (source, pymupdf.open(stream=out))]
        self.assertEqual(fonts[0], fonts[1])

    async def test_output_uses_one_small_font_with_normal_spaces(self) -> None:
        out, *_ = await translate_pdf_bytes(
            _two_column_page().tobytes(), batch_translator=_Translator()
        )
        doc = pymupdf.open(stream=out, filetype="pdf")
        self.assertIn("Phân tích dữ liệu đã được xây dựng", " ".join(doc[0].get_text().split("\n")))
        self.assertNotIn("\u00a0", doc[0].get_text())
        self.assertLess(len(out), 400_000)
        # Word không đọc được bảng ký tự đầy đủ của MuPDF, nên chỉ liệt kê các ký tự có dùng
        for xref in range(1, doc.xref_length()):
            if "doc-" in doc.xref_get_key(xref, "BaseFont")[1] or "Arial" in doc.xref_get_key(
                xref, "BaseFont"
            )[1]:
                kind, value = doc.xref_get_key(xref, "ToUnicode")
                if kind == "xref":
                    cmap = doc.xref_stream(int(value.split()[0])).decode("latin-1")
                    self.assertNotIn("beginbfrange", cmap)
                    self.assertLess(cmap.count("\n"), 120)
        for block in doc[0].get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                self.assertEqual(len({s["font"] for s in line["spans"]}), 1)


if __name__ == "__main__":
    unittest.main()
