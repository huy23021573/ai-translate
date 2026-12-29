"""Test PDF đầu ra: font nhúng, bố cục hai cột và chú thích."""

from __future__ import annotations

import io
import unittest

import docx
import pymupdf

from app.documents.batch_translator import is_translatable_segment
from app.documents.inline_math import InlineMath
from app.documents.paddle_layout import PaddleLayoutRegion
from app.documents.pdf_fonts import _span_style
from app.documents.pdf_lines import _join_inline_fragments
from app.documents.pdf_paragraphs import _is_font_change, _starts_footnote
from app.documents.pdf_slots import _extract_page_slots
from app.documents.pdf_tables import _ruled_sides
from app.documents.pdf_translator import translate_pdf_bytes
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

    def _slot(self, page, start, block=None):
        regions = [
            PaddleLayoutRegion(region_id=1, kind="text", label="text", rect=block, score=0.9)
        ] if block else None
        slots = _extract_page_slots(page, 0, layout_regions=regions)
        return next(s for s in slots if s.text.startswith(start))

    def test_centered_block_with_full_width_lines_stays_centered(self) -> None:
        page = pymupdf.open().new_page(width=612, height=792)
        for n, text in enumerate(
            (
                "Provided proper attribution is provided, Google hereby grants permission to",
                "reproduce the tables and figures in this paper solely for use in journalistic or",
                "scholarly works of any kind.",
            )
        ):
            width = pymupdf.get_text_length(text, fontsize=10)
            page.insert_text((306 - width / 2, 100 + 12 * n), text, fontsize=10)
        self.assertEqual(self._slot(page, "Provided", pymupdf.Rect(135, 86, 477, 130)).align, "center")

    def test_paragraph_with_short_last_line_stays_left(self) -> None:
        for indent in (0, 12):
            page = pymupdf.open().new_page(width=612, height=792)
            page.insert_text((100 + indent, 100), "Plain " + "word " * 14, fontsize=10)
            page.insert_text((100, 112), "other " * 15, fontsize=10)
            page.insert_text((100, 124), "the end of it.", fontsize=10)
            self.assertEqual(self._slot(page, "Plain", pymupdf.Rect(95, 86, 480, 130)).align, "left")

    def test_title_keeps_its_center_above_author_columns(self) -> None:
        page = pymupdf.open().new_page(width=612, height=792)
        title = "Attention Is All You Need"
        width = pymupdf.get_text_length(title, fontsize=17)
        page.insert_text((306 - width / 2, 160), title, fontsize=17)
        for x in (120, 422):
            for n in range(3):
                page.insert_text((x, 245 + 12 * n), "Author name", fontsize=10)
        slot = self._slot(page, "Attention")
        self.assertEqual(slot.align, "center")
        self.assertAlmostEqual((slot.insert_rect.x0 + slot.insert_rect.x1) / 2, 306, delta=1)
        self.assertGreater(slot.insert_rect.width, width * 1.5)

    def test_indented_line_as_wide_as_the_page_stays_left(self) -> None:
        page = pymupdf.open().new_page(width=612, height=792)
        for y, text in (
            (100, "Article 5. Scope of the agreement"),
            (160, "Article 6. Documents required when asking for opinions on the proposal here"),
        ):
            page.insert_text((113, y), text, fontsize=11)
        slot = self._slot(page, "Article 6")
        self.assertEqual((slot.align, round(slot.insert_rect.x0)), ("left", 113))

    def test_large_title_starting_at_the_body_margin_stays_centered(self) -> None:
        page = pymupdf.open().new_page(width=612, height=792)
        title = "Attention Is All You Need"
        left = 306 - pymupdf.get_text_length(title, fontsize=17) / 2
        page.insert_text((left, 160), title, fontsize=17)
        page.insert_text((left, 240), "Body text at the same margin.", fontsize=10)
        self.assertEqual(self._slot(page, "Attention").align, "center")

    def test_each_footnote_is_its_own_block(self) -> None:
        page = pymupdf.open().new_page(width=612, height=792)
        lines = (
            (120, "*Equal contribution. The listing order of the authors is random and the work"),
            (108, "was shared by all of us during the whole project."),
            (120, "\u00a7Work performed while at Example Lab."),
            (120, "\u00b6Work performed while at Sample Lab."),
        )
        for n, (x, text) in enumerate(lines):
            page.insert_text((x, 600 + 11 * n), text, fontsize=9)
        region = PaddleLayoutRegion(
            region_id=1, kind="text", label="footnote", rect=pymupdf.Rect(100, 588, 520, 640), score=0.9
        )
        texts = [s.text for s in _extract_page_slots(page, 0, layout_regions=[region])]
        self.assertEqual([t[1:6] for t in texts], ["Equal", "Work ", "Work "])
        self.assertTrue(texts[0].endswith("whole project."))

    def test_number_after_a_word_does_not_start_a_footnote(self) -> None:
        store = [InlineMath("<sup>4</sup>", "4")]
        self.assertTrue(_starts_footnote("{{m1}}To illustrate", "The end.", store))
        self.assertFalse(_starts_footnote("{{m1}}To illustrate", "small gradients", store))
        self.assertFalse(_starts_footnote("2 apples", "The end.", store))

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


def _table_texts(cells: list[tuple[float, float, str]], rules: tuple[float, ...]) -> list[str]:
    page = pymupdf.open().new_page(width=612, height=792)
    for x, y, text in cells:
        width = pymupdf.get_text_length(text, fontsize=10)
        page.insert_text((x - width / 2, y), text, fontsize=10)
    for y in rules:
        page.draw_line((80, y), (420, y))
    for x in (80, 420):
        page.draw_line((x, rules[0]), (x, rules[-1]))
    return [slot.text for slot in _extract_page_slots(page, 0)]


_BODY = [(120, 150, "base"), (220, 150, "fast"), (340, 150, "small")]


def test_two_line_column_headers_are_translated_as_one_phrase() -> None:
    header = [
        (120, 112, "Model"), (220, 106, "train"), (340, 106, "score"),
        (220, 118, "steps"), (340, 118, "(dev)"),
    ]
    texts = _table_texts(header + _BODY, (92, 125, 160))
    assert "train steps" in texts and "score (dev)" in texts and "Model" in texts


def test_shared_header_is_not_joined_to_its_sub_columns() -> None:
    header = [(280, 106, "Accuracy of the two test sets"), (230, 118, "first"), (330, 118, "second")]
    texts = _table_texts(header + _BODY, (92, 125, 160))
    assert {"Accuracy of the two test sets", "first", "second"} <= set(texts)


def test_data_rows_are_not_joined_like_headers() -> None:
    rows = [(120, 144, "base"), (220, 144, "fast"), (120, 156, "large"), (220, 156, "slow")]
    texts = _table_texts([(120, 106, "Model"), (220, 106, "Speed"), *rows], (92, 125, 165))
    assert {"base", "fast", "large", "slow"} <= set(texts)


def _slots_of(*lines: tuple[float, float, str, str]) -> list:
    page = pymupdf.open().new_page(width=612, height=792)
    for x, y, text, font in lines:
        page.insert_text((x, y), text, fontsize=10, fontname=font)
    return _extract_page_slots(page, 0)


_FULL = "plain words of the body text that run to the right edge of the column here"


def test_numbered_heading_right_below_a_paragraph_is_separate() -> None:
    slots = _slots_of(
        (100, 100, _FULL, "helv"),
        (100, 112, "and the paragraph ends on this shorter line.", "helv"),
        (100, 124, "3.3 Incomplete utterance", "helv"),
        (100, 136, _FULL, "helv"),
    )
    assert [slot.text.split()[0] for slot in slots] == ["plain", "3.3", "plain"]


def test_sentence_wrapped_before_a_section_number_stays_together() -> None:
    slots = _slots_of(
        (100, 100, _FULL + " in Section", "helv"),
        (100, 112, "3.2 describes the rest of it.", "helv"),
    )
    assert len(slots) == 1


def test_indented_first_line_that_fills_the_column_is_not_centred() -> None:
    width = pymupdf.get_text_length(_FULL, fontsize=10)
    first = "An indented first line, the end."
    while pymupdf.get_text_length(first + " x", fontsize=10) < width - 18:
        first = first.replace(", the", " x, the")
    x = 306 - width / 2 - 9
    indent = x + width - pymupdf.get_text_length(first, fontsize=10)
    slots = _slots_of((indent, 60, first, "helv"), (x, 100, _FULL, "helv"), (x, 112, _FULL, "helv"))
    assert next(s for s in slots if "indented" in s.text).align == "left"


def test_indented_line_after_a_full_stop_starts_a_new_paragraph() -> None:
    slots = _slots_of(
        (118, 100, _FULL[:-9] + " end.", "helv"),
        (118, 112, "Second paragraph " + _FULL[:-17], "helv"),
        (100, 124, _FULL, "helv"),
        (100, 136, "and it ends here.", "helv"),
        (118, 148, "A short one.", "helv"),
    )
    assert [slot.text.split()[0] for slot in slots] == ["plain", "Second", "A"]
    assert [round(slot.indent) for slot in slots] == [18, 18, 18]
    assert all(abs(slot.insert_rect.x0 - 100) < 1.5 for slot in slots)


def test_hanging_reference_lines_are_not_first_line_indents() -> None:
    slots = _slots_of(
        (100, 100, "[1] " + _FULL[:-4] + ".", "helv"),
        (118, 112, _FULL[:-4], "helv"),
        (100, 124, "[2] " + _FULL[:-4], "helv"),
        (118, 136, "the end.", "helv"),
    )
    assert all(slot.indent == 0 for slot in slots)


def test_centred_lines_have_no_first_line_indent() -> None:
    slots = _slots_of(
        (124, 100, _FULL[:-10], "helv"),
        (100, 112, _FULL, "helv"),
        (100, 160, _FULL, "helv"),
    )
    assert all(slot.indent == 0 for slot in slots)


def test_indented_line_ending_a_sentence_keeps_the_rest_of_its_paragraph() -> None:
    slots = _slots_of(
        (118, 100, _FULL[:-9] + " end.", "helv"),
        (100, 112, _FULL, "helv"),
        (100, 124, _FULL, "helv"),
    )
    assert [round(slot.indent) for slot in slots] == [18]


def test_letters_borrowed_from_another_font_return_to_their_word() -> None:
    """Chữ có dấu được vẽ riêng bằng font khác, nằm lọt trong dòng: vẫn là một dòng."""
    page = pymupdf.open().new_page()
    page.insert_text((100, 100), "H", fontsize=12, fontname="hebo")
    page.insert_text((117, 100), "thing here", fontsize=12, fontname="hebo")
    page.insert_text((109, 100), "é", fontsize=12, fontname="helv")
    assert _extract_page_slots(page, 0)[0].text.replace(" ", "") == "Héthinghere"


def test_text_lined_up_without_rules_is_not_a_table() -> None:
    cell = pymupdf.Rect(100, 100, 200, 120)
    assert _ruled_sides(cell, [], [(100.0, 90.0, 130.0)]) == 1
    assert _ruled_sides(cell, [(100.0, 90.0, 210.0), (120.0, 90.0, 210.0)], []) == 2


def test_code_block_is_kept_and_not_translated() -> None:
    slots = _slots_of(
        (100, 100, _FULL, "helv"),
        (100, 112, _FULL, "helv"),
        (100, 160, "for item in items: print(item)", "cour"),
    )
    assert all("print" not in slot.text for slot in slots)


def test_checkbox_separates_the_labels_around_it() -> None:
    page = pymupdf.open().new_page()
    page.insert_text((100, 100), "Single person", fontsize=9)
    page.draw_rect(pymupdf.Rect(162, 92, 170, 100))
    page.insert_text((173, 100), "Married couple", fontsize=9)
    slots = _extract_page_slots(page, 0)
    assert [slot.text for slot in slots] == ["Single person", "Married couple"]
    assert slots[0].insert_rect.x1 <= 162


def test_list_item_keeps_its_hanging_indent_and_is_not_centred() -> None:
    slots = _slots_of(
        (100, 100, "1. " + _FULL, "helv"),
        (112, 112, _FULL, "helv"),
        (112, 124, "short end", "helv"),
    )
    assert len(slots) == 1 and slots[0].align == "left"
    assert -13 < slots[0].indent < -11


def test_underline_goes_away_with_the_words_it_marks() -> None:
    page = pymupdf.open().new_page()
    page.insert_text((100, 100), "Read the guide on our website", fontsize=10)
    page.draw_line((140, 101.5), (170, 101.5), width=0.5)
    slot = _extract_page_slots(page, 0)[0]
    assert len(slot.underlines) == 1 and not slot.underlined


def test_abbreviated_bold_font_names() -> None:
    for name, bold in (
        ("HelveticaNeueLTStd-Bd", True), ("ITCFranklinGothicStd-Dem", True),
        ("NimbusRomNo9L-Medi", True), ("CMBX12", True), ("HelveticaNeueLTStd-Roman", False),
        ("STHeitiSC-Light", False), ("CMR10", False),
    ):
        assert _span_style({"font": name, "size": 10, "flags": 0})[1] is bold, name


def test_name_affiliation_and_email_stay_on_their_own_centred_lines() -> None:
    page = pymupdf.open().new_page()
    for y, text, font in (
        (100, "Jonathan Smith", "hebo"), (112, "University of Somewhere", "helv"),
        (124, "jonathan.smith@example.com", "helv"),
    ):
        x = 200 - pymupdf.get_text_length(text, fontsize=10, fontname=font) / 2
        page.insert_text((x, y), text, fontsize=10, fontname=font)
    slots = _extract_page_slots(page, 0)
    assert [slot.text for slot in slots][:2] == ["Jonathan Smith", "University of Somewhere"]
    assert {slot.align for slot in slots} == {"center"}


def test_drop_cap_goes_back_to_its_word() -> None:
    page = pymupdf.open().new_page()
    page.insert_text((100, 118), "T", fontsize=28)
    page.insert_text((119, 106), "HE recent development of methods", fontsize=10)
    assert _extract_page_slots(page, 0)[0].text.startswith("THE recent")


def test_lines_flush_right_stay_flush_right() -> None:
    page = pymupdf.open().new_page()
    for y, text in ((100, "Risk Management for Large Public Institutions"), (122, "Framework")):
        page.insert_text((500 - pymupdf.get_text_length(text, fontsize=18), y), text, fontsize=18)
    assert {slot.align for slot in _extract_page_slots(page, 0)} == {"right"}


def _drawn_slots(draw) -> list:
    page = pymupdf.open().new_page(width=595, height=842)
    draw(page)
    return _extract_page_slots(page, 0)


def test_table_ruled_with_thin_rectangles_keeps_its_cells() -> None:
    # Word xuất đường kẻ bảng thành các hình chữ nhật mảnh
    def draw(page) -> None:
        for y in (100, 130, 160):
            page.draw_rect((60, y, 460, y + 0.5), color=None, fill=(0, 0, 0))
        for x in (60, 260, 460):
            page.draw_rect((x, 100, x + 0.5, 160), color=None, fill=(0, 0, 0))
        for x, y, text in (
            (66, 119, "Name of applicant"), (266, 119, "Home address"),
            (66, 149, "Date of birth"), (266, 149, "Phone number"),
        ):
            page.insert_text((x, y), text, fontsize=10)

    assert sorted(s.text for s in _drawn_slots(draw)) == [
        "Date of birth", "Home address", "Name of applicant", "Phone number",
    ]


def test_contents_entry_leaves_out_dots_and_page_number() -> None:
    def draw(page) -> None:
        for i, title in enumerate(("Introduction to the method", "Results of the experiment")):
            y = 100 + i * 16
            page.insert_text((60, y), title, fontsize=10)
            page.insert_text((220, y), "." * 90, fontsize=10)
            page.insert_text((500, y), str(4 + i), fontsize=10)

    texts = [s.text for s in _drawn_slots(draw) if any(c.isalpha() for c in s.text)]
    assert texts == ["Introduction to the method", "Results of the experiment"]


def test_heading_number_set_apart_belongs_to_its_heading() -> None:
    def draw(page) -> None:
        page.insert_text((60, 100), "2", fontsize=14, fontname="hebo")
        page.insert_text((85, 100), "Related work", fontsize=14, fontname="hebo")

    slots = _drawn_slots(draw)
    assert len(slots) == 1 and slots[0].text.split() == ["2", "Related", "work"]


def test_wide_spaced_lines_written_as_separate_blocks_form_one_paragraph() -> None:
    def draw(page) -> None:
        for i in range(4):
            width = pymupdf.get_text_length(_FULL, fontsize=10)
            page.insert_textbox((100, 100 + i * 15, 104 + width, 118 + i * 15), _FULL, fontsize=10)

    assert len(_drawn_slots(draw)) == 1


def test_author_columns_keep_name_and_affiliation_on_separate_centred_lines() -> None:
    def draw(page) -> None:
        for middle, rows in (
            (150, ("朝倉卓人", "東京大学", "takuto@is.example.ac.jp")),
            (420, ("相澤彰子", "国立情報学研究所", "aizawa@example.ac.jp")),
        ):
            for i, text in enumerate(rows):
                font = "cour" if "@" in text else "japan"
                width = pymupdf.get_text_length(text, fontname=font, fontsize=12)
                page.insert_text((middle - width / 2, 150 + i * 15), text, fontsize=12, fontname=font)

    slots = [s for s in _drawn_slots(draw) if "@" not in s.text]
    assert sorted(s.text for s in slots) == sorted(["朝倉卓人", "東京大学", "相澤彰子", "国立情報学研究所"])
    assert {s.align for s in slots} == {"center"}


def test_heavier_cjk_font_beside_latin_is_not_emphasis() -> None:
    assert _is_font_change([("MioGatto ", False), ("による構築", True)])
    assert not _is_font_change([("これは", False), ("重要", True), ("API", False)])


def _centred(page, y: float, text: str, size: float, font: str = "hebo") -> None:
    width = pymupdf.get_text_length(text, fontname=font, fontsize=size)
    page.insert_text((300 - width / 2, y), text, fontsize=size, fontname=font)


def _title_page(second_line: str, second_size: float) -> list[str]:
    def draw(page) -> None:
        _centred(page, 80, "Investigating label suggestions for opinion mining in", 15)
        _centred(page, 97, second_line, second_size)
        for i in range(6):
            page.insert_text((72, 200 + i * 13), "The body text of this page is set in a smaller size.", fontsize=10)

    return [slot.text for slot in _drawn_slots(draw)]


def test_centred_title_on_two_lines_is_one_segment() -> None:
    assert any(t.endswith("mining in social media") for t in _title_page("social media", 15))
    assert "Anna Example" in _title_page("Anna Example", 12)


def test_underlined_page_numbers_in_contents_are_not_fractions() -> None:
    def draw(page) -> None:
        for i, number in enumerate(("17", "21", "30", "43")):
            y = 100 + i * 11
            page.insert_text((72, y), f"Filing part {'abcd'[i]}", fontsize=8)
            page.insert_text((130, y), ". " * 47, fontsize=8)
            page.insert_text((341, y), number, fontsize=8)
            page.draw_line((341, y + 1), (350, y + 1), width=0.5)

    slots = _drawn_slots(draw)
    assert len(slots) == 4 and all(slot.leader is not None for slot in slots)


def test_worksheet_item_ending_in_dots_is_one_sentence() -> None:
    """Phiếu tính có khung bao quanh: câu hai dòng, hàng chấm, rồi ô điền số có gạch bên dưới."""

    def draw(page) -> None:
        page.draw_rect((50, 90, 500, 160))
        for i in range(2):
            y = 110 + i * 24
            page.insert_text((70, y), "Enter the amount shown on the first page of the form and", fontsize=9)
            page.insert_text((70, y + 10), "then subtract it", fontsize=9)
            page.insert_text((145, y + 10), ". " * 50, fontsize=9)
            page.insert_text((400, y + 10), f"{i + 1}.", fontsize=9)
            page.draw_line((415, y + 11), (490, y + 11))

    slots = [s for s in _drawn_slots(draw) if any(c.isalpha() for c in s.text)]
    assert [s.text for s in slots] == [
        "Enter the amount shown on the first page of the form and then subtract it"
    ] * 2
    assert all(s.leader is not None and s.line_count == 2 for s in slots)


def test_tight_table_rows_with_figures_stay_apart() -> None:
    def draw(page) -> None:
        for y in (92, 104, 140):
            page.draw_line((60, y), (400, y))
        page.insert_text((64, 101), "Model", fontsize=7)
        page.insert_text((250, 101), "Score", fontsize=7)
        for i, name in enumerate(("Energy model", "Joint model", "Large network", "Style network")):
            page.insert_text((64, 112 + i * 8), name, fontsize=7)
            page.insert_text((250, 112 + i * 8), f"{i + 8}.3{i}", fontsize=7)

    texts = {s.text for s in _drawn_slots(draw)}
    assert {"Energy model", "Joint model", "Large network", "Style network"} <= texts
