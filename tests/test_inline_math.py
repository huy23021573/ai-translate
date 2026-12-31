"""Công thức trong câu: không bị dịch, vẽ đúng chỉ số trên/dưới, không bao giờ đè nhau."""

from __future__ import annotations

import pymupdf

from app.documents.inline_math import (
    InlineMath,
    keep_note_marks,
    reattach,
    renumber,
    restore,
    same_tokens,
    shift_tokens,
    tokenize_spans,
)
from app.documents.math_pictures import (
    UNREADABLE,
    add_pictures,
    mark_unreadable_fonts,
    picture_tag,
)
from app.documents.pdf_lines import _join_fractions, _join_inline_fragments
from app.documents.pdf_slots import _extract_page_slots
from app.pipeline.postprocess import has_broken_formulas


def _span(font: str, size: float, baseline: float, x: float = 0.0) -> dict:
    return {
        "font": font,
        "size": size,
        "origin": (x, baseline),
        "bbox": (x, baseline - size, x + 5, baseline + 2),
    }


def _tokenize(*pieces: tuple[str, dict]) -> tuple[str, list[InlineMath]]:
    store: list[InlineMath] = []
    return renumber(tokenize_spans(list(pieces), store), store)


def test_subscript_formula_becomes_one_token() -> None:
    text, math = _tokenize(
        ("labeled data ", _span("NimbusRomNo9L-Regu", 10, 100)),
        ("x", _span("CMMI10", 10, 100, 60)),
        ("l", _span("CMMI7", 7, 101.5, 65)),
        (" through", _span("NimbusRomNo9L-Regu", 10, 100, 70)),
    )
    assert text == "labeled data {{m1}} through"
    assert math[0].markup == "<i>x</i><sub><i>l</i></sub>"
    assert math[0].plain == "xl"


def test_ordinary_sentences_and_numbers_are_untouched() -> None:
    text, math = _tokenize(
        ("Trained for 50 epochs (15.6 M), ", _span("Times-Roman", 10, 100)),
        ("see", _span("Times-Italic", 10, 100, 90)),
        (" [3].", _span("Times-Roman", 10, 100, 110)),
    )
    assert text == "Trained for 50 epochs (15.6 M), see [3]."
    assert math == []


def test_accent_not_equal_and_full_stop() -> None:
    text, math = _tokenize(
        ("labels ", _span("Times-Roman", 10, 100)),
        ("y", _span("CMMI10", 10, 100, 40)),
        ("ˆ", _span("CMR10", 10, 100, 40.5)),
        ("\u0338", _span("CMSY10", 10, 100, 46)),
        ("=", _span("CMR10", 10, 100, 47)),
        ("P", _span("CMMI10", 10, 100, 52)),
        (").", _span("Times-Roman", 10, 100, 57)),
    )
    assert text == "labels {{m1}}."
    assert math[0].plain == "ŷ ≠ P)"


def test_stacked_scripts_split_by_extraction_are_rejoined() -> None:
    """`τ*_c` khiến các mảnh của cùng một dòng bị lấy ra chồng lên nhau."""
    base = {"size": 10.0, "bold": False, "italic": False, "cat": "serif", "color": 0,
            "cell_idx": None, "region_id": None}
    pieces = [
        {**base, "rect": pymupdf.Rect(317.3, 474.9, 366.4, 486.5), "text": "threshold {{m1}}"},
        {**base, "rect": pymupdf.Rect(361.2, 476.5, 413.9, 488.9), "text": "{{m2}} by solving:"},
    ]
    joined = _join_inline_fragments(pieces)
    assert [f["text"] for f in joined] == ["threshold {{m1}}{{m2}} by solving:"]
    text, math = renumber(
        joined[0]["text"],
        [InlineMath("τ<sup>∗</sup>", "τ∗"), InlineMath("<sub>c</sub>", "c")],
    )
    assert text == "threshold {{m1}} by solving:"
    assert math[0].markup == "τ<sup>∗</sup><sub>c</sub>"


def test_lines_of_different_rows_are_not_joined() -> None:
    base = {"size": 10.0, "bold": False, "italic": False, "cat": "serif", "color": 0,
            "cell_idx": None, "region_id": None}
    rows = [
        {**base, "rect": pymupdf.Rect(50, 100, 200, 112), "text": "first"},
        {**base, "rect": pymupdf.Rect(195, 112, 300, 124), "text": "second"},
    ]
    assert len(_join_inline_fragments(rows)) == 2


def test_restore_shift_and_token_check() -> None:
    math = [InlineMath("<i>x</i>", "x"), InlineMath("<i>y</i>", "y")]
    assert restore("{{m2}} &lt; {{ m1 }}", math, markup=True) == "<i>y</i> &lt; <i>x</i>"
    assert restore("{{m9}}", math, markup=False) == ""
    assert shift_tokens("a {{m1}}", 2) == "a {{m3}}"
    assert same_tokens("{{m1}} of {{m2}}", "{{m2}} của {{m1}}")
    assert not same_tokens("{{m1}} of {{m2}}", "{{m1}}")


def test_broken_formulas_are_detected() -> None:
    assert has_broken_formulas("data {{m1}}", "dữ liệu $x_l$")
    assert has_broken_formulas("data xl", "dữ liệu $x_l$")
    assert not has_broken_formulas("data {{m1}}", "dữ liệu {{m1}}")
    assert not has_broken_formulas("cost $5 or $6", "giá $5 hoặc $6")


def _frag(rect: tuple[float, float, float, float], text: str) -> dict:
    return {"size": 7.0, "bold": False, "italic": False, "cat": "serif", "color": 0,
            "cell_idx": None, "region_id": None, "rect": pymupdf.Rect(rect), "text": text}


def test_stacked_fraction_keeps_its_numerator() -> None:
    math = [InlineMath("√<i>d</i><sub>k</sub>", "√dk")]
    pieces = [
        _frag((125.6, 519.5, 129.6, 526.5), "1"),
        _frag((120.1, 522.1, 134.5, 535.2), "{{m1}}"),
    ]
    joined = _join_fractions(pieces, [pymupdf.Rect(120.1, 526.6, 134.5, 527.0)], math)
    assert [f["text"] for f in joined] == ["{{m2}}"]
    assert math[1].plain == "1/√dk"
    assert math[1].markup == "1/√<i>d</i><sub>k</sub>"


def test_text_around_a_plain_rule_is_not_a_fraction() -> None:
    pieces = [_frag((50, 100, 300, 110), "above"), _frag((50, 114, 300, 124), "below")]
    assert len(_join_fractions(pieces, [pymupdf.Rect(50, 112, 110, 112.4)], [])) == 2


def test_citation_stays_outside_the_formula() -> None:
    text, math = _tokenize(
        ("values of ", _span("Times-Roman", 10, 100)),
        ("d", _span("CMMI10", 10, 100, 50)),
        ("k", _span("CMMI7", 7, 101.5, 55)),
        (" [3]", _span("Times-Roman", 10, 100, 60)),
        (". We suspect", _span("Times-Roman", 10, 100, 75)),
    )
    assert text == "values of {{m1}} [3]. We suspect"
    assert math[0].plain == "dk"


def test_citation_split_into_pieces_stays_outside_the_formula() -> None:
    body = _span("Times-Roman", 10, 100, 60)
    text, math = _tokenize(
        ("values of ", _span("Times-Roman", 10, 100)),
        ("d", _span("CMMI10", 10, 100, 50)),
        ("k", _span("CMMI7", 7, 101.5, 55)),
        (" ", body), ("[", body), ("3", body), ("].", body), (" We suspect", body),
    )
    assert text == "values of {{m1}} [3]. We suspect"
    assert math[0].plain == "dk"


def test_run_in_heading_joins_a_two_line_paragraph() -> None:
    joined = _join_inline_fragments([
        _frag((108, 331, 182, 341), "Label Smoothing"),
        _frag((192, 331, 504, 341), "During training, we employed smoothing. This"),
        _frag((108, 342, 491, 352), "hurts perplexity, but improves accuracy."),
    ])
    assert [f["text"][:22] for f in joined] == ["Label Smoothing During", "hurts perplexity, but "]


def test_borderless_table_rows_keep_their_own_label() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for row, (label, value) in enumerate(
        [("Baseline system", "24.6"), ("Recurrent system", "25.2"), ("Proposed system", "28.4")]
    ):
        page.insert_text((100, 100 + row * 11), label, fontsize=10)
        page.insert_text((260, 100 + row * 11), value, fontsize=10)
    texts = [s.text for s in _extract_page_slots(page, 0)]
    assert [t for t in texts if "system" in t] == [
        "Baseline system", "Recurrent system", "Proposed system",
    ]


_D_MODEL = InlineMath("<i>d</i><sub><i>m</i><i>o</i><i>d</i><i>e</i><i>l</i></sub> = 1024", "dmodel = 1024")


def test_formula_written_out_by_the_model_gets_its_scripts_back() -> None:
    for written in ("dmodel = 1024", "dmodel=1024", "d_model = 1024", "$d_{model} = 1024$"):
        text = reattach(f"mô hình 4 lớp, với {written} trên tập dữ liệu", [_D_MODEL])
        assert text == "mô hình 4 lớp, với {{m1}} trên tập dữ liệu", written


def test_reattach_leaves_lookalike_words_and_numbers() -> None:
    power = InlineMath("10<sup>6</sup>", "106")
    assert reattach("có 106 mẫu và 106 bước", [power]) == "có 106 mẫu và 106 bước"
    assert reattach("số 1064 và x1064", [power]) == "số 1064 và x1064"
    assert reattach("biến x thường", [InlineMath("<i>x</i>", "x")]) == "biến x thường"


def test_reattach_handles_several_formulas() -> None:
    first = InlineMath("<i>m</i><sub>1</sub>", "m1")
    second = InlineMath("<i>m</i><sub>1</sub> = 0.5", "m1 = 0.5")
    assert reattach("với m1 = 0,5 và m1 nhỏ", [first, second]) == "với {{m2}} và {{m1}} nhỏ"


def test_page_keeps_the_subscript_when_the_model_drops_the_token() -> None:
    import asyncio

    from app.documents.pdf_translator import translate_pdf_bytes

    class _DropsTokens:
        async def translate_segments(self, segments, **_):
            return [f"Đã dịch: {text.replace('{{m1}}', '')}" for text in segments], None

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((60, 100), "We trained the model with ", fontsize=10)
    page.insert_text((190, 100), "d", fontsize=10, fontname="symb")
    page.insert_text((196, 102), "2", fontsize=6)
    out = asyncio.run(translate_pdf_bytes(doc.tobytes(), batch_translator=_DropsTokens()))[0]
    spans = [
        span
        for block in pymupdf.open(stream=out)[0].get_text("dict")["blocks"]
        for line in block.get("lines", [])
        for span in line["spans"]
    ]
    assert any(span["text"].strip() == "2" and span["size"] < 8 for span in spans)


def test_math_font_with_broken_codes_becomes_a_picture_of_the_original() -> None:
    page = pymupdf.open().new_page()
    page.insert_text((50, 100), "x", fontsize=12)
    broken = {**_span("CambriaMath", 12, 100, 50), "text": "\x02"}
    same_font = {**_span("CambriaMath", 12, 100, 56), "text": "2"}
    word = {**_span("Times", 12, 100, 70), "text": "abc"}
    mark_unreadable_fonts(page, [broken, same_font, word], lambda span: "Math" in span["font"])
    assert broken["text"] == UNREADABLE and "unreadable_on" in same_font and "unreadable_on" not in word

    archive, done = pymupdf.Archive(), set()
    tag = picture_tag([word, broken, same_font], 12, 100)
    add_pictures(tag, page.parent, archive, done)
    assert len(done) == 1 and archive.has_entry(next(iter(done)))


def test_standalone_formula_with_function_names_is_left_alone() -> None:
    def texts(*parts: tuple[str, str]) -> list[str]:
        page = pymupdf.open().new_page()
        x = 80.0
        for text, font in parts:
            page.insert_text((x, 100), text, fontsize=11, fontname=font)
            x += pymupdf.get_text_length(text, fontname=font, fontsize=11)
        return [slot.text for slot in _extract_page_slots(page, 0)]

    assert texts(("\u03b2\u03b8 ", "symb"), ("log p", "tiro"), ("\u03b2", "symb")) == []
    assert texts(("\u03b2\u03b8 ", "symb"), ("log file of", "tiro"), ("\u03b2", "symb")) != []


def test_fraction_with_a_picture_bar_is_kept_whole() -> None:
    """PDF cũ vẽ gạch phân số bằng ảnh mỏng, và dòng chữ phía trên nằm sát tử số."""
    import pymupdf

    from app.documents.inline_math import is_math_span
    from app.documents.math_pictures import _stacked_parts, image_bars

    page = pymupdf.open().new_page(width=400, height=300)
    dot = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, 4, 4))
    dot.clear_with(0)
    page.insert_image(pymupdf.Rect(100, 100, 110, 100.5), pixmap=dot, keep_proportion=False)
    bars = image_bars(page)
    assert len(bars) == 1

    def _span(text, x0, x1, base, size, font="CMMI8"):
        return {"text": text, "font": font, "size": size, "flags": 0,
                "origin": (x0, base), "bbox": (x0, base - size * 0.75, x1, base + size * 0.25)}

    spans = [
        _span("gradient", 85, 125, 88.8, 12.0, "CMTI12"),
        _span("n", 102, 107, 98.5, 8.0),
        _span("2T", 100, 109, 107.5, 8.0),
        _span("where", 80, 118, 117.8, 12.0, "CMTI12"),
    ]
    assert [s["text"] for s in _stacked_parts(bars[0], spans, is_math_span)] == ["n", "2T"]


def test_slightly_smaller_raised_and_lowered_digits_are_scripts() -> None:
    """`<sup>` của trang web chỉ nhỏ bằng 0,83 lần chữ thường."""
    regular, italic = "NimbusSans-Regular", "NimbusSans-Italic"
    text, math = _tokenize(
        ("The cost is ", _span(regular, 9.5, 100)),
        ("a", _span(italic, 9.5, 100, 60)),
        ("1", _span(regular, 7.88, 101.9, 65)),
        ("x", _span(italic, 9.5, 100, 70)),
        (" + ", _span(regular, 9.5, 100, 75)),
        ("b", _span(italic, 9.5, 100, 80)),
        ("2", _span(regular, 7.88, 96.8, 85)),
        (" per box", _span(regular, 9.5, 100, 90)),
    )
    assert text == "The cost is {{m1}} per box"
    assert math[0].markup == "<i>a</i><sub>1</sub><i>x</i> + <i>b</i><sup>2</sup>"


def test_small_capitals_on_the_baseline_are_not_scripts() -> None:
    text, math = _tokenize(
        ("Section ", _span("Times-Roman", 10, 100)),
        ("12", _span("Times-Roman", 8.4, 100, 40)),
    )
    assert text == "Section 12" and math == []


def test_note_mark_at_the_end_is_put_back() -> None:
    note, power = InlineMath("<sup>1</sup>", "1"), InlineMath("<i>b</i><sup>2</sup>", "b2")
    assert keep_note_marks("A large effect.{{m1}}", "Tác động lớn.", [note]) == "Tác động lớn.{{m1}}"
    assert keep_note_marks("A large effect.{{m1}}", "Tác động{{m1}} lớn.", [note]) == "Tác động{{m1}} lớn."
    # Công thức bị mất thì không đoán chỗ
    assert keep_note_marks("It equals {{m1}}", "Nó bằng b bình phương", [power]) == "Nó bằng b bình phương"
