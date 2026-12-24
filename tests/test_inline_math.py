"""Inline formulas: kept out of translation, drawn with real sub/superscripts, never overlapping."""

from __future__ import annotations

import pymupdf

from app.documents.inline_math import (
    InlineMath,
    renumber,
    restore,
    same_tokens,
    shift_tokens,
    tokenize_spans,
)
from app.documents.pdf_translator import (
    _extract_page_slots,
    _join_fractions,
    _join_inline_fragments,
)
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
    """`τ*_c` makes extraction emit overlapping pieces of one visual line."""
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
