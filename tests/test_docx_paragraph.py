"""Đoạn văn Word: công thức, liên kết, tab và dấu chú thích phải còn nguyên sau khi dịch."""

from __future__ import annotations

import docx
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn

from app.documents.docx_paragraph import read_paragraph, write_paragraph
from app.documents.docx_translator import _paragraph_to_safe_html

MATH = f'<m:oMath {nsdecls("m")}><m:r><m:t>x+1</m:t></m:r></m:oMath>'


def _paragraph(*pieces):
    paragraph = docx.Document().add_paragraph()
    for piece in pieces:
        if piece.startswith("<"):
            paragraph._p.append(parse_xml(piece))
        else:
            paragraph.add_run(piece)
    return paragraph


def _order(paragraph) -> list[str]:
    return [el.text for el in paragraph._p.iter() if el.tag in (qn("w:t"), qn("m:t")) and el.text]


def test_formula_moves_to_its_place_in_the_translation() -> None:
    paragraph = _paragraph("The value ", MATH, " is large.")
    slot = read_paragraph(paragraph)
    assert "{{m1}}" in slot.serialized_text
    write_paragraph(slot, "Giá trị lớn là {{m1}}.")
    assert "".join(_order(paragraph)) == "Giá trị lớn là x+1."


def test_formula_dropped_by_the_model_is_put_back() -> None:
    paragraph = _paragraph("The value ", MATH, " is large.")
    write_paragraph(read_paragraph(paragraph), "Giá trị này lớn.")
    assert _order(paragraph).count("x+1") == 1


def test_footnote_mark_is_kept() -> None:
    mark = f'<w:r {nsdecls("w")}><w:footnoteReference w:id="2"/></w:r>'
    paragraph = _paragraph("See the note", mark, " for details.")
    slot = read_paragraph(paragraph)
    write_paragraph(slot, "Xem chú thích{{m1}} để biết thêm.")
    assert len(paragraph._p.findall(".//" + qn("w:footnoteReference"))) == 1


def test_tab_splits_the_paragraph_into_parts() -> None:
    paragraph = _paragraph("Party A")
    paragraph.add_run().add_tab()
    paragraph.add_run("Party B")
    slot = read_paragraph(paragraph)
    assert slot.segments == ["Party A", "Party B"]
    write_paragraph(slot, ["Bên A", "Bên B"])
    assert paragraph.text == "Bên A\tBên B"


def test_link_keeps_its_target() -> None:
    link = f'<w:hyperlink {nsdecls("w")} w:anchor="ref"><w:r><w:t>the appendix</w:t></w:r></w:hyperlink>'
    paragraph = _paragraph(link)
    write_paragraph(read_paragraph(paragraph), "phụ lục")
    found = paragraph._p.findall(".//" + qn("w:hyperlink"))
    assert [el.get(qn("w:anchor")) for el in found] == ["ref"]
    assert _order(paragraph) == ["phụ lục"]


def _with_script(before: str, script: str, after: str, *, sub: bool = False):
    paragraph = _paragraph(before)
    run = paragraph.add_run(script)
    setattr(run.font, "subscript" if sub else "superscript", True)
    paragraph.add_run(after)
    return paragraph


def _scripts(paragraph) -> list[str]:
    return [run.text for run in paragraph.runs if run.font.superscript or run.font.subscript]


def test_unit_keeps_its_exponent() -> None:
    paragraph = _with_script("The area is 25 m", "2", " per dock.")
    slot = read_paragraph(paragraph)
    assert slot.serialized_text == "The area is 25 {{m1}} per dock."
    write_paragraph(slot, "Mỗi cửa rộng {{m1}} nhân 25.")
    assert paragraph.text == "Mỗi cửa rộng m2 nhân 25."
    assert _scripts(paragraph) == ["2"]


def test_exponent_survives_in_a_paragraph_with_many_styles() -> None:
    paragraph = _paragraph()
    for index in range(10):
        paragraph.add_run(f"word{index} ").italic = index % 2 == 0
    paragraph.add_run("10")
    paragraph.add_run("6").font.superscript = True
    slot = read_paragraph(paragraph)
    write_paragraph(slot, "Khoảng {{m1}} từ")
    assert paragraph.text == "Khoảng 106 từ"
    assert _scripts(paragraph) == ["6"]


def test_mark_after_a_word_leaves_the_word_to_be_translated() -> None:
    slot = read_paragraph(_with_script("See the effect", "1", " below"))
    assert slot.serialized_text == "See the effect{{m1}} below"


def test_chemical_formula_and_ordinal() -> None:
    assert read_paragraph(_with_script("Less CO", "2", " is released", sub=True)).serialized_text == (
        "Less {{m1}} is released"
    )
    assert read_paragraph(_with_script("On the 1", "st", " of May")).serialized_text == "On the 1st of May"


def test_preview_shows_exponents() -> None:
    assert _paragraph_to_safe_html(_with_script("25 m", "2", " wide")) == "25 m<sup>2</sup> wide"


def test_unit_written_out_in_words_is_not_repeated() -> None:
    paragraph = _with_script("The area is 25 m", "2", " per dock.")
    write_paragraph(read_paragraph(paragraph), "Diện tích là 25 mét vuông.")
    assert paragraph.text == "Diện tích là 25 mét vuông."
    paragraph = _with_script("The area is 25 m", "2", " per dock.")
    write_paragraph(read_paragraph(paragraph), "Diện tích là 25.")
    assert paragraph.text == "Diện tích là 25.m2"
