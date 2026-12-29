"""Đoạn văn Word: công thức, liên kết, tab và dấu chú thích phải còn nguyên sau khi dịch."""

from __future__ import annotations

import docx
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn

from app.documents.docx_paragraph import read_paragraph, write_paragraph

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
