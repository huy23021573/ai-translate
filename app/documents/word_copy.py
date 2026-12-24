"""Build a Word file whose pages look exactly like a translated PDF.

Word converts PDFs into its own flowing layout when it opens them, which moves columns and
figures. Here every page is one full-page picture, so nothing can move (nor be edited).
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from typing import Any

_PAGE_DPI = 200
_MAX_PNG_BYTES = 1_500_000


def _page_picture(page: Any) -> bytes:
    pixmap = page.get_pixmap(dpi=_PAGE_DPI, alpha=False)
    png = pixmap.tobytes("png")
    # Scans and photos compress far better as JPEG
    return png if len(png) <= _MAX_PNG_BYTES else pixmap.tobytes("jpeg", jpg_quality=88)


def _pin_to_page(run: Any, index: int) -> None:
    """Turn the run's inline picture into one fixed at the top-left corner of the page."""
    from docx.oxml import OxmlElement, parse_xml
    from docx.oxml.ns import nsdecls, qn

    inline = run._r.find(f".//{qn('wp:inline')}")
    extent = inline.find(qn("wp:extent"))
    anchor = parse_xml(
        f'<wp:anchor {nsdecls("wp", "a", "pic", "r")} distT="0" distB="0" distL="0" distR="0" '
        'simplePos="0" relativeHeight="0" behindDoc="1" locked="1" layoutInCell="1" '
        'allowOverlap="1"><wp:simplePos x="0" y="0"/>'
        '<wp:positionH relativeFrom="page"><wp:posOffset>0</wp:posOffset></wp:positionH>'
        '<wp:positionV relativeFrom="page"><wp:posOffset>0</wp:posOffset></wp:positionV>'
        f'<wp:extent cx="{extent.get("cx")}" cy="{extent.get("cy")}"/>'
        '<wp:effectExtent l="0" t="0" r="0" b="0"/><wp:wrapNone/>'
        f'<wp:docPr id="{index + 1}" name="Trang {index + 1}" descr="Trang {index + 1}"/>'
        "</wp:anchor>"
    )
    anchor.append(OxmlElement("wp:cNvGraphicFramePr"))
    anchor.append(inline.find(qn("a:graphic")))
    inline.getparent().replace(inline, anchor)


PagePicture = tuple[float, float, bytes]


def iter_page_pictures(pdf_bytes: bytes) -> Iterator[PagePicture]:
    """Yield `(width, height, picture)` of each page. PyMuPDF must stay on one thread."""
    import pymupdf

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        for page in pdf:
            yield round(page.rect.width, 1), round(page.rect.height, 1), _page_picture(page)


def build_word_copy(pdf_bytes: bytes) -> bytes:
    return build_word_from_pictures(list(iter_page_pictures(pdf_bytes)))


def build_word_from_pictures(pages: list[PagePicture]) -> bytes:
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.shared import Pt

    word = Document()
    previous_size: tuple[float, float] | None = None
    for index, (width, height, picture) in enumerate(pages):
        size = (width, height)
        new_section = previous_size is not None and size != previous_size
        section = word.add_section(WD_SECTION.NEW_PAGE) if new_section else word.sections[-1]
        section.page_width, section.page_height = Pt(width), Pt(height)
        section.left_margin = section.right_margin = Pt(28)
        section.top_margin = section.bottom_margin = Pt(28)

        paragraph = word.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.page_break_before = index > 0 and not new_section
        run = paragraph.add_run()
        run.add_picture(io.BytesIO(picture), width=Pt(width), height=Pt(height))
        _pin_to_page(run, index)
        previous_size = size

    out = io.BytesIO()
    word.save(out)
    return out.getvalue()
