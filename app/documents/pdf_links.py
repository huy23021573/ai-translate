"""Giữ liên kết của trang PDF khi chữ bên dưới được thay bằng bản dịch.

Đối tượng liên kết gốc được dùng lại nguyên vẹn (địa chỉ, đích đến, kiểu viền), chỉ đổi vị trí.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_REFERENCE_RE = re.compile(r"(\d+)\s+0\s+R")


@dataclass(slots=True)
class PageLink:
    xref: int
    rect: Any  # vị trí trong trang gốc
    text: str
    slot_rect: Any | None  # khung chữ gốc chứa liên kết


def _annotation_refs(page: Any) -> list[int]:
    kind, value = page.parent.xref_get_key(page.xref, "Annots")
    if kind == "xref":
        value = page.parent.xref_object(int(value.split()[0]), compressed=True)
    return [int(number) for number in _REFERENCE_RE.findall(value)] if kind in ("xref", "array") else []


def _write_refs(page: Any, refs: list[int]) -> None:
    page.parent.xref_set_key(page.xref, "Annots", "[" + " ".join(f"{ref} 0 R" for ref in refs) + "]")


def detach_links(page: Any, slot_rects: list[Any]) -> list[PageLink]:
    """Gỡ liên kết khỏi trang trước khi xóa chữ."""
    import pymupdf

    refs = set(_annotation_refs(page))
    links: list[PageLink] = []
    for link in page.get_links():
        if link["xref"] not in refs:
            continue
        rect = pymupdf.Rect(link["from"])
        holder = max(slot_rects, key=lambda slot: (slot & rect).get_area(), default=None)
        # Dòng mục lục có liên kết trải tới số trang: chỉ dời theo trang, không thu về tên mục
        if holder is not None and (holder & rect).get_area() < rect.get_area() * 0.6:
            holder = None
        links.append(PageLink(link["xref"], rect, " ".join(page.get_textbox(rect).split()), holder))
    if links:
        taken = {link.xref for link in links}
        _write_refs(page, [ref for ref in _annotation_refs(page) if ref not in taken])
    return links


def attach_links(page: Any, links: list[PageLink]) -> None:
    if links:
        _write_refs(page, [*_annotation_refs(page), *(link.xref for link in links)])


def _new_place(link: PageLink, sheet: Any, box: Any) -> Any | None:
    """Vị trí của liên kết trong đoạn dịch.

    Chữ không đổi (địa chỉ web, số tài liệu tham khảo) thì tìm lại đúng chữ đó, còn lại lấy theo tỷ lệ.
    """
    import pymupdf

    words = [pymupdf.Rect(word[:4]) for word in sheet.get_text("words", clip=box)]
    if not words:
        return None
    area = pymupdf.Rect(words[0])
    for word in words[1:]:
        area |= word
    old = link.slot_rect
    part = link.rect & old
    x0, x1 = ((x - old.x0) / old.width * area.width + area.x0 for x in (part.x0, part.x1))
    y0, y1 = ((y - old.y0) / old.height * area.height + area.y0 for y in (part.y0, part.y1))
    guess = pymupdf.Rect(x0, y0, x1, y1)
    if link.text:
        same = sheet.search_for(link.text, clip=box)
        if same:
            middle = (guess.tl + guess.br) / 2
            return min(same, key=lambda found: abs((found.tl + found.br) / 2 - middle))
    return guess


def place_links(page: Any, links: list[PageLink], sheet: Any, moved: dict[tuple[float, ...], Any]) -> None:
    """Đặt liên kết lên chữ đã dịch. `moved` là khung mới của từng khung chữ gốc."""
    doc = page.parent
    origin, height = page.mediabox, float(page.rect.height)
    for link in links:
        box = moved.get(tuple(link.slot_rect)) if link.slot_rect is not None else None
        place = _new_place(link, sheet, box) if box is not None else None
        if place is None:
            continue
        x0, x1 = place.x0 + origin.x0, place.x1 + origin.x0
        y0, y1 = height - place.y1 + origin.y0, height - place.y0 + origin.y0
        doc.xref_set_key(link.xref, "Rect", f"[{x0:.2f} {y0:.2f} {x1:.2f} {y1:.2f}]")
        # Vùng bấm chi tiết của bản gốc không còn khớp với chữ mới
        if doc.xref_get_key(link.xref, "QuadPoints")[0] != "null":
            doc.xref_set_key(link.xref, "QuadPoints", "null")
