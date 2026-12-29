"""Giữ đúng độ đậm của chữ được tô viền (cách nhiều phần mềm tạo chữ đậm giả).

Khi xóa chữ, MuPDF viết lại nội dung trang nhưng bỏ mất lệnh đặt độ dày nét nằm trong khối chữ.
Nét về mặc định 1pt làm phần chữ còn lại đậm nhòe, nên phải đặt lại độ dày gốc.
"""

from __future__ import annotations

import re
from typing import Any

# Bỏ qua chuỗi chữ và ảnh nhúng, vì bên trong có thể tình cờ chứa ký tự giống lệnh
_OPERATOR_RE = re.compile(
    rb"(?P<skip>\((?:\\.|[^\\()]|\((?:\\.|[^\\()]|\((?:\\.|[^\\()])*\))*\))*\)"
    rb"|<[0-9a-fA-F\s]*>|%[^\r\n]*|\bBI\s.*?\sEI\b)"
    rb"|(?<![\w./-])(?P<width>\d*\.?\d+)\s+w(?![\w*])"
    rb"|(?<![\w./-])(?P<mode>[0-7])\s+Tr(?!\w)"
    rb"|(?<![\w./])(?P<op>BT|ET|q|Q|Tj|TJ)(?![\w*])",
    re.DOTALL,
)
_OUTLINED = {b"1", b"2", b"5", b"6"}


def outline_width(page: Any) -> float | None:
    """Độ dày nét hay dùng nhất của chữ tô viền trên trang, None nếu trang không có."""
    content = page.read_contents()
    if not re.search(rb"[1256]\s+Tr\b", content):
        return None
    widths: dict[float, int] = {}
    width, mode = 1.0, b"0"
    saved: list[tuple[float, bytes]] = []
    for match in _OPERATOR_RE.finditer(content):
        if match["width"]:
            width = float(match["width"])
        elif match["mode"]:
            mode = match["mode"]
        elif match["op"] == b"q":
            saved.append((width, mode))
        elif match["op"] == b"Q" and saved:
            width, mode = saved.pop()
        elif match["op"] in (b"Tj", b"TJ") and mode in _OUTLINED:
            widths[width] = widths.get(width, 0) + 1
    return max(widths, key=lambda w: widths[w]) if widths else None


def restore_outline_width(page: Any, outline: float) -> None:
    """Đặt lại độ dày nét cho chữ tô viền, và trả độ dày cũ cho các hình vẽ sau đó."""
    content = page.read_contents()
    out: list[bytes] = []
    done = 0
    width, mode, in_text = b"1", b"0", False
    saved: list[tuple[bytes, bytes]] = []
    setting = b" %.4f w" % outline
    for match in _OPERATOR_RE.finditer(content):
        extra = b""
        if match["width"]:
            width = match["width"]
        elif match["mode"]:
            mode = match["mode"]
            if in_text:
                extra = setting if mode in _OUTLINED else b" " + width + b" w"
        elif match["op"] == b"q":
            saved.append((width, mode))
        elif match["op"] == b"Q" and saved:
            width, mode = saved.pop()
        elif match["op"] == b"BT":
            in_text = True
            extra = setting if mode in _OUTLINED else b""
        elif match["op"] == b"ET":
            in_text = False
            extra = b" " + width + b" w" if mode in _OUTLINED else b""
        if extra:
            out += [content[done : match.end()], extra, b" "]
            done = match.end()
    if not out:
        return
    out.append(content[done:])
    doc = page.parent
    first, *rest = page.get_contents()
    doc.update_stream(first, b"".join(out))
    for xref in rest:
        doc.update_stream(xref, b" ")
