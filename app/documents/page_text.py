"""Đọc chữ của một trang PDF và sửa những chỗ chính file đó ghi sai.

- Word chỉ ghi một nửa mã của chữ Cambria Math nghiêng, nên đọc ra ký tự lỗi U+FFFD.
  Số hiệu hình vẽ vẫn cho biết đó là chữ nào.
- Với font không có bản đậm, Word tạo chữ "đậm" bằng cách viền thêm nét. Tên font không
  cho biết điều này.
- Tiêu đề tiếng Trung dùng SimHei, font nét đậm đi cùng chữ SimSun, mà không có dấu hiệu in đậm.
- Con dấu chữ ký và ô biểu mẫu nằm đè trên trang, không thay được, nên được bỏ qua.
- Font toán khai báo dòng cao gấp năm lần chữ, làm các khung chồng lên nhau.
"""

from __future__ import annotations

from typing import Any

# `(hình đầu, hình cuối, ký tự đầu)` trong Cambria Math; các dòng cuối là bản vẽ nhỏ hơn
# của cùng những chữ đó, dùng cho chỉ số trên và dưới
_CAMBRIA_MATH_GLYPHS = (
    (0x06EF, 0x0743, 0x1D400),
    (0x0745, 0x0756, 0x1D456),
    (0x07BF, 0x07E9, 0x1D6E2),
    (0x07EC, 0x07F8, 0x1D70F),
    (0x086D, 0x08A0, 0x1D468),
    (0x08A1, 0x08CB, 0x1D71C),
    (0x0981, 0x0A9E, 0x1D552),
    (0x0A9F, 0x0AD8, 0x1D6A8),
    (0x0AD9, 0x0B0A, 0x1D7CE),
    (0x0BBA, 0x0BDA, 0x1D434),
    (0x0BDC, 0x0BED, 0x1D456),
    (0x0CB2, 0x0CD2, 0x1D434),
    (0x0CD4, 0x0CE5, 0x1D456),
    (0x0CE6, 0x0D10, 0x1D6E2),
)
# Chữ và dấu mà Word không ghi mã nào: h Planck, dấu tổng lớn, dấu ngã rộng
_CAMBRIA_MATH_SIGNS = {0x0744: "ℎ", 0x0DCD: "∑", 0x0DE9: "˜"}
_BOLD_FLAG = 16
_TALLEST_LINE = 2.2  # lần cỡ chữ
_HEAVY_CJK_FONTS = ("simhei", "heiti")

_Point = tuple[float, float]


def _is_broken(code: int) -> bool:
    return code == 0xFFFD or 0xD800 <= code < 0xE000


def _letter_of(font: str, glyph: int) -> str | None:
    if "CambriaMath" not in font.replace(" ", ""):
        return None
    if glyph in _CAMBRIA_MATH_SIGNS:
        return _CAMBRIA_MATH_SIGNS[glyph]
    for first, last, start in _CAMBRIA_MATH_GLYPHS:
        if first <= glyph <= last:
            return chr(start + glyph - first)
    return None


def _point(origin: Any) -> _Point:
    return round(float(origin[0]), 1), round(float(origin[1]), 1)


def _drawn_letters(page: Any) -> tuple[dict[_Point, str], set[_Point]]:
    """Vị trí và giá trị thật của các chữ không đọc được, cùng vị trí các chữ được viền nét."""
    repaired: dict[_Point, str] = {}
    filled: set[_Point] = set()
    outlined: set[_Point] = set()
    for span in page.get_texttrace():
        for code, glyph, origin, _box in span["chars"]:
            if _is_broken(code) and (letter := _letter_of(span["font"], glyph)):
                repaired[_point(origin)] = letter
            if span["type"] == 0:
                filled.add(_point(origin))
            elif span["type"] == 1:
                outlined.add(_point(origin))
    # Chữ chỉ có viền là chữ rỗng, không phải chữ đậm
    return repaired, outlined & filled


def _rebuild_span(
    span: dict[str, Any], repaired: dict[_Point, str], bold: set[_Point]
) -> list[dict[str, Any]]:
    """Đổi một span đang chia theo từng chữ thành các span thường, mỗi độ đậm một span."""
    parts: list[dict[str, Any]] = []
    for char in span["chars"]:
        point = _point(char["origin"])
        text = repaired.get(point, char["c"])
        heavy = point in bold
        if parts and (not text.strip() or parts[-1]["heavy"] == heavy):
            part = parts[-1]
            part["text"] += text
            part["bbox"] = (*part["bbox"][:2], max(part["bbox"][2], char["bbox"][2]), part["bbox"][3])
            continue
        x0, _, x1, _ = char["bbox"]
        parts.append(
            {
                **{key: value for key, value in span.items() if key != "chars"},
                "text": text,
                "heavy": heavy,
                "origin": tuple(char["origin"]),
                "bbox": (x0, span["bbox"][1], x1, span["bbox"][3]),
                "flags": int(span.get("flags") or 0) | (_BOLD_FLAG if heavy else 0),
            }
        )
    return parts


def _trim_height(span: dict[str, Any]) -> None:
    x0, y0, x1, y1 = span["bbox"]
    size = float(span.get("size") or 0)
    if size and span.get("origin") and y1 - y0 > size * _TALLEST_LINE:
        baseline = float(span["origin"][1])
        span["bbox"] = (x0, max(y0, baseline - size * 0.9), x1, min(y1, baseline + size * 0.25))


def _mark_heavy_fonts(spans: list[dict[str, Any]]) -> None:
    """Coi SimHei là chữ đậm khi nó nổi bật, không áp dụng cho trang viết toàn bằng SimHei."""
    heavy = [
        span for span in spans
        if any(name in str(span.get("font") or "").lower() for name in _HEAVY_CJK_FONTS)
    ]
    if sum(len(s["text"]) for s in heavy) < sum(len(s["text"]) for s in spans) * 0.3:
        for span in heavy:
            span["flags"] = int(span.get("flags") or 0) | _BOLD_FLAG


def _content_only(page: Any) -> Any | None:
    """Lấy riêng chữ của trang khi có con dấu, ghi chú hoặc ô biểu mẫu nằm đè lên."""
    import pymupdf

    if page.rotation or (page.first_annot is None and page.first_widget is None):
        return None
    textpage = page.get_displaylist(annots=0).get_textpage(pymupdf.TEXTFLAGS_DICT)
    if not isinstance(textpage, pymupdf.TextPage):
        textpage = pymupdf.TextPage(textpage)
    textpage.parent = page  # `page.get_text` không nhận chữ của trang khác
    return textpage


def find_erased_letters(
    before: Any, after: Any, replaced: list[tuple[Any, float]]
) -> list[Any]:
    """Khung các chữ có ở trang `before` nhưng mất ở `after` mà không có bản dịch thay thế.

    Khi xóa một dòng, công thức gần đó cũng bị xóa nếu font của nó khai báo chữ rất cao.
    `replaced` liệt kê các vùng đã xóa kèm cỡ chữ.
    """
    import pymupdf

    left = {
        _point(char[2]) for span in after.get_texttrace() for char in span["chars"]
    }
    boxes: list[Any] = []
    for span in before.get_texttrace():
        size = float(span["size"])
        for _code, _glyph, origin, bbox in span["chars"]:
            if _point(origin) in left or bbox[2] <= bbox[0]:
                continue
            middle = pymupdf.Point((bbox[0] + bbox[2]) / 2, origin[1] - size * 0.3)
            if any(
                area.x0 - 1.0 <= middle.x <= area.x1 + 1.0
                and area.y0 - margin * 0.3 <= middle.y <= area.y1 + margin * 0.3
                for area, margin in replaced
            ):
                continue
            box = pymupdf.Rect(bbox[0] - 0.5, origin[1] - size * 0.95, bbox[2] + 0.5, origin[1] + size * 0.3)
            near = next(
                (b for b in reversed(boxes)
                 if abs(b.y1 - box.y1) <= size * 0.5 and b.x0 - size <= box.x1 and box.x0 <= b.x1 + size),
                None,
            )
            if near is not None:
                near.include_rect(box)
            else:
                boxes.append(box)
    return boxes


def read_page_text(page: Any) -> dict[str, Any]:
    """Như `page.get_text("dict")`, nhưng đã sửa chữ lỗi, chữ đậm giả và chiều cao dòng."""
    repaired, bold = _drawn_letters(page)
    letter_by_letter = bool(repaired or bold)
    content = page.get_text(
        "rawdict" if letter_by_letter else "dict", textpage=_content_only(page)
    )
    spans: list[dict[str, Any]] = []
    for block in content.get("blocks") or []:
        for line in block.get("lines") or []:
            if letter_by_letter:
                line["spans"] = [
                    part for span in line["spans"] for part in _rebuild_span(span, repaired, bold)
                ]
            for span in line["spans"]:
                _trim_height(span)
            spans.extend(line["spans"])
    _mark_heavy_fonts(spans)
    return content
