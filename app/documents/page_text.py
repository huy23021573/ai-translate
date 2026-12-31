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

import re
from typing import Any

from app.documents.inline_math import is_math_span
from app.documents.math_pictures import mark_unreadable_fonts, merge_stacked_math
from app.pipeline.scripts import plain_arabic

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

# Font `Adv...` của các nhà xuất bản (Elsevier, APS) ghi dấu toán bằng mã của chữ khác
_PUBLISHER_SIGNS = str.maketrans({"þ": "+", "¼": "=", "ð": "(", "Þ": ")"})
# Ký tự điều khiển (tab, ngắt dòng mềm) không có hình, vẽ ra sẽ thành ô lỗi
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")

# Hàng chấm dẫn của mục lục: `Chương 1 ........ 5`
LEADER_RE = re.compile(r"(?:[.·․‥…_]\s*){6,}|…{2,}")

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
    # Mục lục: tên mục, hàng chấm dẫn và số trang là ba phần riêng
    cuts = {
        edge for leader in LEADER_RE.finditer("".join(char["c"][:1] for char in span["chars"]))
        for edge in leader.span()
    }
    for index, char in enumerate(span["chars"]):
        point = _point(char["origin"])
        text = repaired.get(point, char["c"])
        heavy = point in bold
        if parts and index not in cuts and (not text.strip() or parts[-1]["heavy"] == heavy):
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


def _letters_drawn_apart(content: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Các cặp `(dòng, mảnh chữ)` mà mảnh nằm lọt trong dòng nhưng được ghi thành dòng riêng.

    Font thiếu chữ có dấu thì file mượn font khác cho riêng những chữ đó: `H th ng` và `ệ`, `ố`.
    """
    lines = []
    for block in content.get("blocks") or []:
        for line in block.get("lines") or []:
            spans = [span for span in line["spans"] if _span_text(span).strip()]
            if spans and abs(float((line.get("dir") or (1, 0))[0]) - 1.0) < 0.01:
                lines.append((line, spans, "".join(_span_text(span) for span in spans)))
    pairs = []
    for piece, spans, text in lines:
        word = text.strip()
        if len(word) > 8 or not all(c.isalpha() or c.isspace() for c in word) or not _is_simple_script(word):
            continue
        size, baseline = float(spans[0]["size"]), float(spans[0]["origin"][1])
        x0 = float(spans[0]["bbox"][0])
        for line, others, longer in lines:
            if (
                line is not piece
                and len(longer) > len(text)
                and others[0]["bbox"][0] - size * 0.2 <= x0 <= others[-1]["bbox"][2] + size * 0.2
                and abs(float(others[0]["origin"][1]) - baseline) <= size * 0.15
                and abs(float(others[0]["size"]) - size) <= size * 0.3
            ):
                pairs.append((line, piece))
                break
    return pairs


def _is_simple_script(word: str) -> bool:
    """Chữ Latinh, Hy Lạp, Kirin có dấu; chữ viết từ phải sang trái hoặc CJK thì không ghép."""
    return not word.isascii() and all(ord(c) < 0x590 or 0x1E00 <= ord(c) < 0x2000 for c in word)


def _span_text(span: dict[str, Any]) -> str:
    return span["text"] if "text" in span else "".join(char["c"] for char in span["chars"])


def _put_letters_back(content: dict[str, Any]) -> None:
    pairs = _letters_drawn_apart(content)
    pieces_of: dict[int, list[dict[str, Any]]] = {}
    host_of = {id(piece): line for line, piece in pairs}
    for line, piece in pairs:
        # Dòng chứa mảnh này có thể chính nó cũng là mảnh của một dòng dài hơn
        seen = {id(line)}
        while id(line) in host_of and id(host_of[id(line)]) not in seen:
            line = host_of[id(line)]
            seen.add(id(line))
        pieces_of.setdefault(id(line), []).append(piece)
    for block in content.get("blocks") or []:
        for line in block.get("lines") or []:
            if id(line) not in pieces_of or id(line) in host_of:
                continue
            own = [(char, span) for span in line["spans"] for char in span["chars"]]
            added = [
                (char, span) for piece in pieces_of[id(line)] for span in piece["spans"]
                for char in span["chars"] if char["c"].strip()
            ]
            # Dấu cách của dòng chỉ là chỗ trống chờ chữ bị thiếu
            own = [
                (char, span) for char, span in own
                if char["c"].strip()
                or not any(
                    a["bbox"][0] < char["bbox"][2] - 0.1 and a["bbox"][2] > char["bbox"][0] + 0.1
                    for a, _ in added
                )
            ]
            spans: list[dict[str, Any]] = []
            last: Any = None
            heavy = 0
            for char, span in sorted([*own, *added], key=lambda item: item[0]["origin"][0]):
                borrowed = any(span is s for piece in pieces_of[id(line)] for s in piece["spans"])
                if not borrowed:
                    heavy = int(span.get("flags") or 0) & _BOLD_FLAG
                if span is not last:
                    flags = int(span.get("flags") or 0) | (heavy if borrowed else 0)
                    spans.append({**span, "chars": [], "flags": flags, "origin": char["origin"]})
                    last = span
                spans[-1]["chars"].append(char)
            for span in spans:
                boxes = [char["bbox"] for char in span["chars"]]
                span["bbox"] = (
                    min(b[0] for b in boxes), min(b[1] for b in boxes),
                    max(b[2] for b in boxes), max(b[3] for b in boxes),
                )
            line["spans"] = spans
        block["lines"] = [line for line in block.get("lines") or [] if id(line) not in host_of]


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
        and not re.search(r"light|thin|regular", str(span.get("font") or ""), re.IGNORECASE)
    ]
    if sum(len(s["text"]) for s in heavy) < sum(len(s["text"]) for s in spans) * 0.3:
        for span in heavy:
            span["flags"] = int(span.get("flags") or 0) | _BOLD_FLAG


def _mark_darker_cjk_fonts(page: Any, spans: list[dict[str, Any]]) -> None:
    """Font CJK của các xưởng chữ (`FZDHTJW`) không ghi độ đậm: đo lượng mực so với chữ thân bài."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for span in spans:
        text = span["text"].strip()
        cjk = sum("\u3400" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7a3" for ch in text)
        if cjk >= 2 and cjk * 2 >= len(text):
            groups.setdefault(str(span.get("font") or ""), []).append(span)
    if len(groups) < 2 or page.rotation:
        return
    import numpy as np
    import pymupdf

    pixmap = page.get_pixmap(dpi=144, colorspace=pymupdf.csGRAY, annots=False)
    image = np.frombuffer(pixmap.samples, np.uint8).reshape(pixmap.height, pixmap.stride)
    scale = 144 / 72

    def _ink(span: dict[str, Any]) -> float | None:
        x0, y0, x1, y1 = (int(v * scale) for v in span["bbox"])
        area = image[max(0, y0) : y1, max(0, x0) : min(x1, pixmap.width)].astype(float)
        if area.size < 200:
            return None
        # Chữ đậm có thể phủ hơn nửa khung, nên màu giấy lấy ở viền khung
        border = np.concatenate([area[0], area[-1], area[:, 0], area[:, -1]]).astype(int)
        paper = float(np.bincount(border).argmax())
        contrast = float(np.abs(area - paper).max())
        if contrast < 60:
            return None
        size = float(span["size"]) * scale
        return float(np.abs(area - paper).sum() / contrast / (size * (x1 - x0)))

    ink: dict[str, float] = {}
    for font, items in groups.items():
        values = sorted(v for v in map(_ink, items[:12]) if v is not None)
        if values:
            ink[font] = values[len(values) // 2]
    letters = {font: sum(len(span["text"]) for span in groups[font]) for font in ink}
    if len(ink) < 2:
        return
    body = max(letters, key=lambda font: letters[font])
    for font, value in ink.items():
        if letters[font] < letters[body] * 0.6 and value >= ink[body] * 1.35:
            for span in spans:
                if span.get("font") == font:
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
        if _is_watermark(span):
            continue
        upright = abs(float(span["dir"][0]) - 1.0) < 0.05
        for code, _glyph, origin, bbox in span["chars"]:
            if _point(origin) in left or bbox[2] <= bbox[0]:
                continue
            if code in {32, 160}:
                continue  # Dấu cách cuối dòng nằm ngoài khung; chép lại nó chỉ kéo theo vụn của chữ bên cạnh
            middle = pymupdf.Point((bbox[0] + bbox[2]) / 2, origin[1] - size * 0.3)
            if any(
                area.x0 - 0.3 <= middle.x <= area.x1 + 0.3
                # Chỉ số trên và dưới nhô ra ngoài khung, còn chữ cỡ thường là của dòng khác
                and area.y0 - margin * spill <= middle.y <= area.y1 + margin * spill
                for area, margin in replaced
                for spill in [0.3 if size < margin * 0.85 else 0.0]
            ):
                continue
            box = pymupdf.Rect(bbox[0] - 0.5, origin[1] - size * 0.95, bbox[2] + 0.5, origin[1] + size * 0.3)
            # Không chép kèm phần của chữ gốc nằm sát bên, phần đó đã có bản dịch
            for area, _ in replaced:
                if not area.intersects(box):
                    continue
                if not upright:
                    if area.x0 > box.x0:
                        box.x1 = min(box.x1, area.x0)
                    else:
                        box.x0 = max(box.x0, area.x1)
                elif area.y0 >= origin[1] - size * 0.2:
                    box.y1 = min(box.y1, area.y0)
                elif area.y1 <= origin[1] - size * 0.5:
                    box.y0 = max(box.y0, area.y1)
            if box.x1 - box.x0 < 0.5 or box.y1 - box.y0 < 0.5:
                continue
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


def _is_watermark(span: dict[str, Any]) -> bool:
    """Chữ viết chéo trang. Khung của nó phủ lên cả bảng và đoạn văn nên không chép theo khung được."""
    return min(abs(float(value)) for value in span["dir"]) > 0.08


def _watermark_font(page: Any, span: dict[str, Any], codes: set[int]) -> Any | None:
    """Font của dấu chìm: lấy từ file nếu đọc được, không thì font chuẩn cùng kiểu; `None` nếu thiếu chữ."""
    import pymupdf

    name = str(span.get("font") or "")
    for xref, ext, _kind, base, *_ in page.get_fonts(full=True):
        if ext != "n/a" and base.split("+")[-1] == name.split("+")[-1]:
            try:
                font = pymupdf.Font(fontbuffer=page.parent.extract_font(xref)[3])
            except (RuntimeError, ValueError):
                continue
            if all(font.has_glyph(code) for code in codes):
                return font
    heavy = bool(re.search(r"bold|black|heavy", name, re.I)) or bool(int(span.get("flags") or 0) & 16)
    slanted = bool(re.search(r"italic|oblique", name, re.I))
    serif = bool(re.search(r"times|serif|roman|georgia|garamond", name, re.I)) and "sans" not in name.lower()
    style = 2 * heavy + slanted
    base_name = (("tiro", "tiit", "tibo", "tibi") if serif else ("helv", "heit", "hebo", "hebi"))[style]
    for candidate in (base_name, "china-s"):
        font = pymupdf.Font(candidate)
        if all(font.has_glyph(code) for code in codes):
            return font
    return None


def draw_watermark(source: Any, target: Any, marks: list[tuple[dict[str, Any], list[Any]]], drop: float = 0.0) -> None:
    """Vẽ các chữ của dấu chìm nằm dưới nội dung của `target`, hạ xuống `drop`."""
    import pymupdf

    for span, chars in marks:
        font = _watermark_font(source, span, {char[0] for char in chars})
        if font is None:
            continue
        cos, sin = (float(value) for value in span["dir"])
        # Tọa độ trang hướng xuống dưới, nên góc quay đổi dấu
        turn = pymupdf.Matrix(cos, -sin, sin, cos, 0, 0)
        for code, _glyph, origin, _bbox in chars:
            at = pymupdf.Point(origin) + (0, drop)
            writer = pymupdf.TextWriter(target.rect)
            writer.append(at, chr(code), font=font, fontsize=float(span["size"]))
            writer.write_text(
                target, color=span["color"], opacity=float(span.get("opacity") or 1.0),
                overlay=False, morph=(at, turn),
            )


def restore_watermark(before: Any, after: Any) -> None:
    """Vẽ lại, nằm dưới nội dung, các chữ của dấu chìm đã bị xóa lây khi thay chữ nằm trên nó."""
    marks = [span for span in before.get_texttrace() if _is_watermark(span) and span.get("type") != 3]
    if not marks:
        return
    left = {_point(char[2]) for span in after.get_texttrace() for char in span["chars"]}
    lost = [
        (span, [c for c in span["chars"] if _point(c[2]) not in left and c[0] > 32]) for span in marks
    ]
    draw_watermark(before, after, [item for item in lost if item[1]])


def lift_watermark(page: Any, copies: list[Any]) -> list[tuple[dict[str, Any], list[Any]]]:
    """Gỡ dấu chìm khỏi các bản sao của trang để vẽ lại nguyên vẹn sau khi trang giãn ra.

    Trả về danh sách rỗng, và không đụng tới bản sao nào, nếu không gỡ được trọn vẹn.
    """
    import pymupdf

    trace = page.get_texttrace()
    marks = [
        (span, [c for c in span["chars"] if c[0] > 32]) for span in trace if _is_watermark(span)
    ]
    marks = [item for item in marks if item[1]]
    if not marks or any(
        span.get("type") == 3 or _watermark_font(page, span, {c[0] for c in chars}) is None
        for span, chars in marks
    ):
        return []
    area = page.rect.width * page.rect.height
    behind = [d["rect"] for d in page.get_drawings() if d.get("fill")]
    behind += [pymupdf.Rect(info["bbox"]) for info in page.get_image_info()]
    behind = [rect & page.rect for rect in behind if rect.intersects(page.rect)]
    if any(rect.width * rect.height > area * 0.5 for rect in behind):
        return []  # Nền phủ kín trang sẽ che mất dấu chìm vẽ bên dưới nó
    others = [
        pymupdf.Rect(char[3]) for span in trace if not _is_watermark(span)
        for char in span["chars"] if char[0] > 32
    ]
    spots: list[Any] = []
    for span, chars in marks:
        cos, sin = (float(value) for value in span["dir"])
        size = float(span["size"])
        for char in chars:
            box = pymupdf.Rect(char[3])
            x, y = char[2]
            spot = next(
                (
                    pymupdf.Rect(px - 0.2, py - 0.2, px + 0.2, py + 0.2)
                    for along in (0.25, 0.15, 0.35, 0.08, 0.45)
                    for up in (0.35, 0.2, 0.5, 0.1, 0.6)
                    for px, py in [(
                        x + size * (along * cos + up * sin), y + size * (along * sin - up * cos),
                    )]
                    if box.contains((px, py))
                    and not any(o.x0 - 1 < px < o.x1 + 1 and o.y0 - 1 < py < o.y1 + 1 for o in others)
                ),
                None,
            )
            if spot is None:
                return []
            spots.append(spot)
    for copy in copies:
        for spot in spots:
            copy.add_redact_annot(spot, fill=False)
        copy.apply_redactions(
            images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE
        )
    return marks


def read_page_text(page: Any) -> dict[str, Any]:
    """Như `page.get_text("dict")`, nhưng đã sửa chữ lỗi, chữ đậm giả và chiều cao dòng."""
    repaired, bold = _drawn_letters(page)
    textpage = _content_only(page)
    content = page.get_text("dict", textpage=textpage)
    scattered = bool(_letters_drawn_apart(content))
    has_leaders = any(
        LEADER_RE.search(span["text"]) and re.search(r"\w", span["text"])
        for block in content.get("blocks") or [] for line in block.get("lines") or []
        for span in line["spans"]
    )
    letter_by_letter = bool(repaired or bold or scattered or has_leaders)
    if letter_by_letter:
        content = page.get_text("rawdict", textpage=textpage)
    if scattered:
        _put_letters_back(content)
    spans: list[dict[str, Any]] = []
    for block in content.get("blocks") or []:
        for line in block.get("lines") or []:
            if letter_by_letter:
                line["spans"] = [
                    part for span in line["spans"] for part in _rebuild_span(span, repaired, bold)
                ]
            spans.extend(line["spans"])
    mark_unreadable_fonts(page, spans, is_math_span)
    for span in spans:
        span["text"] = plain_arabic(_CONTROL_CHARS_RE.sub(" ", span["text"]))
        if re.match(r"(?:\w{6}\+)?Adv(?:P|TT|OT|PS|Math)", str(span.get("font") or "")):
            span["text"] = span["text"].translate(_PUBLISHER_SIGNS)
        _trim_height(span)
    _mark_heavy_fonts(spans)
    _mark_darker_cjk_fonts(page, spans)
    merge_stacked_math(page, content, is_math_span)
    return content
