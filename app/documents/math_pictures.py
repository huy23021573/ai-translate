"""Công thức trong câu mà PDF ghi sai mã chữ: đặt hình lấy từ trang gốc vào bản dịch.

Một số font toán nhúng trong PDF không có bảng mã đúng: `k` đọc ra ký tự điều khiển, `θ` đọc ra
`2`. Không đọc lại được từ chữ, nhưng hình vẽ trên trang vẫn đúng.
"""

from __future__ import annotations

import re
from typing import Any

# Chỗ của ký tự không đọc được
UNREADABLE = "\u25af"
_NAME_RE = re.compile(r"glyphs_(\d+)((?:_-?\d+){4})\.png")
_BAD_CHAR_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ufffd]")
_DPI = 432


def mark_unreadable_fonts(page: Any, spans: list[dict[str, Any]], is_math_font: Any) -> None:
    """Đánh dấu mọi span của font toán có ký tự hỏng; chữ khác của font đó cũng không tin được."""
    bad = {
        span["font"] for span in spans
        if is_math_font(span) and _BAD_CHAR_RE.search(span["text"].strip(" \t\r\n") or "")
    }
    for span in spans:
        if span["font"] in bad:
            span["unreadable_on"] = int(page.number)
            span["text"] = re.sub(r"[\x00-\x1f\x7f-\x9f\ufffd]", UNREADABLE, span["text"])


def picture_tag(spans: list[dict[str, Any]], size: float, baseline: float) -> str:
    """Thẻ `<img>` cho công thức; tên file ghi trang và khung cần chụp."""
    x0 = min(span["bbox"][0] for span in spans)
    x1 = max(span["bbox"][2] for span in spans)
    # Khung của font toán có khi cao gần gấp đôi chữ, lấy cả khung thì dính chân chữ của dòng trên
    edges = [
        (span["bbox"][1], span["bbox"][3])
        if span["text"] == UNREADABLE or "CMEX" in str(span.get("font") or "") or "origin" not in span
        else (
            max(span["bbox"][1], span["origin"][1] - span["size"] * 0.95),
            min(span["bbox"][3], span["origin"][1] + span["size"] * 0.3),
        )
        for span in spans
    ]
    top, bottom = min(edge[0] for edge in edges), max(edge[1] for edge in edges)
    # Trình dàn chữ căn giữa hình theo trục của dòng, nên hình phải đối xứng quanh trục đó
    axis = baseline - size * 0.25
    half = max(axis - top, bottom - axis)
    box = [round(v * 10) for v in (x0 - 0.3, axis - half, x1 + 0.3, axis + half)]
    # Công thức có thể bắt đầu bằng chữ của font khác, đọc được bình thường
    page = next(span["unreadable_on"] for span in spans if "unreadable_on" in span)
    name = "_".join(str(v) for v in ["glyphs", page, *box]) + ".png"
    width, height = (box[2] - box[0]) / 10, (box[3] - box[1]) / 10
    return (
        f'<img src="{name}" style="width:{width:.1f}pt;height:{height:.1f}pt;vertical-align:middle"/>'
    )


def image_bars(page: Any) -> list[Any]:
    """Gạch phân số vẽ bằng một ảnh mỏng, như trong các PDF cũ tạo từ dvips."""
    import pymupdf

    boxes = [pymupdf.Rect(info["bbox"]) for info in page.get_image_info()]
    return [box for box in boxes if box.height <= 1.5 and 2.0 <= box.width <= 120.0]


def _is_radical(span: dict[str, Any]) -> bool:
    text = span["text"].strip()
    return text == "√" or ("CMEX" in str(span.get("font") or "") and text in {"p", "q", "r", "s"})


def _stacked_parts(bar: Any, spans: list[dict[str, Any]], is_math_font: Any) -> list[dict[str, Any]]:
    """Các span của phân số có gạch `bar`, hoặc của căn thức có nét trên `bar`; rỗng nếu không phải."""
    y = (bar.y0 + bar.y1) / 2
    root = next(
        (s for s in spans if _is_radical(s) and abs(s["bbox"][2] - bar.x0) <= 2.5 and s["bbox"][1] - 3 <= y),
        None,
    )
    above, below = [], []
    over = [
        span for span in spans
        if span is not root
        and min(span["bbox"][2], bar.x1) - max(span["bbox"][0], bar.x0)
        >= min(1.0, (span["bbox"][2] - span["bbox"][0]) * 0.5)
    ]
    # Chữ thò ra hai bên gạch là của dòng trên hoặc dòng dưới, không dùng để đo
    near = [
        float(s["size"]) for s in over
        if abs(s["origin"][1] - y) <= 14.0 and not _is_radical(s)
        and s["bbox"][0] >= bar.x0 - 2.5 and s["bbox"][2] <= bar.x1 + 3.5
    ]
    size = max(near, default=0.0)  # Chỉ số nhỏ nằm thấp hơn chữ chính, nên tính theo cỡ chữ chính
    for span in over:
        x0, _, x1, _ = span["bbox"]
        base = float(span["origin"][1])
        side = above if y - size * 1.25 <= base <= y + 0.5 else below if y + 2.0 <= base <= y + size * 1.6 else None
        if side is None or (root is not None and side is above):
            continue
        if x0 < bar.x0 - 2.5 or x1 > bar.x1 + 3.5:
            return []
        side.append(span)
    if not below or (root is None and not above):
        return []
    parts = [*above, *below, *([root] if root is not None else [])]
    words = any(re.search(r"[^\W\d_]{4}", s["text"]) and not is_math_font(s) for s in parts)
    return [] if words or not any(map(is_math_font, parts)) else parts


def _gather_line(content: dict[str, Any], middle: dict[str, Any]) -> None:
    """Đưa các mẩu của dòng chứa công thức `middle` về một dòng; PDF cắt dòng ở hai bên phân số."""
    size, baseline = float(middle["size"]), float(middle["origin"][1])
    lines = [line for block in content["blocks"] for line in block.get("lines") or []]
    home = next(line for line in lines if any(s is middle for s in line["spans"]))
    left, right = middle["bbox"][0], middle["bbox"][2]
    waiting = [
        line for line in lines
        if line is not home
        and tuple(line.get("dir") or (1.0, 0.0)) == (1.0, 0.0)
        and any(
            (abs(s["origin"][1] - baseline) <= 1.0 and abs(float(s["size"]) - size) <= size * 0.2)
            # Dấu tích phân, tổng treo từ trên xuống nên gốc của nó cao hơn chân dòng gần một chữ
            or ("CMEX" in str(s.get("font")) and size * 0.5 <= baseline - s["origin"][1] <= size)
            for s in line["spans"] if s["text"].strip()
        )
    ]
    row = [home]
    grown = True
    while grown:
        grown = False
        for line in list(waiting):
            x0 = min(s["bbox"][0] for s in line["spans"])
            x1 = max(s["bbox"][2] for s in line["spans"])
            if x0 - right > size * 0.8 or left - x1 > size * 0.8:
                continue
            waiting.remove(line)
            row.append(line)
            left, right, grown = min(left, x0), max(right, x1), True
    if len(row) == 1:
        return
    first = min(row, key=lambda line: min(s["bbox"][0] for s in line["spans"]))
    first["spans"] = sorted((s for line in row for s in line["spans"]), key=lambda s: s["bbox"][0])
    first["bbox"] = (
        left, min(line["bbox"][1] for line in row), right, max(line["bbox"][3] for line in row)
    )
    for block in content["blocks"]:
        if "lines" in block:
            block["lines"] = [
                line for line in block["lines"] if line is first or not any(line is r for r in row)
            ]


def merge_stacked_math(page: Any, content: dict[str, Any], is_math_font: Any) -> None:
    """Phân số và căn thức nằm trong câu: thay bằng một ký hiệu duy nhất, sẽ vẽ bằng hình gốc.

    Tử và mẫu nằm ở những dòng khác nhau, viết lại bằng chữ thì mất tử số hoặc lệch dấu căn.
    """
    import pymupdf

    spans = [
        span for block in content.get("blocks") or [] for line in block.get("lines") or []
        for span in line["spans"] if span["text"].strip()
    ]
    if page.rotation or not any(map(is_math_font, spans)):
        return
    groups: list[tuple[Any, list[dict[str, Any]]]] = []
    for bar in [*(pymupdf.Rect(d["rect"]) for d in page.get_drawings()), *image_bars(page)]:
        if bar.height > 1.5 or not 2.0 <= bar.width <= 120.0:
            continue
        parts = _stacked_parts(bar, spans, is_math_font)
        if not parts:
            continue
        # Khung của dấu căn cao quá nét vẽ, chỉ lấy bề ngang; `Rect` bỏ qua khung có chiều cao bằng 0
        inked = [s["bbox"] for s in parts if not _is_radical(s)]
        box = pymupdf.Rect(
            min([bar.x0, *(s["bbox"][0] for s in parts)]),
            min([bar.y0 - 0.6, *(b[1] for b in inked)]),
            max([bar.x1, *(b[2] for b in inked)]),
            max([bar.y1 + 0.6, *(b[3] for b in inked)]) + (3.0 if len(inked) < len(parts) else 0.0),
        )
        # Phân số nằm trong căn, hoặc hai gạch của cùng một công thức
        for other in [g for g in groups if any(a is b for a in g[1] for b in parts)]:
            groups.remove(other)
            box |= other[0]
            parts += [s for s in other[1] if not any(s is p for p in parts)]
        groups.append((box, parts))
    for box, parts in groups:
        middle = (box.y0 + box.y1) / 2
        near = [
            s for s in spans
            if not is_math_font(s) and not any(s is p for p in parts)
            and re.search(r"[^\W\d_]{2}", s["text"])
            and box.y0 < s["origin"][1] - s["size"] * 0.25 < box.y1
            and max(s["bbox"][0] - box.x1, box.x0 - s["bbox"][2]) <= 160.0
        ]
        if not near:
            continue  # Công thức đứng riêng được giữ nguyên trên trang
        words = min(near, key=lambda s: abs(s["origin"][1] - s["size"] * 0.25 - middle))
        size, baseline = float(words["size"]), float(words["origin"][1])
        merged = {
            **next(filter(is_math_font, parts)),
            "text": UNREADABLE,
            "size": size,
            "bbox": (box.x0, box.y0, box.x1, box.y1),
            "origin": (box.x0, baseline),
            "unreadable_on": int(page.number),
        }
        placed = False
        for block in content["blocks"]:
            for line in block.get("lines") or []:
                kept = [s for s in line["spans"] if not any(s is p for p in parts)]
                if len(kept) == len(line["spans"]):
                    continue
                if not placed:
                    kept.append(merged)
                    placed = True
                line["spans"] = kept
                if kept:
                    around = pymupdf.Rect(kept[0]["bbox"])
                    for span in kept[1:]:
                        around |= pymupdf.Rect(span["bbox"])
                    line["bbox"] = tuple(around)
            if "lines" in block:
                block["lines"] = [line for line in block["lines"] if line["spans"]]
        spans = [s for s in spans if not any(s is p for p in parts)] + [merged]
        _gather_line(content, merged)


def picture_areas(markup: str, page_number: int) -> list[Any]:
    """Khung trên trang gốc của các hình công thức có trong `markup`."""
    import pymupdf

    return [
        pymupdf.Rect([int(v) / 10 for v in match.group(2).strip("_").split("_")])
        for match in _NAME_RE.finditer(markup)
        if int(match.group(1)) == page_number
    ]


def add_pictures(markup: str, source: Any, archive: Any, done: set[str]) -> None:
    """Chụp các hình mà `markup` cần từ tài liệu gốc `source` và đưa vào `archive`."""
    import pymupdf

    for match in _NAME_RE.finditer(markup):
        if match.group(0) in done:
            continue
        x0, y0, x1, y1 = (int(v) / 10 for v in match.group(2).strip("_").split("_"))
        page = source[int(match.group(1))]
        pixmap = page.get_pixmap(dpi=_DPI, clip=pymupdf.Rect(x0, y0, x1, y1), alpha=True)
        archive.add(pixmap.tobytes("png"), match.group(0))
        done.add(match.group(0))
