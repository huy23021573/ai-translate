"""Ghép và tách các mẩu chữ trên một trang PDF thành từng dòng đúng nghĩa."""

from __future__ import annotations

import re
from collections.abc import (
    Sequence,
)
from typing import (
    Any,
)

from app.documents.inline_math import (
    MATH_TOKEN_RE,
    InlineMath,
    fraction,
    is_math_span,
    tokenize_spans,
)
from app.documents.pdf_fonts import (
    _CJK_CHAR_RE,
    _join_lines_smart,
    _span_style,
)
from app.documents.pdf_tables import (
    _find_containing_cell,
    _has_vertical_rule_between,
)

_FOOTNOTE_START_RE = re.compile(r"^\s*([*∗†‡§¶]+|\d{1,2})\s?(?=[^\W\d_])")


_BULLET_START_RE = re.compile(r"^\s*(?:[•●▪◦○◯■□◆◇►▶‣➢➤✓✔\-–—*]|\d+[.)]|[a-zA-Z][.)])\s+")


_RTL_RE = re.compile(r"[\u0590-\u08ff\ufb1d-\ufdff\ufe70-\ufeff]")


_EMAIL_OR_URL_RE = re.compile(r"^\s*(?:\S+@\S+\.\w+|(?:https?://|www\.)\S+)\s*$", re.I)


def _is_rtl(text: str) -> bool:
    return len(_RTL_RE.findall(text)) * 2 > len(re.findall(r"[^\W\d_]", text))


def _without_outer_spaces(span: dict[str, Any]) -> dict[str, Any]:
    """Thu khung của span lại khi hai đầu là một dãy dấu cách, để khung không lấn sang ô bên."""
    text, size = span["text"], float(span.get("size") or 11.0)
    before = len(text) - len(text.lstrip(" "))
    after = len(text) - len(text.rstrip(" "))
    if before < 3 and after < 3 or _RTL_RE.search(text):
        return span
    x0, y0, x1, y1 = span["bbox"]
    space = min(size * 0.25, (x1 - x0) / len(text))
    x0 += before * space if before >= 3 else 0.0
    x1 -= after * space if after >= 3 else 0.0
    text = (" " if before else "") + text.strip(" ") + (" " if after else "")
    return {**span, "text": text, "bbox": (x0, y0, x1, y1)}


def _attach_drop_caps(fragments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chữ cái lớn đầu đoạn được trả về cho từ của nó: `T` + `HE recent` → `THE recent`."""
    result = list(fragments)
    for cap in fragments:
        if not re.fullmatch(r"[^\W\d_]", cap["text"].strip()):
            continue
        box = cap["rect"]
        beside = [
            f for f in result
            if f is not cap
            and f["cell_idx"] == cap["cell_idx"]
            and cap["size"] >= f["size"] * 1.6
            and -2.0 <= f["rect"].x0 - box.x1 <= f["size"] * 0.8
            and box.y0 - f["size"] <= f["rect"].y0 < box.y1 - f["size"] * 0.5
            and f["text"][:1].isalpha()
        ]
        if beside:
            first = min(beside, key=lambda f: f["rect"].y0)
            first["text"] = cap["text"].strip() + first["text"]
            first["weights"] = [(cap["text"].strip(), first["bold"]), *first["weights"]]
            result = [f for f in result if f is not cap]
    return result


def _find_code_lines(fragments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Các dòng mã nguồn (cả khối viết bằng font đơn cách trong một tài liệu thường): giữ nguyên."""

    def _letters(items: list[dict[str, Any]]) -> int:
        return sum(len(frag["text"]) for frag in items)

    mono = [frag for frag in fragments if frag["cat"] == "mono"]
    if not mono or _letters(mono) > _letters(fragments) * 0.6:
        return []
    blocks: dict[Any, list[dict[str, Any]]] = {}
    for frag in fragments:
        region = frag.get("region_id")
        key = ("cell", frag["cell_idx"]) if frag["cell_idx"] is not None else (
            ("region", region) if region is not None else ("block", frag["block_idx"])
        )
        blocks.setdefault(key, []).append(frag)
    return [
        frag for block in blocks.values()
        if _letters([f for f in block if f["cat"] == "mono"]) >= _letters(block) * 0.7
        for frag in block if frag["cat"] == "mono"
    ]


def _join_rtl_rows(
    fragments: list[dict[str, Any]], walls: list[tuple[float, float, float]]
) -> list[dict[str, Any]]:
    """Nối các mảnh cùng dòng của chữ viết từ phải sang trái, mảnh bên phải đọc trước.

    `walls` là đường kẻ dọc và mép hình: chữ ở hai bên là hai phần riêng.
    """
    result: list[dict[str, Any]] = []
    for frag in sorted(fragments, key=lambda f: -f["rect"].x1):
        b = frag["rect"]
        for prev in result:
            a = prev["rect"]
            if (
                (prev["rtl"] or frag["rtl"])
                and prev["cell_idx"] is None
                and frag["cell_idx"] is None
                and prev.get("region_id") == frag.get("region_id")
                and (frag.get("region_id") is not None or prev["block_idx"] == frag["block_idx"])
                and min(a.y1, b.y1) - max(a.y0, b.y0) >= min(a.height, b.height) * 0.6
                and a.x0 - b.x1 <= frag["size"] * 3
                and not (
                    a.x0 - b.x1 > frag["size"] * 0.5
                    and _has_vertical_rule_between(b.x1, a.x0, b.y0, b.y1, walls)
                )
            ):
                prev["text"] = f"{prev['text'].strip()} {frag['text'].strip()}"
                prev["rect"] = a | b
                prev["rtl"] = True
                prev["weights"] = [*prev["weights"], *frag["weights"]]
                break
        else:
            result.append(dict(frag))
    return result


def _split_at_rules(
    spans: list[dict[str, Any]], v_lines: list[tuple[float, float, float]]
) -> list[list[dict[str, Any]]]:
    """Tách các mảnh nằm ở hai bên một đường kẻ dọc, giữ nguyên thứ tự đọc.

    Mép của vệt tô màu cũng là nét dọc nhưng nằm sát chữ, còn đường kẻ ô thì cách chữ một khoảng.
    """
    parts: list[list[dict[str, Any]]] = []
    for span in spans:
        if parts:
            a, b = parts[-1][-1]["bbox"], span["bbox"]
            left, right = min(a[2], b[2]), max(a[0], b[0])
        if not parts or (
            right - left > span["size"] * 0.5
            and _has_vertical_rule_between(left, right, span["bbox"][1], span["bbox"][3], v_lines)
        ):
            parts.append([])
        parts[-1].append(span)
    return [part for part in parts if any(span["text"].strip() for span in part)]


def _split_by_size(spans: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Tách chỗ cỡ chữ đổi hẳn giữa hai cụm từ, như `Form` nhỏ đứng cạnh `W-9` lớn."""

    def _letters(items: list[dict[str, Any]]) -> int:
        return sum(len(re.findall(r"[^\W_]", sp.get("text") or "")) for sp in items)

    if any(is_math_span(sp) for sp in spans):
        return [spans]
    # Ngoặc lớn ôm nhiều dòng (`}`) là nét vẽ, không thuộc về chữ hai bên
    text_size = max((float(sp.get("size") or 11.0) for sp in spans if _letters([sp])), default=0.0)
    for i, sp in enumerate(spans):
        if text_size and not _letters([sp]) and float(sp.get("size") or 11.0) > text_size * 1.5:
            rest = [_split_by_size(side) for side in (spans[:i], spans[i + 1 :]) if side]
            return [*(rest[0] if i else []), [sp], *(rest[-1] if i + 1 < len(spans) else [])]

    parts: list[list[dict[str, Any]]] = [[]]
    for sp in spans:
        last = parts[-1][-1] if parts[-1] else sp
        a, b = float(last.get("size") or 11.0), float(sp.get("size") or 11.0)
        if max(a, b) > min(a, b) * 1.5:
            parts.append([])
        parts[-1].append(sp)
    # Chữ cái lớn đầu đoạn và chỉ số nhỏ vẫn thuộc về dòng
    if len(parts) == 1 or any(_letters(part) < 2 for part in parts):
        return [spans]
    if len(parts) > 2 and abs(float(parts[0][0]["size"]) - float(parts[-1][-1]["size"])) <= 0.5:
        return [spans]  # Chú thích nhỏ xen giữa một dòng chữ
    small = min(parts, key=lambda part: float(part[0].get("size") or 11.0))
    return parts if re.search(r"[^\W\d_]{3}", "".join(sp["text"] for sp in small)) else [spans]


def _is_dots(span: dict[str, Any]) -> bool:
    return re.fullmatch(r"[\s.·․‥…_]+", span["text"]) is not None


def _split_line_into_column_fragments(
    ln: dict[str, Any],
    table_cells: list[Any],
    v_lines: list[tuple[float, float, float]],
    math_store: list[InlineMath],
) -> list[dict[str, Any]]:
    """Tách một dòng PDF thành các mảnh theo cột/ô để các cột của bảng không dính nhau."""
    import pymupdf

    raw_spans = [
        _without_outer_spaces(sp) for sp in (ln.get("spans") or []) if (sp.get("text") or "").strip()
    ]
    if not raw_spans:
        return []
    is_rtl = _is_rtl("".join(sp["text"] for sp in raw_spans))
    in_order = list(raw_spans)

    # Xếp từ trái sang phải theo x0
    raw_spans.sort(key=lambda s: float(s["bbox"][0]))

    has_leader = sum(len(sp["text"].replace(" ", "")) for sp in raw_spans if _is_dots(sp)) >= 3
    clusters: list[list[dict[str, Any]]] = []
    prev_rect: Any | None = None
    prev_cell: int | None = None
    prev_size: float = 11.0

    for sp in raw_spans:
        sp_rect = pymupdf.Rect(sp["bbox"])
        sp_cell = _find_containing_cell(sp_rect, table_cells)
        sp_size = float(sp.get("size") or 11.0)

        if clusters and prev_rect is not None:
            h_gap = sp_rect.x0 - prev_rect.x1
            # Khoảng cách bình thường giữa hai từ là ~0,25-0,35 * cỡ chữ (~3-4pt).
            # Khoảng trống >= max(0,85 * cỡ chữ, 8pt) nghĩa là sang cột khác hoặc có tab!
            gap_threshold = max(min(prev_size, sp_size) * 0.85, 8.0)
            split_here = (
                sp_cell != prev_cell
                or (_is_dots(sp) != _is_dots(clusters[-1][-1]) and has_leader and h_gap > sp_size * 0.1)
                or h_gap > gap_threshold
                or _has_vertical_rule_between(
                    prev_rect.x1, sp_rect.x0, sp_rect.y0, sp_rect.y1, v_lines
                )
            )
        else:
            split_here = True

        if split_here:
            clusters.append([sp])
        else:
            clusters[-1].append(sp)

        prev_rect = sp_rect if len(clusters[-1]) == 1 else (prev_rect | sp_rect)
        prev_cell = sp_cell
        prev_size = sp_size

    if is_rtl and prev_cell is None:
        # Chữ viết từ phải sang trái: giữ thứ tự đọc của file, không xếp theo vị trí
        clusters = _split_at_rules(in_order, v_lines)
    else:
        clusters = [part for cluster in clusters for part in _split_by_size(cluster)]

    fragments: list[dict[str, Any]] = []
    for cl in clusters:
        f_rect = pymupdf.Rect(cl[0]["bbox"])
        pieces: list[str] = []
        math_pieces: list[tuple[str, dict[str, Any]]] = []
        best_w = -1
        dom_style = (11.0, False, False, "sans", 0)
        # Ngoặc lớn ôm nhiều dòng không cho biết cỡ của chữ
        sizes = [float(sp.get("size") or 11.0) for sp in cl if re.search(r"\w", sp.get("text") or "")]
        full_size = max(sizes or [float(sp.get("size") or 11.0) for sp in cl]) * 0.82

        for idx, sp in enumerate(cl):
            sr = pymupdf.Rect(sp["bbox"])
            if idx > 0:
                prev_sr = pymupdf.Rect(cl[idx - 1]["bbox"])
                # Thêm khoảng trắng nếu hai span cách nhau một chút mà cả hai đều không có dấu cách
                if (
                    (sr.x0 - prev_sr.x1) > float(sp.get("size") or 11.0) * 0.16
                    and pieces
                    and not pieces[-1].endswith(" ")
                    and not (sp.get("text") or "").startswith(" ")
                ):
                    prev_last = pieces[-1][-1]
                    curr_first = (sp.get("text") or " ")[0]
                    if not (_CJK_CHAR_RE.search(prev_last) and _CJK_CHAR_RE.search(curr_first)):
                        pieces.append(" ")
                        math_pieces.append((" ", cl[idx - 1]))
            f_rect |= sr
            txt = sp.get("text") or ""
            pieces.append(txt)
            math_pieces.append((txt, sp))
            # Chỉ số dưới dài không được quyết định kiểu chữ của cả dòng
            w = len(txt.strip()) if float(sp.get("size") or 11.0) >= full_size else 0
            if w > best_w:
                best_w = w
                dom_style = _span_style(sp)

        joined = tokenize_spans(math_pieces, math_store).strip()
        if not joined:
            continue

        cell_idx = _find_containing_cell(f_rect, table_cells)
        # Dấu căn và dấu tổng cao hơn dòng: chỉ các từ mới cho biết dòng nằm ở đâu
        words = [
            sp for sp in cl
            if float(sp.get("size") or 11.0) >= full_size and not is_math_span(sp)
        ]
        if words and len(words) < len(cl):
            f_rect.y0 = min(sp["bbox"][1] for sp in words)
            f_rect.y1 = max(sp["bbox"][3] for sp in words)
        fragments.append(
            {
                "rect": f_rect,
                "math_only": not words,
                "rtl": is_rtl,
                "text": joined,
                "size": dom_style[0],
                "bold": dom_style[1],
                "italic": dom_style[2],
                "cat": dom_style[3],
                "color": dom_style[4],
                "cell_idx": cell_idx,
                "weights": [
                    (txt, not is_math_span(sp) and _span_style(sp)[1]) for txt, sp in math_pieces
                ],
            }
        )

    return fragments


_NUMBERED_HEADING_RE = re.compile(r"^\s*\d+(?:\.\d+)+\s*[^\W\d_]{2}")


_SECTION_NUMBER_RE = re.compile(r"^\s*\d{1,2}\s+[^\W\d_]{2}")


_SENTENCE_ENDS = (".", "!", "?", ":", "。", "！", "？", "：")


_SENTENCE_CLOSED_RE = re.compile(r"[.!?:。！？：][\"'”’」』)）\]]*\s*$")


_LIST_START_RE = re.compile(r"^\s*[\[［(（]\s*\w{1,3}\s*[\]］)）]")


_CAPTION_LABEL_RE = re.compile(
    r"^(?:表|図|图|圖|표|그림|Table|Figure|Fig\.?)\s*(?:\d+|[A-Z])\s*[.:．：]?$", re.IGNORECASE
)


def _join_fractions(
    fragments: list[dict[str, Any]], rules: list[Any], math_store: list[InlineMath]
) -> list[dict[str, Any]]:
    """Gộp tử số và mẫu số quanh gạch phân số ngắn thành một công thức `a/b`."""
    result = list(fragments)
    for bar in rules:
        inside = [
            f for f in result
            if f["cell_idx"] is None
            and f["rect"].x0 >= bar.x0 - 2.0
            and f["rect"].x1 <= bar.x1 + 2.0
            and f["rect"].y1 > bar.y0 - 6.0
            and f["rect"].y0 < bar.y1 + 6.0
        ]
        above = [f for f in inside if (f["rect"].y0 + f["rect"].y1) / 2 < bar.y0]
        below = [f for f in inside if (f["rect"].y0 + f["rect"].y1) / 2 > bar.y1]
        if len(above) != 1 or len(below) != 1:
            continue
        top, bottom = above[0], below[0]
        # Tử và mẫu nằm giữa gạch; hai hàng của một bảng thì canh theo lề trái
        centre = (bar.x0 + bar.x1) / 2
        if any(abs((f["rect"].x0 + f["rect"].x1) / 2 - centre) > 3.0 for f in (top, bottom)):
            continue
        if all(re.search(r"[^\W\d_]{4}", f["text"]) for f in (top, bottom)):
            continue  # Đường kẻ giữa hai dòng chữ
        merged = {
            **bottom,
            "text": fraction(top["text"], bottom["text"], math_store),
            "rect": top["rect"] | bottom["rect"] | bar,
            "math_only": True,
            "weights": [],
        }
        result = [merged if f is bottom else f for f in result if f is not top]
    return result


def _set_leaders_apart(
    fragments: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[tuple[Any, Any]]]:
    """Tách hàng chấm dẫn và số trang của mục lục ra khỏi phần cần dịch.

    Trả về các mảnh còn lại và các cặp `(khung hàng chấm, khung số trang)`.
    """
    dots = [f for f in fragments if re.fullmatch(r"[\s.·․‥…_]+", f["text"])]
    leaders: list[list[dict[str, Any]]] = []
    for frag in sorted(dots, key=lambda f: f["rect"].x0):
        row = next(
            (
                r for r in leaders
                if r[-1]["cell_idx"] == frag["cell_idx"]
                and abs(r[-1]["rect"].y1 - frag["rect"].y1) <= 1.5
                and -1.0 <= frag["rect"].x0 - r[-1]["rect"].x1 <= frag["size"] * 1.6
            ),
            None,
        )
        if row is None:
            leaders.append([frag])
        else:
            row.append(frag)
    taken: set[int] = set()
    pairs: list[tuple[Any, Any]] = []
    for row in leaders:
        if sum(len(re.sub(r"\s", "", f["text"])) for f in row) < 3:
            continue
        box = type(row[0]["rect"])(row[0]["rect"])
        for frag in row[1:]:
            box |= frag["rect"]
        number = next(
            (
                f for f in fragments
                if re.fullmatch(r"[\divxlcIVXLC–-]{1,7}|\d{1,3}[a-z]?\.?", f["text"].strip())
                and -1.0 <= f["rect"].x0 - box.x1 <= f["size"] * 3
                and abs(f["rect"].y1 - box.y1) <= 3.0
            ),
            None,
        )
        if number is None and row[0]["cell_idx"] is not None:
            continue  # Hàng chấm trong ô bảng mà không có số theo sau là chỗ để điền
        taken.update(id(f) for f in row)
        if number is not None:
            taken.add(id(number))
            pairs.append((box, type(box)(number["rect"])))
        else:
            pairs.append((box, None))
    rest = [f for f in fragments if id(f) not in taken]
    for frag in rest:
        # Tên mục kết thúc ở hàng chấm dẫn, dòng bên dưới là mục khác
        frag["ends_entry"] = any(
            -2.0 <= dots.x0 - frag["rect"].x1 <= frag["size"] * 3 and abs(dots.y1 - frag["rect"].y1) <= 3.0
            for dots, _ in pairs
        )
    return rest, pairs


def _join_heading_numbers(fragments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Nối số mục với tiêu đề đứng sau nó (`2   Literature Review`), để hai phần không lệch nhau."""
    result = list(fragments)
    for number in fragments:
        text, a = number["text"].strip(), number["rect"]
        if number["cell_idx"] is not None or not re.fullmatch(r"\d{1,2}(?:\.\d{1,2}){0,3}\.?", text):
            continue
        size = number["size"]
        same_row = [
            f for f in result
            if f is not number and min(a.y1, f["rect"].y1) - max(a.y0, f["rect"].y0) > a.height * 0.5
        ]
        after = [f for f in same_row if 0 <= f["rect"].x0 - a.x1 <= size * 2.5]
        # Cột số thứ tự của bảng: ngay trên hoặc dưới cũng là một con số
        in_column = any(
            f is not number
            and re.fullmatch(r"[\d.]+", f["text"].strip())
            and abs(f["rect"].x0 - a.x0) <= size
            and abs(f["rect"].y0 - a.y0) <= size * 1.8
            for f in fragments
        )
        if len(after) != 1 or in_column:
            continue
        title = after[0]
        if (
            title["cell_idx"] is not None
            or not (title["bold"] and number["bold"])
            or abs(title["size"] - size) > size * 0.15
            or len(re.findall(r"[^\W\d_]", title["text"])) < 2
        ):
            continue
        joined = dict(title)
        joined["text"] = f"{text} {title['text'].lstrip()}"
        joined["weights"] = [*number.get("weights", []), *title.get("weights", [])]
        joined["rect"] = type(a)(a.x0, title["rect"].y0, title["rect"].x1, title["rect"].y1)
        result = [joined if f is title else f for f in result if f is not number]
    return result


def _join_justified_rows(fragments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Nối dòng căn đều bị kéo giãn mạnh: các từ rời nhau nhưng khoảng cách đều bằng nhau."""
    rows: list[list[dict[str, Any]]] = []
    for frag in sorted(fragments, key=lambda f: f["rect"].x0):
        rect = frag["rect"]
        row = next(
            (
                r for r in rows
                if frag["cell_idx"] is None
                and r[-1]["cell_idx"] is None
                and not frag["rtl"]
                and r[-1].get("region_id") == frag.get("region_id")
                and abs(r[-1]["rect"].y1 - rect.y1) <= 1.5
                and 0 < rect.x0 - r[-1]["rect"].x1 <= frag["size"] * 3
                and (len(r) < 2 or abs((rect.x0 - r[-1]["rect"].x1) - (r[1]["rect"].x0 - r[0]["rect"].x1)) <= 1.0)
            ),
            None,
        )
        if row is None:
            rows.append([frag])
        else:
            row.append(frag)

    result: list[dict[str, Any]] = []
    for row in rows:
        # Hàng của bảng: có cột thẳng hàng với dòng khác, hoặc có số liệu
        inner = [frag["rect"].x0 for frag in row[1:]]
        aligned = sum(
            any(
                abs(other["rect"].x0 - x) <= 1.0 and abs(other["rect"].y1 - row[0]["rect"].y1) > 3.0
                for other in fragments
            )
            for x in inner
        )
        if len(row) < 4 or aligned * 2 > len(inner) or any(_is_figure_cell(f["text"]) for f in row):
            result.extend(row)
            continue
        whole = dict(max(row, key=lambda f: len(f["text"])))
        whole["text"] = _join_lines_smart([frag["text"] for frag in row])
        whole["weights"] = [weight for frag in row for weight in frag.get("weights", [])]
        whole["math_only"] = all(frag.get("math_only") for frag in row)
        rect = type(row[0]["rect"])(row[0]["rect"])
        for frag in row[1:]:
            rect |= frag["rect"]
        whole["rect"] = rect
        result.append(whole)
    return result


def _join_inline_fragments(
    fragments: list[dict[str, Any]], dividers: Sequence[tuple[float, float, float]] = ()
) -> list[dict[str, Any]]:
    """Nối lại các mảnh của cùng một dòng bị khoảng trắng rộng tách ra (căn đều, mã trong câu).

    Chỉ áp dụng trong đoạn văn: vùng bố cục có ít nhất ba dòng.
    """
    rows_by_region: dict[int, set[int]] = {}
    for frag in fragments:
        if frag["cell_idx"] is None and frag.get("region_id") is not None:
            rows_by_region.setdefault(frag["region_id"], set()).add(round(frag["rect"].y1 / 6))

    result: list[dict[str, Any]] = []
    for frag in sorted(fragments, key=lambda f: f["rect"].x0):
        region = frag.get("region_id")
        target = None
        if frag["cell_idx"] is None:
            in_text = len(rows_by_region.get(region, ())) >= 3
            letter = len(frag["text"].strip()) == 1 and _CJK_CHAR_RE.match(frag["text"].strip())
            for prev in result:
                a, b = prev["rect"], frag["rect"]
                size = max(prev["size"], frag["size"])
                # Chỉ số dưới nằm dưới chỉ số trên làm phần sau của dòng chồng lên phần đầu
                # Tiêu đề liền dòng: dòng tiếp theo bắt đầu ngay dưới tiêu đề và chạy qua bên dưới mảnh này
                run_in = b.width >= size * 12 and (
                    prev["bold"] and not frag["bold"] and 0 <= b.x0 - a.x1 <= size * 1.6
                    and not any(
                        f is not frag and abs(f["rect"].x0 - b.x0) <= 1.5 for f in fragments
                    )
                ) or b.width >= size * 12 and any(
                    f["cell_idx"] is None
                    and f.get("region_id") == region
                    and abs(f["rect"].x0 - a.x0) <= 3.0
                    and f["rect"].x1 > b.x0 + size * 3
                    and size * 0.5 < f["rect"].y0 - a.y0 < size * 1.6
                    for f in fragments
                )
                # Khoảng trắng rộng giữa hai câu của dòng đầu đoạn: dòng dưới chạy liền qua chỗ đó
                run_in = run_in or (
                    -2.0 <= b.x0 - a.x1 <= size * 1.6
                    and not any(f is not frag and abs(f["rect"].x0 - b.x0) <= 1.5 for f in fragments)
                    and any(
                        f["cell_idx"] is None
                        and len(f["text"]) >= 20
                        and a.x0 - 30.0 <= f["rect"].x0 <= a.x0 + 3.0
                        and f["rect"].x1 >= b.x1 - 2.5
                        and size * 0.5 < f["rect"].y0 - a.y0 < size * 1.6
                        for f in fragments
                    )
                )
                # Tiêu đề viết giãn từng chữ: `结    论`
                spread = letter and region is not None and _CJK_CHAR_RE.fullmatch(prev["text"][-1:])
                spread = spread and len(prev["text"]) <= 4
                reach = 2.4 if MATH_TOKEN_RE.match(frag["text"]) else 1.6
                stacked = -size * reach <= b.x0 - a.x1 < -1.0 and b.x1 > a.x1 and a.x0 < b.x0
                if (
                    prev["cell_idx"] is None
                    and prev.get("region_id") == region
                    and min(a.y1, b.y1) - max(a.y0, b.y0) >= min(a.height, b.height) * 0.6
                    and (stacked or ((in_text or run_in or spread) and -2.0 <= b.x0 - a.x1 <= size * 3))
                    and not _has_vertical_rule_between(a.x1, b.x0, b.y0, b.y1, dividers)
                    and (
                        size <= min(prev["size"], frag["size"]) * 1.5
                        or any(re.search(r"\w", f["text"]) is None for f in (prev, frag)) is False
                    )
                ):
                    target = prev
                    break
        if target is None:
            result.append(dict(frag))
            continue
        if len(frag["text"]) > len(target["text"]):
            for key in ("size", "bold", "italic", "cat", "color"):
                target[key] = frag[key]
        target["text"] = (
            target["text"] + frag["text"]
            if frag["rect"].x0 < target["rect"].x1 - 1.0
            else _join_lines_smart([target["text"], frag["text"]])
        )
        target["weights"] = [*target.get("weights", []), *frag.get("weights", [])]
        rect = target["rect"] | frag["rect"]
        if target.get("math_only") != frag.get("math_only"):
            line = frag["rect"] if target.get("math_only") else target["rect"]
            rect.y0, rect.y1 = line.y0, line.y1
            target["math_only"] = False
        target["rect"] = rect
    result.sort(key=lambda f: (f["rect"].y0, f["rect"].x0))
    return result


def _attach_caption_labels(fragments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Nối nhãn `表 2` đứng riêng với chú thích bên cạnh, để hai phần không đè nhau."""
    result = list(fragments)
    for label in fragments:
        if label["cell_idx"] is not None or not _CAPTION_LABEL_RE.match(label["text"].strip()):
            continue
        box = label["rect"]
        for other in result:
            rect = other["rect"]
            if (
                other is not label
                and other["cell_idx"] is None
                and -1.0 <= rect.x0 - box.x1 <= label["size"] * 3
                and min(rect.y1, box.y1) - max(rect.y0, box.y0) >= box.height * 0.5
            ):
                other["text"] = f"{label['text'].strip()} {other['text'].lstrip()}"
                other["rect"] = rect | box
                other["weights"] = [*label.get("weights", []), *other.get("weights", [])]
                result = [f for f in result if f is not label]
                break
    return result


def _mark_first_line_indents(frags: list[dict[str, Any]]) -> None:
    """Ghi `margin` (lề trái của đoạn) cho những dòng đầu đoạn thụt vào so với lề đó."""
    styles: list[tuple[float, float, float]] = []
    for frag in frags:
        rect, size = frag["rect"], frag["size"]
        below = [
            other for other in frags
            if other is not frag
            and rect.y0 + rect.height * 0.5 < other["rect"].y0 < rect.y1 + size * 0.9
            and min(rect.x1, other["rect"].x1) - max(rect.x0, other["rect"].x0) > 2.0
            and abs(other["size"] - size) <= 0.6
        ]
        if not below:
            continue
        nxt = min(below, key=lambda other: (round(other["rect"].y0), other["rect"].x0))
        margin = nxt["rect"].x0
        step = rect.x0 - margin
        # Dòng đầu phải chạy hết cột; chữ căn giữa thì hụt cả hai bên
        if not size * 0.8 <= step <= size * 4.5 or nxt["rect"].x1 - rect.x1 > step * 0.5:
            continue
        # Dòng dưới mở một mục mới thì dòng này là phần thụt vào của mục trước
        if _BULLET_START_RE.match(nxt["text"]) or _LIST_START_RE.match(nxt["text"]):
            continue
        if sum(abs(other["rect"].x0 - margin) <= 1.5 for other in frags) < 2:
            continue
        frag["margin"] = margin
        styles.append((rect.x0, margin, size))

    # Đoạn chỉ có một dòng: thụt đúng bằng các đoạn khác trên trang
    for frag in frags:
        if "margin" in frag or _BULLET_START_RE.match(frag["text"]) or _LIST_START_RE.match(frag["text"]):
            continue
        for x0, margin, size in styles:
            if abs(frag["rect"].x0 - x0) <= 1.0 and abs(frag["size"] - size) <= 0.6:
                frag["margin"] = margin
                break


def _first_line_indent(lines: list[dict[str, Any]]) -> float:
    first = lines[0]
    if len(lines) > 1 and (
        _BULLET_START_RE.match(first["text"]) or _LIST_START_RE.match(first["text"])
    ):
        lefts = [line["rect"].x0 for line in lines[1:]]
        hang = min(lefts) - first["rect"].x0
        if max(lefts) - min(lefts) <= 3.0 and 3.0 < hang <= first["size"] * 4.5:
            return -float(hang)
    margin = first.get("margin")
    if margin is None or any(abs(line["rect"].x0 - margin) > 3.0 for line in lines[1:]):
        return 0.0
    return float(first["rect"].x0 - margin)


def _is_figure_cell(text: str) -> bool:
    """True với giá trị trong bảng như `28.4`, `2.3 · 10^19` hoặc `—`, không phải từ ngữ."""
    bare = MATH_TOKEN_RE.sub("0", text).strip()
    return bool(re.search(r"\d", bare)) and len(bare) <= 24 and not re.search(r"[^\W\d_]{2}", bare)
