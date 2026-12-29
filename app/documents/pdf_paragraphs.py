"""Quyết định các dòng nào thuộc cùng một đoạn, một hàng bảng hay một tiêu đề."""

from __future__ import annotations

import re
from typing import (
    Any,
)

from app.documents.inline_math import (
    MATH_TOKEN_RE,
    InlineMath,
    restore,
)
from app.documents.pdf_fonts import (
    _CJK_CHAR_RE,
)
from app.documents.pdf_lines import (
    _BULLET_START_RE,
    _EMAIL_OR_URL_RE,
    _FOOTNOTE_START_RE,
    _NUMBERED_HEADING_RE,
    _SECTION_NUMBER_RE,
    _SENTENCE_CLOSED_RE,
    _SENTENCE_ENDS,
    _is_figure_cell,
)
from app.documents.pdf_tables import (
    _has_horizontal_rule_between,
)
from app.pipeline.academic import (
    _ABSTRACT_HEADING_RE,
)


def _starts_footnote(text: str, previous: str, math_store: list[InlineMath]) -> bool:
    """True khi dòng mở đầu bằng ký hiệu chú thích (`†Work...`, `²See...`) nên là một mục mới."""
    marked = _FOOTNOTE_START_RE.match(restore(text, math_store, markup=False))
    if marked is None:
        return False
    # Số nhỏ đầu dòng có thể là chú thích của từ cuối dòng trước, nên câu trước phải đã kết thúc
    return not marked.group(1).isdigit() or (
        MATH_TOKEN_RE.match(text) is not None
        and previous.rstrip().endswith((".", "!", "?", "。", "！", "？"))
    )


def _is_next_footnote(
    lines: list[dict[str, Any]], nxt: dict[str, Any], math_store: list[InlineMath]
) -> bool:
    """Đoạn đang mở là chú thích số 3 và dòng này mở đầu bằng số 4, cùng nhỏ và nằm cao."""

    def _number(line: dict[str, Any]) -> int | None:
        if not MATH_TOKEN_RE.match(line["text"]):
            return None
        marked = _FOOTNOTE_START_RE.match(restore(line["text"], math_store, markup=False))
        return int(marked.group(1)) if marked and marked.group(1).isdigit() else None

    first, second = _number(lines[0]), _number(nxt)
    return first is not None and second == first + 1


def _starts_numbered_heading(group_lines: list[dict[str, Any]], nxt: dict[str, Any]) -> bool:
    """`nxt` là tiêu đề có số mục (`3.3 ...`) nằm sát ngay dưới đoạn văn, không có khoảng trống."""
    text, before = nxt["text"], group_lines[-1]["text"].rstrip()
    stands_out = bool(nxt["bold"]) and not group_lines[-1]["bold"]
    if not (_NUMBERED_HEADING_RE.match(text) or (stands_out and _SECTION_NUMBER_RE.match(text))):
        return False
    if stands_out:
        return True
    # Câu văn cũng có thể xuống dòng ngay trước một con số: "trong mục / 3.2 ..."
    right = max(line["rect"].x1 for line in group_lines)
    return before.endswith(_SENTENCE_ENDS) and nxt["rect"].x1 < right - nxt["size"] * 2


def _ends_numbered_heading(group_lines: list[dict[str, Any]], nxt: dict[str, Any]) -> bool:
    """Tiêu đề có số mục đã hết: dòng của nó ngắn hơn hẳn dòng bên dưới."""
    head = group_lines[-1]
    return (
        len(group_lines) == 1
        and bool(_NUMBERED_HEADING_RE.match(head["text"]))
        and head["rect"].x1 < nxt["rect"].x1 - nxt["size"] * 3
    )


def _underlines_part_of(line: tuple[float, float, float], text: Any, whole: bool) -> bool:
    """Đường kẻ nằm sát dưới chữ và không dài hơn chữ. `whole`: gạch hết cả dòng cũng tính."""
    y, x0, x1 = line
    return (
        text.y0 + text.height * 0.7 < y <= text.y1 + 1.0
        and text.x0 - 1.5 <= x0
        and x1 <= text.x1 + 1.5
        and (whole or x1 - x0 < text.width * 0.95)
    )


def _join_blocks_of_one_line(frags: list[dict[str, Any]]) -> None:
    """Nhiều PDF ghi mỗi dòng của đoạn văn thành một khối riêng: đưa các dòng nối tiếp về một khối.

    Dòng trên phải chạy hết bề ngang và dòng dưới bắt đầu ở lề trái, nên hàng của bảng không bị dính.
    """
    loose = [f for f in frags if f.get("region_id") is None]
    loose.sort(key=lambda f: f["rect"].y0)
    in_contents = sum(bool(f.get("ends_entry")) for f in loose) >= 3
    for i, upper in enumerate(loose):
        a, size = upper["rect"], upper["size"]
        if a.width < size * 14 or not re.search(r"[^\W\d_]{2}", upper["text"]):
            continue
        # Các câu ngắn viết mỗi câu một dòng không phải là một đoạn
        if a.width < size * 20 and _SENTENCE_CLOSED_RE.search(upper["text"]):
            continue
        for lower in loose[i + 1 :]:
            b = lower["rect"]
            if b.y0 - a.y1 > a.height * 0.85:
                break
            if b.y0 <= a.y0 + a.height * 0.5 or min(a.x1, b.x1) - max(a.x0, b.x0) <= 2.0:
                continue
            # Chỉ dòng ngay bên dưới mới có thể là dòng nối tiếp
            goes_on = b.x1 <= a.x1 + 1.5 and -1.5 <= a.x0 - b.x0 <= size * 2.5
            # Tên mục dài trong mục lục: dòng sau thụt vào so với dòng đầu
            hangs = in_contents and size * 0.6 <= b.x0 - a.x0 <= size * 2.4
            if abs(size - lower["size"]) <= 0.5 and (goes_on or hangs) and not upper.get("ends_entry"):
                lower["hangs"] = hangs
                lower["follows"] = id(upper)
                old, new = lower["block_idx"], upper["block_idx"]
                for frag in loose:
                    if frag["block_idx"] == old:
                        frag["block_idx"] = new
            break


def _join_centred_titles(frags: list[dict[str, Any]]) -> None:
    """Tên bài căn giữa bị xuống dòng, mỗi dòng nằm trong một khối riêng của PDF: gộp làm một.

    Chỉ gộp khi cùng cỡ, cùng độ đậm, chữ lớn hơn chữ thường của trang và dòng trên dài hơn hẳn.
    """
    loose = sorted((f for f in frags if f.get("region_id") is None), key=lambda f: f["rect"].y0)
    sizes = sorted(f["size"] for f in frags for _ in range(len(f["text"]) // 10 + 1))
    if not sizes:
        return
    body = sizes[len(sizes) // 2]
    for i, upper in enumerate(loose):
        a, size = upper["rect"], upper["size"]
        if size < body * 1.15 or a.width < size * 14 or _SENTENCE_CLOSED_RE.search(upper["text"]):
            continue
        lower = next((f for f in loose[i + 1 :] if f["rect"].y0 > a.y0 + a.height * 0.5), None)
        if lower is None or lower["block_idx"] == upper["block_idx"]:
            continue
        b = lower["rect"]
        if (
            b.y0 - a.y1 <= a.height * 0.45
            and abs((a.x0 + a.x1) - (b.x0 + b.x1)) <= 4.0
            and a.width - b.width >= size * 2
            and abs(size - lower["size"]) <= 0.2
            and bool(upper["bold"]) == bool(lower["bold"])
        ):
            lower["follows"] = id(upper)
            old = lower["block_idx"]
            for frag in loose:
                if frag["block_idx"] == old:
                    frag["block_idx"] = upper["block_idx"]


def _line_below(line: dict[str, Any], frags: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Dòng ngắn nằm sát dưới và cùng trục giữa với `line`."""
    a, size = line["rect"], line["size"]
    below = [
        f for f in frags
        if a.y0 + a.height * 0.5 < f["rect"].y0 <= a.y1 + size
        and abs((f["rect"].x0 + f["rect"].x1) - (a.x0 + a.x1)) <= 7.0  # Dấu chú thích sau tên làm lệch trục
        and abs(f["size"] - size) <= 2.5
    ]
    return min(below, key=lambda f: f["rect"].y0, default=None)


def _mark_author_lines(frags: list[dict[str, Any]]) -> None:
    """Khối tác giả của bài báo: tên, cơ quan và email mỗi thứ giữ một dòng riêng.

    Nhận ra nhờ email ở cuối khối, hoặc nhờ nhiều khối đứng cạnh nhau phía trên phần tóm tắt.
    """
    abstract = min(
        (f["rect"].y0 for f in frags if _ABSTRACT_HEADING_RE.match(f["text"].strip())), default=0.0
    )
    short = [f for f in frags if f["rect"].width < f["size"] * 24]
    lower_ids = {id(b) for f in short if (b := _line_below(f, short)) is not None}
    stacks: list[list[dict[str, Any]]] = []
    for top in short:
        if id(top) in lower_ids:
            continue
        stack = [top]
        while len(stack) < 8 and (below := _line_below(stack[-1], short)) is not None:
            stack.append(below)
        if len(stack) > 1:
            stacks.append(stack)
    for stack in stacks:
        top = stack[0]["rect"]
        beside = any(
            other is not stack and abs(other[0]["rect"].y0 - top.y0) <= 3.0 for other in stacks
        )
        has_email = any("@" in line["text"] for line in stack[1:])
        if not has_email and not (beside and stack[-1]["rect"].y1 < abstract):
            continue
        for upper, lower in zip(stack, stack[1:]):
            unfinished = re.search(r"(?:[,&、，]|\b(?:and|of|for|the|in))\s*$", upper["text"]) is not None
            # Tên cơ quan dài được xuống dòng khi dòng trên đã đầy; dòng trên còn ngắn là một ý riêng
            short = upper is stack[0] or upper["rect"].width < lower["rect"].width * 0.7
            if short and not unfinished:
                lower["own_line"] = True
            else:
                # Phần xuống dòng của tên cơ quan, dù model bố cục đặt nó ở vùng khác
                for key in ("region_id", "region_rect", "block_idx"):
                    lower[key] = upper.get(key)
        # Tên và cơ quan dài bằng nhau thì trùng cả mép trái, nhưng cả khối vẫn căn giữa
        lefts = [line["rect"].x0 for line in stack]
        for line in stack:
            line["centred"] = max(lefts) - min(lefts) > 4.0


def _starts_labelled_paragraph(group_lines: list[dict[str, Any]], nxt: dict[str, Any]) -> bool:
    """`**Lemma 10.3.** Let ...` ở lề trái, ngay dưới một đoạn không có chữ đậm nào, là đoạn mới."""
    label = ""
    for text, heavy in nxt.get("weights") or []:
        if text.strip() and not heavy:
            break
        label += text
    else:
        return False
    return (
        re.search(r"[^\W\d_]{3}.*[.:。：]\s*$", label) is not None
        and abs(nxt["rect"].x0 - group_lines[0]["rect"].x0) <= 3.0
        and not any(
            heavy and re.search(r"\w", text) for line in group_lines for text, heavy in line.get("weights") or []
        )
    )


def _can_merge_vertical_fragments(
    group_lines: list[dict[str, Any]],
    nxt: dict[str, Any],
    h_lines: list[tuple[float, float, float]],
    math_store: list[InlineMath],
) -> bool:
    """Chỉ trả về True khi `nxt` là dòng tiếp theo của cùng đoạn văn hoặc cùng ô."""
    prev = group_lines[-1]
    r_prev = prev["rect"]
    r_nxt = nxt["rect"]

    # 1. Phải cùng một ô bảng (hoặc cùng nằm ngoài bảng)
    if prev["cell_idx"] != nxt["cell_idx"]:
        return False

    # 1b. Khi có vùng của `PP-DocLayout`, KHÔNG BAO GIỜ gộp qua hai khối khác nhau!
    prev_reg = prev.get("region_id")
    nxt_reg = nxt.get("region_id")
    if prev_reg != nxt_reg and (prev_reg is not None or nxt_reg is not None):
        return False
    same_paddle_region = prev_reg is not None and prev_reg == nxt_reg

    if prev.get("ends_entry") or nxt.get("own_line"):
        return False

    # 2. Phải nằm hẳn dưới dòng trước (KHÔNG gộp hai cột cạnh nhau trên cùng hàng!)
    if r_nxt.y0 < r_prev.y0 + r_prev.height * 0.5:
        return False

    line_h = max(6.0, r_prev.height)
    v_gap = r_nxt.y0 - r_prev.y1
    if prev["cell_idx"] is not None:
        max_v_gap = line_h * 0.65
    elif same_paddle_region or nxt.get("follows") == id(prev):
        max_v_gap = line_h * 0.85
    else:
        max_v_gap = line_h * 0.48
    # Khung của font có khi cao gấp rưỡi chữ, nên hai dòng liền nhau vẫn lấn khung nhau
    next_row = r_nxt.y1 - r_prev.y1 >= nxt["size"] * 0.85
    if v_gap > max_v_gap or (v_gap < -line_h * 0.35 and not next_row):
        return False

    # 3. Không gộp qua đường kẻ ngang (gạch chân một phần của dòng, như liên kết, thì không tính)
    if prev["cell_idx"] is None:
        h_lines = [line for line in h_lines if not _underlines_part_of(line, r_prev, same_paddle_region)]
    if _has_horizontal_rule_between(
        r_prev.y1,
        r_nxt.y0,
        min(r_prev.x0, r_nxt.x0),
        max(r_prev.x1, r_nxt.x1),
        h_lines,
    ):
        return False

    # 4. Kiểm tra cỡ chữ và dấu đầu dòng
    if abs(nxt["size"] - prev["size"]) > 1.4:
        return False
    if _BULLET_START_RE.match(nxt["text"]) or nxt.get("boxed"):
        return False
    if _starts_footnote(nxt["text"], prev["text"], math_store):
        return False
    if _is_next_footnote(group_lines, nxt, math_store):
        return False
    if _EMAIL_OR_URL_RE.match(nxt["text"]) or _EMAIL_OR_URL_RE.match(prev["text"]):
        # Địa chỉ đứng riêng một dòng, trừ khi nó bị xuống dòng giữa một câu dài
        if max(r_prev.width, r_nxt.width) < nxt["size"] * 18:
            return False
    if prev["cell_idx"] is None and bool(prev["bold"]) != bool(nxt["bold"]):
        # Tên in đậm và dòng cơ quan bên dưới, tiêu đề ngắn và đoạn văn bên dưới
        same_weight = all(
            len({heavy for text, heavy in line.get("weights", []) if re.search(r"\w", text)}) <= 1
            for line in (prev, nxt)
        )
        short = max(r_prev.width, r_nxt.width) < nxt["size"] * 18
        if same_weight and (short or (prev["bold"] and r_prev.x1 < r_nxt.x1 - nxt["size"] * 3)):
            return False
    if prev["cell_idx"] is None and _starts_labelled_paragraph(group_lines, nxt):
        return False
    if "margin" in nxt and _SENTENCE_CLOSED_RE.search(prev["text"]):
        return False
    if _starts_numbered_heading(group_lines, nxt) or _ends_numbered_heading(group_lines, nxt):
        return False

    # 5. Kiểm tra căn cột: phải cùng cạnh trái (cho phép thụt đầu dòng trong cùng khung Paddle) HOẶC cùng trục giữa
    first_rect = group_lines[0]["rect"]
    left_tol = 28.0 if same_paddle_region else 14.0
    after_indent = len(group_lines) == 1 and abs(prev.get("margin", -99.0) - r_nxt.x0) <= 3.0
    # Tiêu đề có số mục xuống dòng: dòng sau thụt vào ngang với chữ đầu của tiêu đề
    hanging = (
        len(group_lines) == 1
        and bool(prev["bold"]) == bool(nxt["bold"])
        and (
            (prev["bold"] and _BULLET_START_RE.match(prev["text"]) is not None)
            or nxt.get("ends_entry", False)
            or nxt.get("hangs", False)
        )
        and 0 < r_nxt.x0 - r_prev.x0 <= nxt["size"] * 2.4
    )
    same_left = (
        after_indent
        or hanging
        or (prev.get("rtl") and nxt.get("rtl") and abs(r_nxt.x1 - r_prev.x1) <= left_tol)
        or (prev["cell_idx"] is None and abs(r_nxt.x1 - r_prev.x1) <= 1.5)
        or abs(r_nxt.x0 - r_prev.x0) <= left_tol
        or abs(r_nxt.x0 - first_rect.x0) <= left_tol
    )
    prev_cx = (r_prev.x0 + r_prev.x1) * 0.5
    nxt_cx = (r_nxt.x0 + r_nxt.x1) * 0.5
    same_center = abs(nxt_cx - prev_cx) <= 10.0

    # Phải chồng nhau theo chiều ngang để các cột cạnh nhau không bị nối chéo
    h_overlap = min(r_prev.x1, r_nxt.x1) - max(r_prev.x0, r_nxt.x0)
    if h_overlap <= 2.0 and prev["cell_idx"] is None:
        return False

    if not (same_left or same_center):
        return False

    ends_sentence = prev["text"].rstrip().endswith((".", "!", "?", ":", "。", "！", "？"))
    return (
        same_paddle_region
        or after_indent
        or hanging
        or abs(r_nxt.x0 - r_prev.x0) <= 16.0
        or not ends_sentence
    )


def _has_figure_beside(line: dict[str, Any], frags: list[dict[str, Any]]) -> bool:
    """Trên cùng hàng với `line` có một số liệu đứng riêng, như `8.30` hay `9.46±0.11`."""
    middle = line["rect"].y0 + line["rect"].y1

    def _number(text: str) -> str:
        # Phần thập phân có khi viết bằng font toán: `8{{m1}}` là `8.30`
        return re.sub(r"(?<=\d)" + MATH_TOKEN_RE.pattern, ".0", text)

    return any(
        "." in _number(other["text"])
        and re.fullmatch(r"[\s\d.,±%()+\-–−]*\d[\s\d.,±%()+\-–−]*", _number(other["text"]))
        and abs(other["rect"].y0 + other["rect"].y1 - middle) <= 4.0
        for other in frags
        if other is not line
    )


def _are_table_rows(
    upper: dict[str, Any], lower: dict[str, Any], frags: list[dict[str, Any]], tables: list[Any]
) -> bool:
    """Hai dòng thuộc hai hàng khác nhau của bảng không viền: hàng nào cũng có chữ ở cột khác."""
    a, b, size = upper["rect"], lower["rect"], lower["size"]
    in_table = any(
        t.contains(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)) for t in tables for r in (a, b)
    )
    # Các dòng của một ô bị xuống dòng nằm sát nhau hơn hai hàng của bảng
    apart = in_table and b.y0 - a.y0 > size * 1.32
    tiny = max(a.width, b.width) < size * 3
    def _has_formula_beside(line: dict[str, Any]) -> bool:
        middle = line["rect"].y0 + line["rect"].y1
        return in_table and any(
            MATH_TOKEN_RE.fullmatch(other["text"].strip())
            and abs(other["rect"].y0 + other["rect"].y1 - middle) <= 4.0
            for other in frags
        )

    # Cả hai dòng đều có số liệu (hoặc `≤ 5.40`) ở cột khác: hai hàng, dù chúng nằm sát nhau
    figures = max(a.width, b.width) < size * 24 and all(
        _has_figure_beside(line, frags) or _has_formula_beside(line) for line in (upper, lower)
    )
    if not apart and not tiny and not figures:
        return False
    return all(
        any(
            other is not line
            and abs((other["rect"].y0 + other["rect"].y1) - (line["rect"].y0 + line["rect"].y1)) <= 5.0
            for other in frags
        )
        for line in (upper, lower)
    )


def _is_on_shared_axis(line: dict[str, Any], others: list[dict[str, Any]]) -> bool:
    """Các dòng ngắn xếp chồng quanh một trục, như tên tác giả, cơ quan và email."""
    box, size = line["rect"], line["size"]
    for other in others:
        rect = other["rect"]
        gap = max(rect.y0, box.y0) - min(rect.y1, box.y1)
        if (
            other is not line
            and other["cell_idx"] is None
            and -size * 0.4 <= gap <= size
            and min(abs(rect.y0 - box.y0), abs(rect.y1 - box.y1)) > size * 0.7
            and abs((rect.x0 + rect.x1) - (box.x0 + box.x1)) <= 2.0
            and abs(rect.x0 - box.x0) > 2.0
        ):
            return True
    return False


def _is_flush_right(
    lines: list[dict[str, Any]], others: list[dict[str, Any]], centred: bool = False
) -> bool:
    """Chữ dồn về lề phải: cùng mép phải với dòng khác, còn mép trái thì không trùng dòng nào."""
    right = lines[0]["rect"].x1
    if any(abs(line["rect"].x1 - right) > 1.5 or line["cell_idx"] is not None for line in lines):
        return False
    rest = [other for other in others if not any(other is line for line in lines)]
    lefts = [line["rect"].x0 for line in lines]
    if len(lines) == 1 and centred:
        return False
    if len(lines) > 1 and max(lefts) - min(lefts) < lines[0]["size"] * 4.5:
        return False  # Đoạn văn căn đều, có thể thụt đầu dòng
    peers = [o for o in [*rest, *lines[1:]] if abs(o["rect"].x1 - right) <= 1.5]
    return (
        any(abs(o["rect"].x0 - lines[0]["rect"].x0) > o["size"] * 4.5 for o in peers)
        and not any(
            abs(o["rect"].x0 - left) <= 3.0 for o in rest for left in lefts
        )
    )


def _is_stacked_rows(cell: Any, lines: list[dict[str, Any]], frags: list[dict[str, Any]]) -> bool:
    """Bảng chỉ kẻ khung cột: một ô chứa nhiều hàng, hàng nào cũng có chữ ở cột bên cạnh."""
    with_figure = sum(
        bool(re.search(r"[^\W\d_]", line["text"])) and _has_figure_beside(line, frags) for line in lines
    )
    # Bảng nhiều hàng có thể có vài hàng để trống số liệu hoặc ghi `≤ 5.40`
    if len(lines) >= 2 and with_figure >= (len(lines) * 0.75 if len(lines) >= 4 else len(lines)):
        return True
    if len(lines) < 4 or max(line["rect"].width for line in lines) > cell.width * 0.85:
        return False
    beside = [f["rect"] for f in frags if f["cell_idx"] != lines[0]["cell_idx"]]
    return all(
        any(abs((o.y0 + o.y1) - (line["rect"].y0 + line["rect"].y1)) <= 5.0 for o in beside)
        for line in lines
    )


def _is_header_cell(cell: Any, cells: list[Any], frags: list[dict[str, Any]]) -> bool:
    """Ô ở hàng đầu của bảng, có hàng khác bên dưới, không quá ba dòng và không chứa số liệu."""

    def _touches(y: float, other_y: float, other: Any) -> bool:
        return abs(y - other_y) <= 2.0 and min(cell.x1, other.x1) - max(cell.x0, other.x0) > 2.0

    others = [c for c in cells if c is not cell]
    if any(_touches(cell.y0, c.y1, c) for c in others):
        return False
    if not any(_touches(cell.y1, c.y0, c) for c in others):
        return False
    tallest = max(f["rect"].height for f in frags)
    span = max(f["rect"].y1 for f in frags) - min(f["rect"].y0 for f in frags)
    # Ký hiệu như `N`, `h` cũng là tiêu đề, chỉ số thật mới cho biết đây là hàng số liệu
    words = [f["text"] for f in frags if not MATH_TOKEN_RE.fullmatch(f["text"].strip())]
    return span <= tallest * 3.8 and not any(_is_figure_cell(text) for text in words)


def _find_header_above(
    groups: list[list[dict[str, Any]]],
    frag: dict[str, Any],
    frags: list[dict[str, Any]],
    h_lines: list[tuple[float, float, float]],
    math_store: list[InlineMath],
) -> list[dict[str, Any]] | None:
    """Phần trên của tiêu đề cột mà `frag` là dòng tiếp theo (`train` với `steps`)."""
    rect = frag["rect"]
    for group in reversed(groups):
        above = group[-1]["rect"]
        if min(above.x1, rect.x1) - max(above.x0, rect.x0) <= 2.0:
            continue
        # Tiêu đề chung nằm trên nhiều cột con thì không phải là một cụm chữ
        shared = any(
            f is not frag
            and f is not group[-1]
            and (
                (abs(f["rect"].y0 - rect.y0) <= 4.0 and f["rect"].x0 < above.x1 and f["rect"].x1 > above.x0)
                or (abs(f["rect"].y0 - above.y0) <= 4.0 and f["rect"].x0 < rect.x1 and f["rect"].x1 > rect.x0)
            )
            for f in frags
        )
        if not shared and _can_merge_vertical_fragments(group, frag, h_lines, math_store):
            return group
        return None
    return None


def _split_around_neighbours(raw_groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cho dòng một nhóm riêng khi có chữ khác nằm cạnh nó bên trong khung của nhóm.

    `收稿日期:   修回日期:` nằm trên một dòng rộng: nếu chung một khung thì sẽ che mất ngày thứ hai.
    """
    result: list[dict[str, Any]] = []
    for group in raw_groups:
        lines = group["lines"]
        if len(lines) < 2:
            result.append(group)
            continue
        box = lines[0]["rect"] | lines[0]["rect"]
        for line in lines[1:]:
            box |= line["rect"]
        beside = [
            other["rect"]
            for other_group in raw_groups
            if other_group is not group
            for other in other_group["lines"]
            if min(box.x1, other["rect"].x1) - max(box.x0, other["rect"].x0) > 2.0
        ]
        part: list[dict[str, Any]] = []
        for line in lines:
            rect = line["rect"]
            shared = any(
                min(rect.y1, o.y1) - max(rect.y0, o.y0) > min(rect.height, o.height) * 0.4
                # Dấu nhỏ nằm lọt trong dòng (như `∗` của công thức) không phải chữ bên cạnh
                and (line.get("math_only") or not (rect.x0 <= o.x0 and o.x1 <= rect.x1))
                for o in beside
            )
            if shared:
                if part:
                    result.append({**group, "lines": part})
                result.append({**group, "lines": [line]})
                part = []
            else:
                part.append(line)
        if part:
            result.append({**group, "lines": part})
    return result


def _main_color(lines: list[dict[str, Any]]) -> int:
    """Màu của phần lớn chữ, để một liên kết dài không nhuộm màu cả đoạn."""
    letters: dict[int, int] = {}
    for line in lines:
        color = int(line["color"])
        letters[color] = letters.get(color, 0) + len(line["text"].strip())
    return max(letters, key=lambda color: letters[color])


def _is_font_change(weights: list[tuple[str, bool]]) -> bool:
    """Chữ CJK đều đậm còn chữ Latin đều thường: đó là hai font khác nhau, không phải nhấn mạnh."""
    seen: dict[bool, set[bool]] = {True: set(), False: set()}
    for text, bold in weights:
        for cjk in (True, False):
            if any(bool(_CJK_CHAR_RE.match(c)) == cjk for c in text if c.isalpha()):
                seen[cjk].add(bold)
    return seen[True] == {True} and seen[False] == {False}


def _find_bold_ranges(text: str, weights: list[tuple[str, bool]]) -> list[tuple[int, int]]:
    """Tìm vị trí các phần in đậm của các dòng đã nối trong `text`, theo thứ tự đọc."""
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for piece, bold in weights:
        words = piece.strip().rstrip("-")
        start = text.find(words, cursor) if words else -1
        # Ở quá xa nghĩa là phần này đã vào công thức và vừa tìm thấy một chỗ khác
        if start < 0 or start - cursor > 40:
            continue
        cursor = start + len(words)
        if not bold:
            continue
        if ranges and re.fullmatch(r"[\s-]*", text[ranges[-1][1] : start]):
            ranges[-1] = (ranges[-1][0], cursor)
        else:
            ranges.append((start, cursor))
    # Chữ cái đơn lẻ là ký hiệu công thức, không phải từ được nhấn mạnh
    return [
        (a, b) for a, b in ranges
        if re.search(r"\d|\w{2}", text[a:b]) and not MATH_TOKEN_RE.search(text[a:b])
    ]
