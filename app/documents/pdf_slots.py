"""Chia trang PDF thành các khung chữ cần dịch, kèm vị trí, căn lề và kiểu chữ."""

from __future__ import annotations

import re
from dataclasses import (
    dataclass,
    field,
)
from typing import (
    Any,
)

from app.documents.batch_translator import (
    is_translatable_segment,
)
from app.documents.inline_math import (
    MATH_TOKEN_RE,
    InlineMath,
    renumber,
)
from app.documents.inline_tags import (
    tag_ranges,
)
from app.documents.paddle_layout import (
    PaddleLayoutRegion,
)
from app.documents.page_reflow import (
    is_small_box,
    read_pictures,
)
from app.documents.page_text import (
    read_page_text,
)
from app.documents.pdf_fonts import (
    _CJK_CHAR_RE,
    _int_color_to_hex,
    _join_lines_smart,
)
from app.documents.pdf_lines import (
    _BULLET_START_RE,
    _LIST_START_RE,
    _NUMBERED_HEADING_RE,
    _attach_caption_labels,
    _attach_drop_caps,
    _find_code_lines,
    _first_line_indent,
    _is_figure_cell,
    _is_rtl,
    _join_fractions,
    _join_heading_numbers,
    _join_inline_fragments,
    _join_justified_rows,
    _join_rtl_rows,
    _mark_first_line_indents,
    _set_leaders_apart,
    _split_line_into_column_fragments,
)
from app.documents.pdf_paragraphs import (
    _are_table_rows,
    _can_merge_vertical_fragments,
    _find_bold_ranges,
    _find_header_above,
    _is_flush_right,
    _is_font_change,
    _is_header_cell,
    _is_on_shared_axis,
    _is_stacked_rows,
    _join_blocks_of_one_line,
    _join_centred_titles,
    _main_color,
    _mark_author_lines,
    _split_around_neighbours,
)
from app.documents.pdf_tables import (
    _detect_table_cells,
    _extract_ruled_segments,
    _find_containing_layout_region,
    _is_text_not_picture,
    _short_rules,
)
from app.documents.scanned_page import (
    ScannedPage,
    build_text_page,
)

# Tên hàm trong công thức đứng riêng, không phải chữ cần dịch
_MATH_NAME_RE = re.compile(
    r"\b(?:log|ln|lg|exp|sin|cos|tan|cot|sinh|cosh|tanh|min|max|arg|argmin|argmax|sup|inf|lim|det|dim|ker|tr"
    r"|diag|rank|sgn|sign|mod|Pr|Var|Cov|KL|softmax|sigmoid|ReLU)\b"
)


@dataclass(slots=True)
class _PdfTextSlot:
    page_index: int
    redact_rect: Any  # kiểu pymupdf.Rect
    insert_rect: Any  # kiểu pymupdf.Rect
    text: str
    font_size: float
    is_bold: bool
    is_italic: bool
    font_category: str
    color_hex: str
    align: str
    bg_fill_rgb: tuple[float, float, float] | None = None
    in_table: bool = False
    math: list[InlineMath] = field(default_factory=list)
    # `(đầu, cuối)` của các từ đậm trong `text`, khi chỉ một phần của đoạn là đậm
    bold_ranges: list[tuple[int, int]] = field(default_factory=list)
    # Khung dòng của font cao hơn khoảng cách dòng bao nhiêu; phần này trông như khoảng trắng
    line_pad: float = 0.0
    # Dòng đầu đoạn thụt vào bao nhiêu so với các dòng còn lại
    indent: float = 0.0  # âm: các dòng sau thụt vào, như trong danh sách
    underlined: bool = False
    # Trang scan: các vùng phải che và màu giấy ở đó
    cover: list[tuple[Any, tuple[float, float, float]]] = field(default_factory=list)
    # Trang scan: nét vẽ và hình đo được trên ảnh, vì trong PDF chỉ có một ảnh cả trang
    drawings: list[dict[str, Any]] | None = None
    pictures: list[Any] = field(default_factory=list)
    # Mép phải xa nhất mà chữ được nới tới
    free_right: float = 0.0
    # Như trên nhưng không tính ranh giới cột, chỉ tính thứ nằm ngang hàng
    band_right: float = 0.0
    cell_rect: Any = None
    leader: Any = None  # hàng chấm dẫn của mục lục nằm sau chữ
    line_count: int = 1
    # Nét gạch chân của chữ gốc, xóa đi cùng với chữ
    underlines: list[Any] = field(default_factory=list)

    @property
    def tagged_text(self) -> str:
        return tag_ranges(self.text, self.bold_ranges)


def _is_running_line(rect: Any, page_rect: Any) -> bool:
    """Dòng ở lề trên hoặc lề dưới trang."""
    return rect.y1 < page_rect.y0 + page_rect.height * 0.07 or rect.y0 > page_rect.y1 - page_rect.height * 0.07


def face_right(slots: list[_PdfTextSlot], page: Any) -> None:
    """Đổi chữ căn trái sang căn phải cho bản dịch Ả Rập, Do Thái; cột và ô bảng vẫn ở chỗ cũ.

    Khoảng thụt bên trái trong bản gốc thành khoảng thụt bên phải.
    """
    if not slots:
        return
    drawings = slots[0].drawings if slots[0].drawings is not None else page.get_drawings()
    shapes = [d["rect"] for d in drawings]
    bars = [rect for rect in shapes if rect.height <= 1.5 and rect.width > 10.0]
    frames = [
        rect for rect in shapes
        if rect.width > 60.0 and rect.height > 20.0 and rect.width < page.rect.width * 0.95
    ]
    cells = [slot for slot in slots if slot.in_table]
    edges: dict[int, float] = {}

    def _below(slot: _PdfTextSlot) -> _PdfTextSlot | None:
        old = slot.redact_rect
        near = [
            other for other in slots
            if other is not slot
            and -2.0 <= other.redact_rect.y0 - old.y1 <= 45.0
            and abs(other.redact_rect.x0 - old.x0) <= 8.0
        ]
        return min(near, key=lambda other: other.redact_rect.y0, default=None)

    def _table_edge(slot: _PdfTextSlot) -> float:
        """Mép phải của bảng cùng lề trái với đoạn, nếu đoạn được phép kéo tới đó."""
        starts = min((c.cell_rect.x0 for c in cells if c.cell_rect is not None), default=None)
        if starts is None or abs(starts - slot.redact_rect.x0) > 8.0:
            return 0.0
        ends = max(c.cell_rect.x1 for c in cells if c.cell_rect is not None)
        return ends if ends <= slot.free_right + 3.0 else 0.0

    def _edge(slot: _PdfTextSlot) -> float:
        if id(slot) in edges:
            return edges[id(slot)]
        old = slot.redact_rect
        edges[id(slot)] = old.x1
        box = min((f for f in frames if f.contains(old)), key=lambda f: f.width * f.height, default=None)
        if slot.cell_rect is not None:
            edge = slot.cell_rect.x1 - max(1.5, min(old.x0 - slot.cell_rect.x0, 12.0))
        elif box is not None:
            edge = min(box.x1 - (old.x0 - box.x0), slot.band_right)
        elif slot.line_count > 1:
            edge = wide if (wide := _table_edge(slot)) else old.x1
        else:
            bullet = _BULLET_START_RE.match(slot.text) is not None
            above = [
                other for other in slots
                if bullet and not other.in_table and _BULLET_START_RE.match(other.text) is None
                and other.redact_rect.y1 <= old.y0 + 2.0
                and 3.0 < old.x0 - other.redact_rect.x0 <= 60.0
            ]
            below = _below(slot)
            if above:
                lead = max(above, key=lambda other: other.redact_rect.y1)
                edge = min(_edge(lead) - (old.x0 - lead.redact_rect.x0), slot.band_right)
            elif below is not None and (below.in_table or not _table_edge(slot)):
                # Tiêu đề về cùng mép phải với đoạn văn hoặc bảng ngay dưới nó
                edge = _edge(below)
                if below.in_table:
                    edge = max(c.insert_rect.x1 for c in cells if c.redact_rect.y0 >= old.y1 - 2.0)
                edge = min(edge, slot.band_right)
            else:
                edge = _table_edge(slot) or max(
                    (
                        other.redact_rect.x1 for other in slots
                        if not other.in_table and abs(other.redact_rect.x0 - old.x0) <= 3.0
                        and other.redact_rect.x1 <= slot.free_right + 1.0
                    ),
                    default=old.x1,
                )
        edges[id(slot)] = edge = max(old.x1, edge)
        return edge

    turned = [
        slot for slot in slots
        if slot.align == "left" and slot.leader is None and not _is_running_line(slot.redact_rect, page.rect)
    ]
    for slot in turned:
        edge, old = _edge(slot), slot.redact_rect
        # Chỗ trống để điền nằm sau nhãn thì nhãn phải đứng yên
        if not slot.in_table and any(
            old.y0 < bar.y0 < old.y1 + 3.0 and old.x1 - 1.0 <= bar.x0 < edge + 6.0 for bar in bars
        ):
            edge = old.x1
        edges[id(slot)] = edge
    for slot in turned:
        slot.align = "right"
        moved = edges[id(slot)] - slot.redact_rect.x1
        slot.insert_rect.x1 = edges[id(slot)]
        if slot.line_count > 1 and slot.cell_rect is None and moved > 3.0:
            slot.insert_rect.x0 += moved  # Đoạn văn giữ nguyên bề rộng


def _separate_boxes(slots: list[_PdfTextSlot]) -> None:
    """Thu các khung đã nở lấn vào nhau, nhưng không nhỏ hơn chữ gốc."""
    for i, first in enumerate(slots):
        for second in slots[i + 1 :]:
            shared = first.insert_rect & second.insert_rect
            if shared.is_empty or shared.width <= 0.5 or shared.height <= 1.0:
                continue
            a, b = first.redact_rect, second.redact_rect
            gap_x = max(a.x0, b.x0) - min(a.x1, b.x1)
            gap_y = max(a.y0, b.y0) - min(a.y1, b.y1)
            if max(gap_x, gap_y) < -6.0:
                continue
            if gap_x >= gap_y:
                left, right = (first, second) if a.x0 <= b.x0 else (second, first)
                end, start = left.redact_rect.x1, right.redact_rect.x0
                if right.insert_rect.x0 >= start - 1.0:
                    cut = start - 1.5
                elif left.insert_rect.x1 <= end + 1.0:
                    cut = end + 1.5
                else:
                    cut = (start + end) / 2
                left.insert_rect.x1 = min(left.insert_rect.x1, max(end, cut - 0.5))
                right.insert_rect.x0 = max(right.insert_rect.x0, min(start, cut + 0.5))
                for slot in (left, right):
                    if slot.align == "center":  # Giữ chữ ở đúng tâm cũ
                        box, old = slot.insert_rect, slot.redact_rect
                        middle = (old.x0 + old.x1) / 2
                        half = max(old.width / 2, min(middle - box.x0, box.x1 - middle))
                        box.x0, box.x1 = middle - half, middle + half
            else:
                upper, lower = (first, second) if a.y0 <= b.y0 else (second, first)
                end, start = upper.redact_rect.y1, lower.redact_rect.y0
                upper.insert_rect.y1 = min(upper.insert_rect.y1, max(end, start))
                lower.insert_rect.y0 = max(lower.insert_rect.y0, min(start, end))


# Nhãn của PP-DocLayout cho hình không có chữ cần dịch
_PICTURE_LABELS = {"image", "figure", "chart", "seal", "header_image", "footer_image"}


def _note_pictures(slots: list[_PdfTextSlot], regions: list[PaddleLayoutRegion], frame: Any) -> None:
    """Ghi các hình do model bố cục tìm thấy, để khi nới trang chúng được dời nguyên khối.

    Hình vẽ bằng nhiều nét rời (biểu đồ) và hình trên bản scan không thể nhận ra từ file PDF.
    """
    pictures = []
    for region in regions:
        if region.label not in _PICTURE_LABELS or region.rect.get_area() >= frame.get_area() * 0.5:
            continue
        box = +region.rect
        for slot in slots:
            text = slot.redact_rect
            if (box & text).get_area() <= 4.0:
                continue
            # Tên biểu đồ lấn vào mép trên hoặc mép dưới: chừa phần đó ra
            if text.y0 >= box.y1 - box.height * 0.15:
                box.y1 = text.y0
            elif text.y1 <= box.y0 + box.height * 0.15:
                box.y0 = text.y1
            else:
                break
        else:
            pictures.append(box)
    for slot in slots:
        slot.pictures = pictures


def _slots_from_scan(
    frame: Any, page_index: int, scanned: ScannedPage, layout_regions: list[PaddleLayoutRegion]
) -> list[_PdfTextSlot]:
    """Khung chữ của trang scan. Chữ gốc nằm trong ảnh nên phải che bằng màu giấy."""
    import pymupdf

    page, text_dict = build_text_page(frame, scanned)
    slots = _extract_page_slots(page, page_index, layout_regions=layout_regions, text_dict=text_dict)
    drawings = page.get_drawings()
    for slot in slots:
        slot.drawings = drawings
        own = [
            line for line in scanned.lines
            if slot.redact_rect.contains(
                ((line.rect.x0 + line.rect.x1) / 2, (line.rect.y0 + line.rect.y1) / 2)
            )
        ]
        slot.cover = [(line.cover or line.rect, line.background) for line in own]
        # Khe giữa hai dòng của một đoạn cũng che, vì chân chữ và vết bẩn hay nằm ở đó
        for upper, lower in zip(own, own[1:]):
            gap = lower.rect.y0 - upper.rect.y1
            if 0 < gap < upper.rect.height and upper.background == lower.background:
                left, right = max(upper.rect.x0, lower.rect.x0), min(upper.rect.x1, lower.rect.x1)
                if right > left:
                    area = pymupdf.Rect(left, upper.rect.y1, right, lower.rect.y0)
                    slot.cover.append((area, upper.background))
        slot.bg_fill_rgb = own[0].background if own else (1.0, 1.0, 1.0)
        slot.underlines, slot.underlined, slot.leader = [], False, None
    page.parent.close()
    return slots


def _extract_page_slots(
    page: Any,
    page_index: int,
    *,
    layout_regions: list[PaddleLayoutRegion] | None = None,
    text_dict: dict[str, Any] | None = None,
) -> list[_PdfTextSlot]:
    """Lấy các khung chữ (đoạn văn, tiêu đề, ô) bằng cách kết hợp `PP-DocLayout` và `PyMuPDF`."""
    import pymupdf

    page_rect = page.rect
    h_lines, v_lines = _extract_ruled_segments(page)
    table_cells = _detect_table_cells(page, h_lines, v_lines)
    if text_dict is None:
        text_dict = read_page_text(page)
    try:
        drawings = [d["rect"] for d in page.get_drawings()]
        image_rects = [pymupdf.Rect(info["bbox"]) for info in page.get_image_info()]
    except Exception:  # noqa: BLE001 - hình vector bị hỏng không được làm dừng việc dịch
        drawings = []
        image_rects = []
    # Ô tích ngăn cách hai cụm chữ hai bên, và bản dịch không được đè lên nó
    box_sides = [
        (float(x), float(box.y0), float(box.y1))
        for box in drawings if is_small_box(box) for x in (box.x0, box.x1)
    ]
    v_lines = [*v_lines, *box_sides]
    regions = [
        region for region in layout_regions or [] if not _is_text_not_picture(region, text_dict)
    ]

    math_store: list[InlineMath] = []
    all_fragments: list[dict[str, Any]] = []
    # Chữ được giữ nguyên: bản dịch không được lấn lên
    kept_rects: list[Any] = []
    for b_idx, block in enumerate(text_dict.get("blocks") or []):
        if block.get("type") != 0:
            continue
        for ln in block.get("lines") or []:
            direction = ln.get("dir") or (1.0, 0.0)
            if abs(float(direction[0]) - 1.0) > 0.08 or abs(float(direction[1])) > 0.08:
                continue
            for frag in _split_line_into_column_fragments(
                ln, table_cells, v_lines, math_store
            ):
                frag["block_idx"] = b_idx
                frag["region_id"] = None
                frag["region_rect"] = None
                if frag["cell_idx"] is None and regions:
                    matched_reg = _find_containing_layout_region(frag["rect"], regions)
                    if matched_reg is not None:
                        if matched_reg.kind == "protected":
                            # Không xóa công thức, trục biểu đồ, con dấu và số trang!
                            kept_rects.append(frag["rect"])
                            continue
                        frag["region_id"] = matched_reg.region_id
                        frag["region_rect"] = matched_reg.rect
                all_fragments.append(frag)

    # Số trang gạch chân xếp chồng nhau trong mục lục trông y như phân số, nên phải tách ra trước
    all_fragments, leaders = _set_leaders_apart(all_fragments)
    all_fragments = _join_fractions(all_fragments, _short_rules(page), math_store)
    if any(frag["rtl"] for frag in all_fragments):
        sides = [(float(x), float(box.y0), float(box.y1)) for box in image_rects for x in (box.x0, box.x1)]
        all_fragments = _join_rtl_rows(all_fragments, [*v_lines, *sides])
    for dots, number in leaders:
        kept_rects.extend([dots] if number is None else [dots, number])
    all_fragments = _join_heading_numbers(_join_justified_rows(all_fragments))
    all_fragments = _attach_caption_labels(_join_inline_fragments(all_fragments, box_sides))
    all_fragments = _attach_drop_caps(all_fragments)
    for frag in all_fragments:
        # Ô tích đứng ngay trước chữ: mỗi ô là một lựa chọn riêng
        frag["boxed"] = any(
            -1.0 <= frag["rect"].x0 - x <= 9.0 and y0 < (frag["rect"].y0 + frag["rect"].y1) / 2 < y1
            for x, y0, y1 in box_sides
        )
    code = _find_code_lines(all_fragments)
    kept_rects.extend(frag["rect"] for frag in code)
    all_fragments = [frag for frag in all_fragments if not any(frag is line for line in code)]

    if not all_fragments:
        return []

    # Gom các mảnh: trong ô bảng thì xếp theo y0 của ô đó;
    # ngoài bảng thì gom theo `region_id` của Paddle (nếu có) hoặc `(block_idx, cột x)`.
    raw_groups: list[dict[str, Any]] = []
    table_areas = [region.rect for region in regions if region.kind == "table"]
    _mark_first_line_indents([frag for frag in all_fragments if frag["cell_idx"] is None])

    # A. Mảnh trong bảng: tách riêng hẳn theo `cell_idx`!
    by_cell: dict[int, list[dict[str, Any]]] = {}
    free_frags: list[dict[str, Any]] = []
    for frag in all_fragments:
        c_idx = frag["cell_idx"]
        if c_idx is not None:
            by_cell.setdefault(c_idx, []).append(frag)
        else:
            free_frags.append(frag)

    for c_idx, c_frags in by_cell.items():
        c_frags.sort(key=lambda f: (round(f["rect"].y0, 1), round(f["rect"].x0, 1)))
        if _is_header_cell(table_cells[c_idx], table_cells, c_frags):
            # Nhiều cột chung một ô: dòng dưới của tiêu đề không đứng ngay sau dòng trên của nó
            headers: list[list[dict[str, Any]]] = []
            for frag in c_frags:
                header = _find_header_above(headers, frag, c_frags, h_lines, math_store)
                if header is None:
                    headers.append([frag])
                else:
                    header.append(frag)
            raw_groups.extend(
                {"lines": header, "cell_idx": c_idx, "region_rect": None} for header in headers
            )
            continue
        if _is_stacked_rows(table_cells[c_idx], c_frags, all_fragments):
            raw_groups.extend(
                {"lines": [frag], "cell_idx": c_idx, "region_rect": None} for frag in c_frags
            )
            continue
        if sum(frag["boxed"] for frag in c_frags) >= 2:
            # Nhiều lựa chọn cạnh nhau trong một ô: ghép dòng theo từng cột chữ
            choices: list[list[dict[str, Any]]] = []
            for frag in c_frags:
                above = next(
                    (
                        group for group in reversed(choices)
                        if abs(group[0]["rect"].x0 - frag["rect"].x0) <= 3.0
                        and _can_merge_vertical_fragments(group, frag, h_lines, math_store)
                    ),
                    None,
                )
                if above is None:
                    choices.append([frag])
                else:
                    above.append(frag)
            raw_groups.extend(
                {"lines": group, "cell_idx": c_idx, "region_rect": None} for group in choices
            )
            continue
        cur: list[dict[str, Any]] = []
        for frag in c_frags:
            if cur and not _can_merge_vertical_fragments(cur, frag, h_lines, math_store):
                raw_groups.append({"lines": cur, "cell_idx": c_idx, "region_rect": None})
                cur = []
            cur.append(frag)
        if cur:
            raw_groups.append({"lines": cur, "cell_idx": c_idx, "region_rect": None})

    # B. Mảnh ngoài bảng: gom theo vùng Paddle (nếu khớp), không thì theo khối của PDF
    by_bucket: dict[tuple[str, int], list[dict[str, Any]]] = {}
    _join_blocks_of_one_line(free_frags)
    _join_centred_titles(free_frags)
    _mark_author_lines(free_frags)
    for frag in free_frags:
        rid = frag.get("region_id")
        bucket_key = ("reg", int(rid)) if rid is not None else ("blk", int(frag["block_idx"]))
        by_bucket.setdefault(bucket_key, []).append(frag)

    for _b_key, b_frags in by_bucket.items():
        b_frags.sort(key=lambda f: (round(f["rect"].y0, 1), round(f["rect"].x0, 1)))
        open_groups: list[list[dict[str, Any]]] = []
        # Trong bảng không viền, dòng có số liệu bên cạnh là một hàng riêng
        figures = [f for f in b_frags if _is_figure_cell(f["text"])]
        row_labels = {
            id(f) for f in b_frags
            if any(
                g["rect"].x0 > f["rect"].x1 + 2.0
                and abs((g["rect"].y0 + g["rect"].y1) - (f["rect"].y0 + f["rect"].y1)) <= 5.0
                for g in figures
            )
        }
        for frag in b_frags:
            matched_group: list[dict[str, Any]] | None = None
            for grp in reversed(open_groups):
                if id(grp[-1]) in row_labels and id(frag) in row_labels:
                    continue
                if _are_table_rows(grp[-1], frag, all_fragments, table_areas):
                    continue
                if _can_merge_vertical_fragments(grp, frag, h_lines, math_store):
                    matched_group = grp
                    break
            if matched_group is not None:
                matched_group.append(frag)
            else:
                open_groups.append([frag])
        for grp in open_groups:
            raw_groups.append(
                {
                    "lines": grp,
                    "cell_idx": None,
                    "region_rect": grp[0].get("region_rect"),
                }
            )

    raw_groups = _split_around_neighbours(raw_groups)

    # Xếp các nhóm theo thứ tự đọc (trên xuống dưới, trái sang phải)
    raw_groups.sort(
        key=lambda g: (round(g["lines"][0]["rect"].y0, 1), round(g["lines"][0]["rect"].x0, 1))
    )

    preliminary: list[dict[str, Any]] = []
    for grp in raw_groups:
        g_lines = grp["lines"]
        joined_text, slot_math = renumber(
            _join_lines_smart([item["text"] for item in g_lines]), math_store
        )
        words = MATH_TOKEN_RE.sub(" ", joined_text)
        is_formula = (
            words != joined_text
            and not re.search(r"[^\W\d_]{2}", _MATH_NAME_RE.sub(" ", words))
            and not _CJK_CHAR_RE.search(words)
        )
        if is_formula or not is_translatable_segment(joined_text):
            kept_rects.extend(item["rect"] for item in g_lines)
            continue

        union_rect = pymupdf.Rect(g_lines[0]["rect"])
        for item in g_lines[1:]:
            union_rect |= item["rect"]

        best_item = max(g_lines, key=lambda it: len(it["text"].strip()))
        is_bold = bool(best_item["bold"])
        weights = [weight for item in g_lines for weight in item.get("weights", [])]
        if _is_font_change(weights):
            weights = [(text, False) for text, _ in weights]
            is_bold = False
        bold_ranges = _find_bold_ranges(joined_text, weights)
        if bold_ranges:
            letters = len(re.sub(r"\W", "", MATH_TOKEN_RE.sub("", joined_text)))
            bold_letters = sum(len(re.sub(r"\W", "", joined_text[a:b])) for a, b in bold_ranges)
            is_bold = bold_letters >= letters * 0.9
            if is_bold or len(bold_ranges) > 8:
                bold_ranges = []
        preliminary.append(
            {
                "rect": union_rect,
                "lines": g_lines,
                "cell_idx": grp["cell_idx"],
                "region_rect": grp.get("region_rect"),
                "text": joined_text,
                "math": slot_math,
                "size": float(best_item["size"]),
                "bold": is_bold,
                "bold_ranges": bold_ranges,
                "italic": bool(best_item["italic"]),
                "cat": str(best_item["cat"]),
                "color": _int_color_to_hex(_main_color(g_lines)),
            }
        )

    slots: list[_PdfTextSlot] = []
    all_rects = [p["rect"] for p in preliminary]
    text_right = max((rect.x1 for rect in all_rects), default=page_rect.x1) + 4.0
    # Cạnh trái của các đoạn văn: bản dịch không được lấn sang cột kế bên
    column_edges = [
        (p["rect"].x0, p["rect"].x1) for p in preliminary if p["cell_idx"] is None and len(p["lines"]) >= 3
    ]

    icons = read_pictures(page, all_rects)
    text_lines = [line for p in preliminary for line in p["lines"]]
    body_sizes = sorted(p["size"] for p in preliminary if len(p["lines"]) >= 3)
    body_size = body_sizes[len(body_sizes) // 2] if body_sizes else 100.0

    def _shares_left_edge(rect: Any, size: float) -> bool:
        """Có dòng cùng cỡ chữ bắt đầu cùng lề trái nhưng dài ngắn khác: chữ thụt lề, không căn giữa.

        Phải cùng cỡ chữ vì tiêu đề lớn có thể tình cờ bắt đầu đúng lề của phần thân bài.
        """
        return any(
            abs(line["rect"].x0 - rect.x0) <= 1.5
            and abs(line["rect"].x1 - rect.x1) > 6.0
            and abs(line["size"] - size) <= 0.6
            for line in text_lines
        )

    def _fills_column(rect: Any, size: float) -> bool:
        """Dòng đầu đoạn thụt vào và chạy hết cột, như các dòng khác: không phải căn giữa."""
        same_right = [
            line for line in text_lines
            if abs(line["rect"].x1 - rect.x1) <= 2.5
            and line["rect"].x0 < rect.x0 - 6.0
            and abs(line["size"] - size) <= 0.6
        ]
        return len(same_right) >= 2

    for idx, item in enumerate(preliminary):
        r = pymupdf.Rect(item["rect"])
        g_lines = item["lines"]
        c_idx = item["cell_idx"]
        cell_rect = table_cells[c_idx] if c_idx is not None else None

        # Lượt 1: tìm chữ bên cạnh và đường kẻ dọc trên cùng dải ngang
        has_band_neighbor = False
        has_right_band_neighbor = False
        right_limit = min(page_rect.x1 - 8.0, text_right)
        left_limit = page_rect.x0 + 8.0

        for vx, vy0, vy1 in v_lines:
            if vx >= r.x1 - 1.0 and vy1 > r.y0 + 1.0 and vy0 < r.y1 - 1.0:
                right_limit = min(right_limit, vx - 1.5)
            if vx <= r.x0 + 1.0 and vy1 > r.y0 + 1.0 and vy0 < r.y1 - 1.0:
                left_limit = max(left_limit, vx + 1.5)

        for j, other in enumerate(all_rects):
            if j == idx:
                continue
            if other.y1 > r.y0 + 1.0 and other.y0 < r.y1 - 1.0:
                has_band_neighbor = True
                if other.x0 >= r.x1 - 1.0:
                    has_right_band_neighbor = True
                    right_limit = min(right_limit, other.x0 - 2.5)
                if other.x1 <= r.x0 + 1.0:
                    left_limit = max(left_limit, other.x1 + 2.5)

        for kept in kept_rects:
            if kept.y1 > r.y0 + 1.0 and kept.y0 < r.y1 - 1.0:
                if kept.x0 >= r.x1 - 1.0:
                    right_limit = min(right_limit, kept.x0 - 2.5)
                if kept.x1 <= r.x0 + 1.0:
                    left_limit = max(left_limit, kept.x1 + 2.5)

        # Dòng kẻ để điền đứng sau nhãn: nhãn dài hơn không được đè lên nó
        blanks = [
            bar.x0 for bar in drawings
            if bar.height <= 1.5 and bar.width > 10.0 and bar.x0 >= r.x1 - 1.0
            and (r.y0 + r.y1) / 2 < bar.y0 <= r.y1 + 3.0
        ]
        if cell_rect is None and len(g_lines) == 1 and blanks:
            right_limit = min(right_limit, max(r.x1, min(blanks) - 2.0))

        # Biểu tượng nhỏ đứng ngay cạnh chữ
        for icon in icons:
            if icon.y1 > r.y0 + 1.0 and icon.y0 < r.y1 - 1.0:
                if icon.x0 >= r.x1 - 2.0:
                    right_limit = min(right_limit, max(r.x1, icon.x0 - 1.0))
                if icon.x1 <= r.x0 + 2.0:
                    left_limit = max(left_limit, min(r.x0, icon.x1 + 1.0))

        # Hình nằm ngang hàng với chữ, như nhãn `Hình:` đứng trước hình
        for shape in [*drawings, *image_rects]:
            if (
                cell_rect is None and shape.height > item["size"] * 1.8 and shape.width > 20.0
                and shape.y1 > r.y0 + 1.0 and shape.y0 < r.y1 - 1.0
            ):
                if shape.x0 >= r.x1 - item["size"] * 0.5:
                    right_limit = min(right_limit, max(r.x1, shape.x0 - 2.0))
                if shape.x1 <= r.x0 + 2.0:
                    left_limit = max(left_limit, min(r.x0, shape.x1 + 2.0))

        # Tiêu đề trong mục lục được lấn lên hàng chấm dẫn, chỉ dừng trước số trang
        leader = next(
            (
                dots for dots, number in leaders
                if number is not None
                and -2.0 <= dots.x0 - g_lines[-1]["rect"].x1 <= item["size"] * 3
                and abs(dots.y1 - g_lines[-1]["rect"].y1) <= 3.0
            ),
            None,
        )
        if leader is not None:
            right_limit = leader.x1 - item["size"] * 1.5

        is_paragraph = cell_rect is None and (
            len(g_lines) >= 3 or (len(g_lines) == 2 and r.width >= page_rect.width * 0.3)
        )
        band_right_limit = right_limit
        for edge, _ in column_edges:
            # Có đoạn văn cùng lề chạy qua mép này thì đó không phải ranh giới cột
            crossed = any(abs(x0 - r.x0) <= 25.0 and x1 > edge + 6.0 for x0, x1 in column_edges)
            # Tiêu đề chữ to nằm phía trên các cột, không thuộc cột nào
            if edge >= r.x1 - 1.0 and not crossed and item["size"] <= body_size * 1.6:
                right_limit = min(right_limit, max(r.x1, edge - 6.0))

        in_list = _BULLET_START_RE.match(g_lines[0]["text"]) or _LIST_START_RE.match(g_lines[0]["text"])
        # Lượt 2: tính khung ngang `[insert_x0, insert_x1]` và căn lề của cột
        align = "left"
        insert_x0 = r.x0
        reg_rect = item.get("region_rect")
        if (
            reg_rect is not None
            and cell_rect is None
            and not has_band_neighbor
            and reg_rect.width <= max(r.width * 1.6, r.width + 85.0)
        ):
            insert_x1 = min(right_limit, max(r.x1 + 12.0, reg_rect.x1 - 1.0))
            if len(g_lines) == 1 and not in_list:
                # Tiêu đề một dòng, bên phải còn trống: bản dịch dài hơn vẫn được nằm trên một dòng
                insert_x1 = max(insert_x1, min(right_limit, r.x0 + r.width * 1.5))
        else:
            insert_x1 = min(right_limit, max(r.x1 + 36.0, r.x0 + r.width * 1.75))
        if cell_rect is None:
            # Dòng lẻ được rộng bằng các dòng khác trong cột, để ít phải xuống dòng
            column = [
                line["rect"].x1 for line in text_lines if abs(line["rect"].x0 - r.x0) <= 25.0
            ]
            insert_x1 = max(insert_x1, min(right_limit, max(column, default=r.x1)))
            # Tiêu đề chữ to cần chỗ cho vài từ trên một dòng
            insert_x1 = max(insert_x1, min(right_limit, r.x0 + item["size"] * 12))
        if is_paragraph:
            # Chữ đã xuống dòng thì cho biết sẵn độ rộng cột
            insert_x1 = min(max(r.x1, right_limit), r.x1 + 2.0)

        if cell_rect is not None:
            # Giữ chặt trong ranh giới của ô bảng!
            c_x0 = max(page_rect.x0 + 2.0, cell_rect.x0 + 1.5, left_limit)
            c_x1 = min(page_rect.x1 - 2.0, cell_rect.x1 - 1.5, right_limit + 1.5)

            left_pad = max(0.0, r.x0 - cell_rect.x0)
            right_pad = max(0.0, cell_rect.x1 - r.x1)
            if (
                left_pad > 5.0
                and right_pad > 5.0
                and abs(left_pad - right_pad) <= max(7.5, cell_rect.width * 0.14)
            ):
                align = "center"
                insert_x0 = min(r.x0, c_x0)
                insert_x1 = max(r.x1, c_x1)
            elif (
                left_pad > right_pad + 10.0
                and right_pad <= 14.0
                and r.width < cell_rect.width * 0.7
                and not _shares_left_edge(r, item["size"])
            ):
                align = "right"
                insert_x0 = min(r.x0, c_x0)
                insert_x1 = max(r.x1, min(c_x1, r.x1 + 2.0))
            else:
                align = "left"
                insert_x0 = r.x0
                insert_x1 = max(r.x1, c_x1)
            middles = [(gl["rect"].x0 + gl["rect"].x1) * 0.5 for gl in g_lines]
            lefts = [gl["rect"].x0 for gl in g_lines]
            if (
                len(g_lines) >= 2
                and max(middles) - min(middles) <= 1.0
                and max(lefts) - min(lefts) > 0.5
            ):
                # Các dòng dài ngắn khác nhau nhưng cùng trục giữa
                align = "center"
                center = (r.x0 + r.x1) * 0.5
                half = max(r.width * 0.5, min(center - c_x0, c_x1 - center))
                insert_x0, insert_x1 = center - half, center + half
        else:
            # Kiểm tra khối nhiều dòng căn giữa
            if len(g_lines) >= 2:
                centered_votes = 0
                short_lines = 0
                for gl in g_lines:
                    lr = gl["rect"]
                    lp = lr.x0 - r.x0
                    rp = r.x1 - lr.x1
                    if (lp + rp) > 10.0:
                        short_lines += 1
                        if abs(lp - rp) < 8.0:
                            centered_votes += 1
                # Dòng dài kín khung không cho biết căn lề, nên chỉ xét dòng ngắn. Dòng cuối phải
                # ngắn (`lp`, `rp` lúc này là của dòng cuối) để không nhầm với đoạn thụt đầu dòng
                all_short_centered = centered_votes == short_lines and min(lp, rp) > 5.0
                if (centered_votes >= len(g_lines) - 1 or all_short_centered) and not in_list:
                    align = "center"

            # Tìm căn lề cột của bảng không viền dựa vào các ô thẳng hàng dọc
            if (
                align == "left"
                and not is_paragraph
                and has_band_neighbor
                and not in_list
                and r.width < page_rect.width * 0.3
                and not _NUMBERED_HEADING_RE.match(item["text"])
            ):
                left_peers = 0
                right_peers = 0
                center_peers = 0
                r_cx = (r.x0 + r.x1) * 0.5
                for j, other in enumerate(all_rects):
                    if j == idx or other.width >= page_rect.width * 0.55:
                        continue
                    # Khác hàng nhưng cùng dải cột
                    if other.y1 <= r.y0 + 1.0 or other.y0 >= r.y1 - 1.0:
                        if min(r.x1, other.x1) - max(r.x0, other.x0) >= -8.0:
                            if abs(other.x0 - r.x0) <= 3.0:
                                left_peers += 1
                            if abs(other.x1 - r.x1) <= 3.0 and abs(other.x0 - r.x0) >= 4.5:
                                right_peers += 1
                            o_cx = (other.x0 + other.x1) * 0.5
                            if abs(o_cx - r_cx) <= 3.5 and abs(other.x0 - r.x0) >= 4.0:
                                center_peers += 1

                if (
                    right_peers >= 1
                    and right_peers > left_peers
                    and not _shares_left_edge(r, item["size"])
                ):
                    align = "right"
                    insert_x1 = r.x1
                    insert_x0 = max(
                        left_limit,
                        min(r.x0, r.x1 - max(r.width * 2.1, r.width + 44.0)),
                    )
                elif center_peers >= 1 and center_peers > left_peers:
                    align = "center"
                    half_w = min(
                        max(0.0, r_cx - left_limit),
                        max(0.0, right_limit - r_cx),
                        max(r.width * 1.1, r.width * 0.5 + 26.0),
                    )
                    insert_x0 = min(r.x0, r_cx - half_w)
                    insert_x1 = max(r.x1, r_cx + half_w)
                else:
                    insert_x0 = r.x0
                    if has_right_band_neighbor:
                        insert_x1 = min(right_limit, max(r.x1 + 24.0, right_limit - 3.0))
                    else:
                        insert_x1 = min(right_limit, max(r.x1 + 44.0, r.x0 + r.width * 1.8))

            # Kiểm tra tiêu đề một dòng căn giữa trang
            if (
                align == "left"
                and not is_paragraph
                and not has_band_neighbor
                and r.width < page_rect.width * 0.8
            ):
                lp_page = r.x0 - page_rect.x0
                rp_page = page_rect.x1 - r.x1
                if (
                    lp_page > 55.0
                    and rp_page > 55.0
                    and abs(lp_page - rp_page) <= 22.0
                    and not _shares_left_edge(r, item["size"])
                    and not _fills_column(r, item["size"])
                ):
                    align = "center"
                    margin = max(28.0, min(lp_page, rp_page) * 0.5)
                    insert_x0 = max(left_limit, page_rect.x0 + margin)
                    # Chữ giữa trang không thuộc cột nào, chỉ cần tránh chữ nằm ngay bên cạnh
                    insert_x1 = min(band_right_limit, page_rect.x1 - margin)

            if align == "center":
                # Một bên bị chặn thì thu bên kia lại, để bản dịch vẫn cùng tâm với bản gốc
                center = (r.x0 + r.x1) * 0.5
                half = max(r.width * 0.5 + 1.0, min(center - insert_x0, insert_x1 - center))
                insert_x0, insert_x1 = center - half, center + half

        on_axis = cell_rect is None and (
            bool(g_lines[0].get("centred"))
            or (len(g_lines) == 1 and _is_on_shared_axis(g_lines[0], text_lines))
        )
        if on_axis:
            align = "center"
            middle = (r.x0 + r.x1) / 2
            half = max(
                r.width / 2 + 1.0,
                min(middle - left_limit, right_limit - middle, max(r.width * 0.9, r.width / 2 + 40.0) if len(g_lines) == 1 else r.width / 2 + 10.0),
            )
            insert_x0, insert_x1 = middle - half, middle + half
        elif cell_rect is None and (
            align == "left" or (align == "center" and len(g_lines) >= 2)
        ) and _is_flush_right(
            g_lines, text_lines, abs((r.x0 + r.x1) - (page_rect.x0 + page_rect.x1)) <= 12.0
        ):
            align = "right"
            insert_x1 = r.x1
            insert_x0 = max(left_limit, min(r.x0, r.x1 - max(r.width * 2.1, r.width + 44.0)))

        if (
            align == "left" and cell_rect is None and len(g_lines) == 1 and has_band_neighbor
            and _is_running_line(r, page_rect)
            and r.x0 > (page_rect.x0 + page_rect.x1) / 2 and r.x1 >= text_right - 5.0
        ):
            # Dòng ở góc phải đầu trang: bản dịch dài hơn thì lấn sang trái
            align, insert_x1 = "right", r.x1
            insert_x0 = max(left_limit, r.x1 - r.width * 2.1)

        if cell_rect is None and any(line.get("rtl") for line in g_lines):
            # Bản dịch viết từ trái sang phải nên bắt đầu ở lề trái của cột
            same_right = [
                line["rect"] for line in text_lines
                if line.get("rtl") and abs(line["rect"].x1 - r.x1) <= 30.0
            ]
            if align != "center" or len(same_right) > len(g_lines):
                align = "left"
                insert_x0 = max(left_limit, min(rect.x0 for rect in same_right))
                if len(g_lines) >= 2 and r.width >= page_rect.width * 0.3:
                    insert_x0 = r.x0  # Đoạn nhiều dòng đã cho biết lề trái của chính nó
                elif table_cells and abs(max(cell.x1 for cell in table_cells) - r.x1) <= 8.0:
                    insert_x0 = max(left_limit, min(insert_x0, min(cell.x0 for cell in table_cells)))
                insert_x1 = max(r.x1, insert_x0 + 20.0)

        if cell_rect is not None and align != "center" and _is_rtl(item["text"]):
            # Chữ Ả Rập nằm sát mép phải của ô; bản dịch bắt đầu ở mép trái, cách viền một khoảng như vậy
            align = "left"
            pad = min(12.0, max(3.0, cell_rect.x1 - r.x1))
            insert_x0 = max(c_x0, min(r.x0, cell_rect.x0 + pad))
            insert_x1 = max(r.x1, c_x1)

        indent = _first_line_indent(g_lines) if align == "left" and cell_rect is None else 0.0
        if indent > 0 and len(leaders) >= 3:
            indent = 0.0  # Trong mục lục, thụt vào là cấp của mục, không phải thụt đầu dòng
        if indent > 0 and len(g_lines) == 1:
            # Bản dịch có thể xuống dòng: dòng sau phải về đúng lề của đoạn
            if r.x0 - indent >= left_limit:
                insert_x0 = r.x0 - indent
            else:
                indent = 0.0

        if leader is not None:
            align, insert_x0, insert_x1 = "left", r.x0, right_limit
        final_x0 = min(r.x0, insert_x0) if align != "left" else insert_x0
        final_x1 = max(r.x1, insert_x1)

        # Lượt 3: chặn `bottom_limit` theo đường kẻ/khối bên dưới `[final_x0, final_x1]`
        bottom_limit = min(page_rect.y1 - 6.0, r.y1 + max(4.0, item["size"] * 0.45))
        if cell_rect is not None:
            bottom_limit = min(bottom_limit, cell_rect.y1 - 1.0)
        for hy, hx0, hx1 in h_lines:
            if hy >= r.y1 - 1.0 and min(final_x1, hx1) - max(final_x0, hx0) >= 6.0:
                bottom_limit = min(bottom_limit, hy - 1.0)
        for j, other in enumerate([*all_rects, *kept_rects]):
            if j == idx:
                continue
            if (
                other.x1 > final_x0 + 1.5
                and other.x0 < final_x1 - 1.5
                and other.y0 >= r.y1 - 1.0
            ):
                bottom_limit = min(bottom_limit, other.y0 - 1.5)

        insert_rect = pymupdf.Rect(
            final_x0,
            # Khung chữ Thái cao hơn chữ nên có khi lấn lên trên viền ô
            max(page_rect.y0 + 1.5, r.y0 - 1.0, cell_rect.y0 + 1.0 if cell_rect is not None else 0.0),
            final_x1,
            max(r.y1, bottom_limit),
        )
        redact_rect = pymupdf.Rect(r.x0 - 0.5, r.y0 - 0.5, r.x1 + 0.5, r.y1 + 0.5)

        underlines = [
            bar for bar in drawings
            if bar.height <= 1.5
            and bar.width >= 3.0
            and any(
                line["rect"].x0 - 1.5 <= bar.x0
                and bar.x1 <= line["rect"].x1 + 1.5
                and line["rect"].y0 + line["rect"].height * 0.7 < bar.y0 <= line["rect"].y1 + 1.5
                for line in g_lines
            )
        ]
        drawn_under = sum(bar.width for bar in underlines)

        slots.append(
            _PdfTextSlot(
                underlines=underlines,
                leader=leader,
                free_right=right_limit,
                band_right=band_right_limit,
                cell_rect=cell_rect,
                line_count=len({round(line["rect"].y1 / (item["size"] * 0.7)) for line in g_lines}),
                underlined=drawn_under >= sum(line["rect"].width for line in g_lines) * 0.8,
                page_index=page_index,
                redact_rect=redact_rect,
                insert_rect=insert_rect,
                text=item["text"],
                font_size=max(6.5, min(48.0, item["size"])),
                is_bold=item["bold"],
                is_italic=item["italic"],
                font_category=item["cat"],
                color_hex=item["color"],
                align=align,
                in_table=c_idx is not None,
                math=item["math"],
                bold_ranges=item["bold_ranges"],
                line_pad=_line_pad(g_lines, item["size"]),
                indent=indent,
            )
        )

    # Mục chỉ có một dòng thụt giống các mục khác của cùng danh sách
    for slot in slots:
        if slot.indent == 0 and slot.align == "left" and _BULLET_START_RE.match(slot.text):
            slot.indent = next(
                (
                    other.indent for other in slots
                    if other.indent < 0 and abs(other.redact_rect.x0 - slot.redact_rect.x0) <= 1.5
                ),
                0.0,
            )
    _separate_boxes(slots)
    return slots


def _line_pad(lines: list[dict[str, Any]], size: float) -> float:
    tops = sorted(line["rect"].y0 for line in lines)
    steps = sorted(b - a for a, b in zip(tops, tops[1:]) if b - a > size * 0.8)
    pitch = steps[len(steps) // 2] if steps else size * 1.16
    heights = sorted(line["rect"].height for line in lines)
    return min(size * 0.5, max(0.0, heights[len(heights) // 2] - pitch))
