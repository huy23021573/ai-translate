"""Tìm ô bảng, đường kẻ và vùng bố cục trên trang PDF."""

from __future__ import annotations

import re
from collections.abc import (
    Sequence,
)
from typing import (
    Any,
)

from app.documents.paddle_layout import (
    PaddleLayoutRegion,
)
from app.documents.pdf_fonts import (
    _CJK_CHAR_RE,
)
from app.pipeline.scripts import COMPLEX_LANGS, SCRIPT_RES


def _detect_table_cells(
    page: Any,
    h_lines: list[tuple[float, float, float]],
    v_lines: list[tuple[float, float, float]],
) -> list[Any]:
    """Tìm các ô bảng trên `page` và chỉnh cạnh ngoài còn hở hoặc bị lệch theo đường kẻ thật."""
    import pymupdf

    raw_cells: list[Any] = []
    try:
        finder = page.find_tables()
        for tbl in getattr(finder, "tables", []) or []:
            for raw_cell in getattr(tbl, "cells", []) or []:
                if not raw_cell:
                    continue
                rc = pymupdf.Rect(raw_cell)
                # Bỏ các ô giả chỉ dày bằng đường viền (rộng <8pt hoặc cao <6pt)
                if rc.width >= 8.0 and rc.height >= 6.0:
                    raw_cells.append(rc)
    except Exception:
        return []

    if not raw_cells:
        return []

    pw = float(page.rect.width)
    ph = float(page.rect.height)
    # Bỏ khung trang trí bao cả trang (>92% chiều rộng/chiều cao)
    table_v = [
        (vx, vy0, vy1)
        for vx, vy0, vy1 in v_lines
        if (vy1 - vy0) < ph * 0.92
    ]
    table_h = [
        (hy, hx0, hx1)
        for hy, hx0, hx1 in h_lines
        if (hx1 - hx0) < pw * 0.92
    ]

    refined: list[Any] = []
    for idx, rc in enumerate(raw_cells):
        x0, y0, x1, y1 = float(rc.x0), float(rc.y0), float(rc.x1), float(rc.y1)
        ym = (y0 + y1) * 0.5
        xm = (x0 + x1) * 0.5

        # 1. Chỉnh cạnh trên `y0` và dưới `y1` nếu find_tables bám theo chữ thay vì đường kẻ hàng
        has_top_rule = any(
            abs(hy - y0) <= 3.0 and hx0 <= xm <= hx1 for hy, hx0, hx1 in table_h
        )
        if not has_top_rule:
            above_rules = [
                hy
                for hy, hx0, hx1 in table_h
                if (y0 - 45.0) <= hy < (y0 - 1.5) and hx0 <= xm <= hx1
            ]
            if above_rules:
                cand_y0 = max(above_rules)
                if not any(
                    j != idx
                    and min(x1, o.x1) - max(x0, o.x0) > 4.0
                    and o.y1 > cand_y0 + 1.5
                    and o.y1 <= y0 + 1.5
                    for j, o in enumerate(raw_cells)
                ):
                    y0 = cand_y0

        has_bot_rule = any(
            abs(hy - y1) <= 3.0 and hx0 <= xm <= hx1 for hy, hx0, hx1 in table_h
        )
        if not has_bot_rule:
            below_rules = [
                hy
                for hy, hx0, hx1 in table_h
                if (y1 + 1.5) < hy <= (y1 + 60.0) and hx0 <= xm <= hx1
            ]
            if below_rules:
                cand_y1 = min(below_rules)
                if not any(
                    j != idx
                    and min(x1, o.x1) - max(x0, o.x0) > 4.0
                    and o.y0 >= y1 - 1.5
                    and o.y0 < cand_y1 - 1.5
                    for j, o in enumerate(raw_cells)
                ):
                    y1 = cand_y1

        ym = (y0 + y1) * 0.5

        # 2. Chỉnh cạnh trái `x0` nếu find_tables không bám được viền trái
        has_left_rule = any(
            abs(vx - x0) <= 3.0 and (vy0 - 2.0) <= ym <= (vy1 + 2.0)
            for vx, vy0, vy1 in table_v
        )
        if not has_left_rule:
            left_v = [
                vx
                for vx, vy0, vy1 in table_v
                if (x0 - 200.0) <= vx < (x0 - 1.5) and (vy0 - 2.0) <= ym <= (vy1 + 2.0)
            ]
            cand_x0: float | None = max(left_v) if left_v else None
            if cand_x0 is None:
                # Bảng hở hai bên: xét đầu trái `hx0` của các đường kẻ hàng
                row_hx0 = [
                    hx0
                    for hy, hx0, hx1 in table_h
                    if (abs(hy - y0) <= 3.5 or abs(hy - y1) <= 3.5)
                    and (x0 - 200.0) <= hx0 < (x0 - 1.5)
                    and hx1 >= x1 - 4.0
                ]
                if row_hx0:
                    cand_x0 = min(row_hx0)
            if cand_x0 is not None and not any(
                j != idx
                and min(y1, o.y1) - max(y0, o.y0) > 4.0
                and o.x1 > cand_x0 + 1.5
                and o.x1 <= x0 + 1.5
                for j, o in enumerate(raw_cells)
            ):
                x0 = cand_x0

        # 3. Chỉnh cạnh phải `x1` nếu find_tables không bám được viền phải
        has_right_rule = any(
            abs(vx - x1) <= 3.0 and (vy0 - 2.0) <= ym <= (vy1 + 2.0)
            for vx, vy0, vy1 in table_v
        )
        if not has_right_rule:
            right_v = [
                vx
                for vx, vy0, vy1 in table_v
                if (x1 + 1.5) < vx <= (x1 + 220.0) and (vy0 - 2.0) <= ym <= (vy1 + 2.0)
            ]
            cand_x1: float | None = min(right_v) if right_v else None
            if cand_x1 is None:
                row_hx1 = [
                    hx1
                    for hy, hx0, hx1 in table_h
                    if (abs(hy - y0) <= 3.5 or abs(hy - y1) <= 3.5)
                    and (x1 + 1.5) < hx1 <= (x1 + 220.0)
                    and hx0 <= x0 + 4.0
                ]
                if row_hx1:
                    cand_x1 = max(row_hx1)
            if cand_x1 is not None and not any(
                j != idx
                and min(y1, o.y1) - max(y0, o.y0) > 4.0
                and o.x0 >= x1 - 1.5
                and o.x0 < cand_x1 - 1.5
                for j, o in enumerate(raw_cells)
            ):
                x1 = cand_x1

        refined.append(pymupdf.Rect(x0, y0, x1, y1))

    # 4. Gộp lại các ô bị chữ chia nhầm theo chiều ngang khi KHÔNG có đường kẻ dọc
    refined.sort(key=lambda r: (round(r.y0, 1), round(r.x0, 1)))
    merged_cells: list[Any] = []
    for rc in refined:
        if merged_cells:
            prev = merged_cells[-1]
            ym = (rc.y0 + rc.y1) * 0.5
            same_row = abs(prev.y0 - rc.y0) <= 2.0 and abs(prev.y1 - rc.y1) <= 2.0
            touching_x = abs(prev.x1 - rc.x0) <= 2.5
            has_divider = any(
                abs(vx - prev.x1) <= 3.0 and (vy0 - 2.0) <= ym <= (vy1 + 2.0)
                for vx, vy0, vy1 in table_v
            )
            outer_ruled = any(
                (abs(vx - prev.x0) <= 3.0 or abs(vx - rc.x1) <= 3.0)
                and (vy0 - 2.0) <= ym
                <= (vy1 + 2.0)
                for vx, vy0, vy1 in table_v
            )
            if same_row and touching_x and outer_ruled and not has_divider:
                merged_cells[-1] = pymupdf.Rect(
                    prev.x0, min(prev.y0, rc.y0), rc.x1, max(prev.y1, rc.y1)
                )
                continue
        merged_cells.append(rc)

    merged_cells = _join_unruled_rows(merged_cells, h_lines)
    return [cell for cell in merged_cells if _ruled_sides(cell, h_lines, v_lines) >= 2]


def _join_unruled_rows(cells: list[Any], h_lines: list[tuple[float, float, float]]) -> list[Any]:
    """Ghép hai ô trên dưới khi giữa chúng không có đường kẻ, chỉ có gạch của ô điền số bên cạnh."""
    joined: list[Any] = []
    for cell in sorted(cells, key=lambda c: (round(c.x0), c.y0)):
        above = joined[-1] if joined else None
        if (
            above is not None
            and abs(above.x0 - cell.x0) <= 1.5
            and abs(above.x1 - cell.x1) <= 1.5
            and abs(above.y1 - cell.y0) <= 1.5
            and not any(
                abs(y - cell.y0) <= 3.0 and min(x1, cell.x1) - max(x0, cell.x0) > cell.width * 0.3
                for y, x0, x1 in h_lines
            )
        ):
            joined[-1] = type(cell)(above.x0, above.y0, cell.x1, cell.y1)
        else:
            joined.append(cell)
    return sorted(joined, key=lambda c: (round(c.y0, 1), round(c.x0, 1)))


def _ruled_sides(
    cell: Any, h_lines: list[tuple[float, float, float]], v_lines: list[tuple[float, float, float]]
) -> int:
    """Số cạnh của ô có đường kẻ thật. Ô không có nét nào bao quanh chỉ là chữ thẳng hàng."""

    def _covered(lines: list[tuple[float, float, float]], at: float, a: float, b: float) -> bool:
        total, reach = 0.0, a
        for _, start, end in sorted(
            (line for line in lines if abs(line[0] - at) <= 3.0), key=lambda line: line[1]
        ):
            start, end = max(start, reach), min(end, b)
            if end > start:
                total += end - start
                reach = end
        return total >= (b - a) * 0.7

    return (
        _covered(h_lines, cell.y0, cell.x0, cell.x1)
        + _covered(h_lines, cell.y1, cell.x0, cell.x1)
        + _covered(v_lines, cell.x0, cell.y0, cell.y1)
        + _covered(v_lines, cell.x1, cell.y0, cell.y1)
    )


def _extract_ruled_segments(
    page: Any, drawings: list[dict[str, Any]] | None = None
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Lấy các đường kẻ ngang `(y, x0, x1)` và dọc `(x, y0, y1)` trên `page`."""
    h_lines: list[tuple[float, float, float]] = []
    v_lines: list[tuple[float, float, float]] = []
    try:
        drawings = drawings if drawings is not None else page.get_drawings() or []
    except Exception:
        return h_lines, v_lines

    for d in drawings:
        for item in d.get("items") or []:
            op = item[0]
            if op == "l":
                p1, p2 = item[1], item[2]
                if abs(p1.y - p2.y) <= 1.5 and abs(p2.x - p1.x) >= 12.0:
                    h_lines.append((float((p1.y + p2.y) * 0.5), min(p1.x, p2.x), max(p1.x, p2.x)))
                elif abs(p1.x - p2.x) <= 1.5 and abs(p2.y - p1.y) >= 10.0:
                    v_lines.append((float((p1.x + p2.x) * 0.5), min(p1.y, p2.y), max(p1.y, p2.y)))
            elif op == "re":
                r = item[1]
                if r.width >= 12.0 and r.height >= 8.0:
                    h_lines.append((float(r.y0), float(r.x0), float(r.x1)))
                    h_lines.append((float(r.y1), float(r.x0), float(r.x1)))
                    v_lines.append((float(r.x0), float(r.y0), float(r.y1)))
                    v_lines.append((float(r.x1), float(r.y0), float(r.y1)))
                elif r.width >= 12.0 and r.height <= 3.0:
                    # Word xuất đường kẻ bảng thành các hình chữ nhật mảnh
                    h_lines.append((float((r.y0 + r.y1) * 0.5), float(r.x0), float(r.x1)))
                elif r.height >= 10.0 and r.width <= 3.0:
                    v_lines.append((float((r.x0 + r.x1) * 0.5), float(r.y0), float(r.y1)))
    return h_lines, v_lines


_COMPLEX_TEXT_RE = re.compile("|".join(SCRIPT_RES[lang].pattern for lang in sorted(COMPLEX_LANGS)))


def _is_text_not_picture(region: PaddleLayoutRegion, text_dict: dict[str, Any]) -> bool:
    """Mô hình bố cục đôi khi coi cả một trang chữ là hình: trong đó đa số là các câu dài."""
    if region.kind != "protected":
        return False
    letters = in_sentences = sentences = 0
    for block in text_dict.get("blocks") or []:
        inside = [
            line for line in block.get("lines") or []
            if region.rect.contains(
                ((line["bbox"][0] + line["bbox"][2]) / 2, (line["bbox"][1] + line["bbox"][3]) / 2)
            )
        ]
        for line in inside:
            text = "".join(span["text"] for span in line["spans"])
            high = line["bbox"][3] - line["bbox"][1]
            if region.rect.height <= high * 2.5 and len(_COMPLEX_TEXT_RE.findall(text)) >= 4:
                return True  # Mô hình bố cục ít gặp chữ Ả Rập, Thái, Hindi... nên hay coi một dòng chữ là hình
            count = len(re.findall(r"[^\W\d_]", text))
            letters += count
            # Cột báo hẹp: dòng ngắn hơn nhưng nhiều dòng xếp thẳng lề trái
            same_left = sum(abs(other["bbox"][0] - line["bbox"][0]) <= 2.0 for other in inside)
            least = 0.6 if same_left >= 4 else 1.0
            if count >= 25 * least or len(_CJK_CHAR_RE.findall(text)) >= 14 * least:
                in_sentences += count
                sentences += 1
    return sentences >= 8 and in_sentences >= letters * 0.6


def _find_containing_layout_region(
    rect: Any, regions: list[PaddleLayoutRegion]
) -> PaddleLayoutRegion | None:
    """Trả về vùng bố cục nhỏ nhất (không phải bảng) chứa tâm của `rect`."""
    if not regions:
        return None
    cx = (rect.x0 + rect.x1) * 0.5
    cy = (rect.y0 + rect.y1) * 0.5

    best_text_reg: PaddleLayoutRegion | None = None
    best_text_area = float("inf")
    best_prot_reg: PaddleLayoutRegion | None = None
    best_prot_area = float("inf")

    for reg in regions:
        if reg.kind == "table":
            continue
        if (reg.rect.x0 - 2.0) <= cx <= (reg.rect.x1 + 2.0) and (
            reg.rect.y0 - 2.0
        ) <= cy <= (reg.rect.y1 + 2.0):
            area = reg.rect.width * reg.rect.height
            if reg.kind in {"title", "text", "header_footer"}:
                if area < best_text_area:
                    best_text_area = area
                    best_text_reg = reg
            elif reg.kind == "protected" and area < best_prot_area:
                best_prot_area = area
                best_prot_reg = reg

    return best_text_reg if best_text_reg is not None else best_prot_reg


def _find_containing_cell(rect: Any, cells: list[Any]) -> int | None:
    """Trả về số thứ tự của ô bảng nhỏ nhất chứa tâm của `rect`."""
    cx = (rect.x0 + rect.x1) * 0.5
    cy = (rect.y0 + rect.y1) * 0.5
    best_idx: int | None = None
    best_area = float("inf")
    for idx, cell in enumerate(cells):
        if (cell.x0 - 1.5) <= cx <= (cell.x1 + 1.5) and (cell.y0 - 1.5) <= cy <= (cell.y1 + 1.5):
            area = cell.width * cell.height
            if area < best_area:
                best_area = area
                best_idx = idx
    return best_idx


def _has_vertical_rule_between(
    x_left: float,
    x_right: float,
    y0: float,
    y1: float,
    v_lines: Sequence[tuple[float, float, float]],
) -> bool:
    if x_right <= x_left:
        return False
    ym = (y0 + y1) * 0.5
    for vx, vy0, vy1 in v_lines:
        if (x_left - 1.0) <= vx <= (x_right + 1.0) and (vy0 - 2.0) <= ym <= (vy1 + 2.0):
            return True
    return False


def _has_horizontal_rule_between(
    y_top: float,
    y_bottom: float,
    x0: float,
    x1: float,
    h_lines: list[tuple[float, float, float]],
) -> bool:
    low_y = min(y_top, y_bottom) - 1.5
    high_y = max(y_top, y_bottom) + 1.5
    for hy, hx0, hx1 in h_lines:
        if low_y <= hy <= high_y:
            overlap = min(x1, hx1) - max(x0, hx0)
            if overlap >= min(12.0, (x1 - x0) * 0.35):
                return True
    return False


def _short_rules(page: Any) -> list[Any]:
    """Các nét ngang mảnh, đủ ngắn để là gạch phân số hoặc nét trên của dấu căn."""
    try:
        drawings = page.get_drawings() or []
    except Exception:  # noqa: BLE001 - hình vector bị hỏng không được làm dừng việc dịch
        return []
    return [d["rect"] for d in drawings if d["rect"].height <= 1.5 and 2.0 <= d["rect"].width <= 80.0]
