"""Layout-preserving PDF translator powered by PyMuPDF (`pymupdf`).

Preserves:
- Table grids & multi-column layouts: isolates table cells via `page.find_tables()`,
  vector border lines (`page.get_drawings()`), and intra-line horizontal span-gap splitting
  so adjacent columns NEVER merge or collapse to the left
- Cell & heading alignment (`left`, `center`, `right`) computed relative to table cells or page margins
- Borders, background fills, charts, vector graphics, and images
  (`PDF_REDACT_IMAGE_NONE` + `PDF_REDACT_LINE_ART_NONE` with `fill=False`)
- Dominant font size, bold/italic weight, serif/sans/monospace family feel, and text color
- Full Unicode rendering for `vi`, `en`, `ja`, `ko`, `zh-CN`, `zh-TW` with automatic box-fit scaling
"""

from __future__ import annotations

import asyncio
import html
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.config import PaddleLayoutSettings
from app.documents.batch_translator import (
    BatchSegmentTranslator,
    BatchTranslationStats,
    ProgressCallback,
    is_translatable_segment,
)
from app.documents.docx_translator import DocumentFormatError
from app.documents.paddle_layout import (
    PaddleLayoutRegion,
    ScannedOcrBlock,
    detect_page_layout_sync,
    extract_scanned_page_ocr_sync,
    render_page_rgb_array,
)
from app.models.schemas import SourceLang, TargetLang, TranslationMode

_CJK_CHAR_RE = re.compile(
    r"[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]"
)
_BULLET_START_RE = re.compile(r"^\s*(?:[•●▪◦\-–—*]|\d+[.)]|[a-zA-Z][.)])\s+")


def _build_font_archive() -> Any:
    """Create a PyMuPDF `Archive` pointing to available OS Unicode font folders."""
    import pymupdf

    candidates: list[str] = []
    if sys.platform == "win32":
        candidates.append(r"C:\Windows\Fonts")
    elif sys.platform == "darwin":
        candidates.extend(["/System/Library/Fonts", "/Library/Fonts"])
    else:
        candidates.extend(["/usr/share/fonts", "/usr/local/share/fonts"])

    existing = [p for p in candidates if Path(p).is_dir()]
    if not existing:
        return pymupdf.Archive()
    try:
        return pymupdf.Archive(existing)
    except Exception:
        return pymupdf.Archive()


def _detect_font_category(font_name: str) -> str:
    lower = (font_name or "").lower()
    if any(k in lower for k in ("mono", "courier", "consolas", "menlo", "code", "fixed")):
        return "mono"
    if any(
        k in lower
        for k in ("times", "serif", "georgia", "garamond", "cambria", "palatino", "mincho", "song")
    ):
        return "serif"
    return "sans"


def _css_font_family(target_lang: str, category: str) -> str:
    if target_lang == "ja":
        return '"Yu Gothic", "MS Gothic", "Hiragino Sans", "Noto Sans CJK JP", sans-serif'
    if target_lang == "ko":
        return '"Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", sans-serif'
    if target_lang == "zh-TW":
        return '"Microsoft JhengHei", "Microsoft YaHei", "PingFang TC", "Noto Sans CJK TC", sans-serif'
    if target_lang == "zh-CN":
        return '"Microsoft YaHei", SimSun, "PingFang SC", "Noto Sans CJK SC", sans-serif'

    if category == "mono":
        return 'Consolas, "Courier New", "Liberation Mono", monospace'
    if category == "serif":
        return '"Times New Roman", Georgia, Cambria, "Liberation Serif", serif'
    return '"Segoe UI", Arial, Calibri, "Liberation Sans", sans-serif'


def _int_color_to_hex(color_int: int) -> str:
    r = (color_int >> 16) & 0xFF
    g = (color_int >> 8) & 0xFF
    b = color_int & 0xFF
    return f"#{r:02x}{g:02x}{b:02x}"


def _join_lines_smart(line_texts: list[str]) -> str:
    """Join wrapped PDF lines without inserting spaces inside CJK words."""
    if not line_texts:
        return ""
    out = line_texts[0].strip()
    for nxt in line_texts[1:]:
        nxt_s = nxt.strip()
        if not nxt_s:
            continue
        if not out:
            out = nxt_s
            continue
        if out.endswith("-") and len(out) > 1 and out[-2].isalpha() and nxt_s[0].islower():
            out = out[:-1] + nxt_s
        elif _CJK_CHAR_RE.search(out[-1]) and _CJK_CHAR_RE.search(nxt_s[0]):
            out = out + nxt_s
        else:
            out = f"{out} {nxt_s}"
    return out


@dataclass(slots=True)
class PdfSlotBox:
    index: int
    page_number: int
    orig_norm_rect: tuple[float, float, float, float]
    trans_norm_rect: tuple[float, float, float, float]
    source_text: str
    translated_text: str


@dataclass(slots=True)
class PdfPageMeta:
    page_number: int
    width: float
    height: float
    boxes: list[PdfSlotBox]


@dataclass(slots=True)
class _PdfTextSlot:
    page_index: int
    redact_rect: Any  # pymupdf.Rect
    insert_rect: Any  # pymupdf.Rect
    text: str
    font_size: float
    is_bold: bool
    is_italic: bool
    font_category: str
    color_hex: str
    align: str
    bg_fill_rgb: tuple[float, float, float] | None = None


def _detect_table_cells(
    page: Any,
    h_lines: list[tuple[float, float, float]],
    v_lines: list[tuple[float, float, float]],
) -> list[Any]:
    """Detect table cell rectangles on `page` and refine open/snapped outer edges against drawn rules."""
    import pymupdf

    raw_cells: list[Any] = []
    try:
        finder = page.find_tables()
        for tbl in getattr(finder, "tables", []) or []:
            for raw_cell in getattr(tbl, "cells", []) or []:
                if not raw_cell:
                    continue
                rc = pymupdf.Rect(raw_cell)
                # Filter out degenerate border-thickness pseudo-cells (<8pt wide or <6pt tall)
                if rc.width >= 8.0 and rc.height >= 6.0:
                    raw_cells.append(rc)
    except Exception:
        return []

    if not raw_cells:
        return []

    pw = float(page.rect.width)
    ph = float(page.rect.height)
    # Exclude full-page decorative border frames (>92% width/height)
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

        # 1. Refine top `y0` & bottom `y1` if find_tables snapped to text height instead of row rule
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

        # 2. Refine left `x0` if outer left border wasn't snapped by find_tables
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
                # Open-sided table: check bounding horizontal row rules' left endpoint `hx0`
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

        # 3. Refine right `x1` if outer right border wasn't snapped by find_tables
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

    # 4. Coalesce spurious text-induced horizontal splits inside a ruled cell where NO vertical rule exists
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

    return merged_cells


def _extract_ruled_segments(
    page: Any,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Extract horizontal `(y, x0, x1)` and vertical `(x, y0, y1)` vector rules on `page`."""
    h_lines: list[tuple[float, float, float]] = []
    v_lines: list[tuple[float, float, float]] = []
    try:
        drawings = page.get_drawings() or []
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
    return h_lines, v_lines


def _find_containing_layout_region(
    rect: Any, regions: list[PaddleLayoutRegion]
) -> PaddleLayoutRegion | None:
    """Return the narrowest non-table Paddle layout region containing `rect`'s center point."""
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
            elif reg.kind == "protected":
                if area < best_prot_area:
                    best_prot_area = area
                    best_prot_reg = reg

    return best_text_reg if best_text_reg is not None else best_prot_reg


def _find_containing_cell(rect: Any, cells: list[Any]) -> int | None:
    """Return index of the narrowest table cell containing `rect`'s center point."""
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
    v_lines: list[tuple[float, float, float]],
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


def _span_style(sp: dict[str, Any]) -> tuple[float, bool, bool, str, int]:
    size = float(sp.get("size") or 11.0)
    flags = int(sp.get("flags") or 0)
    font_name = str(sp.get("font") or "")
    lower_f = font_name.lower()
    is_bold = bool(flags & 16) or any(
        k in lower_f for k in ("bold", "black", "heavy", "semibold", "demi")
    )
    is_italic = bool(flags & 2) or any(k in lower_f for k in ("italic", "oblique"))
    cat = _detect_font_category(font_name)
    color = int(sp.get("color") or 0)
    return size, is_bold, is_italic, cat, color


def _split_line_into_column_fragments(
    ln: dict[str, Any],
    table_cells: list[Any],
    v_lines: list[tuple[float, float, float]],
) -> list[dict[str, Any]]:
    """Split a PDF line into independent column/cell fragments so table columns never merge."""
    import pymupdf

    raw_spans = [
        sp for sp in (ln.get("spans") or []) if (sp.get("text") or "").strip()
    ]
    if not raw_spans:
        return []

    # Sort left-to-right by x0
    raw_spans.sort(key=lambda s: float(s["bbox"][0]))

    clusters: list[list[dict[str, Any]]] = []
    prev_rect: Any | None = None
    prev_cell: int | None = None
    prev_size: float = 11.0

    for sp in raw_spans:
        sp_rect = pymupdf.Rect(sp["bbox"])
        sp_cell = _find_containing_cell(sp_rect, table_cells)
        sp_size = float(sp.get("size") or 11.0)

        split_here = False
        if clusters and prev_rect is not None:
            h_gap = sp_rect.x0 - prev_rect.x1
            # A normal space between words is ~0.25-0.35 * font_size (~3-4pt).
            # Gaps >= max(0.85 * size, 8pt) indicate separate table columns or tab stops!
            gap_threshold = max(min(prev_size, sp_size) * 0.85, 8.0)
            if sp_cell != prev_cell and (sp_cell is not None or prev_cell is not None):
                split_here = True
            elif h_gap > gap_threshold:
                split_here = True
            elif _has_vertical_rule_between(
                prev_rect.x1, sp_rect.x0, sp_rect.y0, sp_rect.y1, v_lines
            ):
                split_here = True

        if split_here:
            clusters.append([sp])
        else:
            if not clusters:
                clusters.append([sp])
            else:
                clusters[-1].append(sp)

        prev_rect = sp_rect if not clusters or len(clusters[-1]) == 1 else (prev_rect | sp_rect)
        prev_cell = sp_cell
        prev_size = sp_size

    fragments: list[dict[str, Any]] = []
    for cl in clusters:
        f_rect = pymupdf.Rect(cl[0]["bbox"])
        pieces: list[str] = []
        best_w = -1
        dom_style = (11.0, False, False, "sans", 0)

        for idx, sp in enumerate(cl):
            sr = pymupdf.Rect(sp["bbox"])
            if idx > 0:
                prev_sr = pymupdf.Rect(cl[idx - 1]["bbox"])
                # Preserve space if consecutive spans had a small word gap but neither had space char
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
            f_rect |= sr
            txt = sp.get("text") or ""
            pieces.append(txt)
            w = len(txt.strip())
            if w > best_w:
                best_w = w
                dom_style = _span_style(sp)

        joined = "".join(pieces).strip()
        if not joined:
            continue

        cell_idx = _find_containing_cell(f_rect, table_cells)
        fragments.append(
            {
                "rect": f_rect,
                "text": joined,
                "size": dom_style[0],
                "bold": dom_style[1],
                "italic": dom_style[2],
                "cat": dom_style[3],
                "color": dom_style[4],
                "cell_idx": cell_idx,
            }
        )

    return fragments


def _can_merge_vertical_fragments(
    group_lines: list[dict[str, Any]],
    nxt: dict[str, Any],
    h_lines: list[tuple[float, float, float]],
) -> bool:
    """Return True only when `nxt` is a wrapped continuation line of the same paragraph/cell."""
    prev = group_lines[-1]
    r_prev = prev["rect"]
    r_nxt = nxt["rect"]

    # 1. Must belong to the exact same table cell (or both outside any table cell)
    if prev["cell_idx"] != nxt["cell_idx"]:
        return False

    # 1b. When Paddle `PP-DocLayout` regions exist, NEVER merge across distinct visual blocks!
    prev_reg = prev.get("region_id")
    nxt_reg = nxt.get("region_id")
    if prev_reg != nxt_reg and (prev_reg is not None or nxt_reg is not None):
        return False
    same_paddle_region = prev_reg is not None and prev_reg == nxt_reg

    # 2. Must be strictly below previous line (NEVER merge side-by-side columns on the same row!)
    if r_nxt.y0 < r_prev.y0 + r_prev.height * 0.5:
        return False

    line_h = max(6.0, r_prev.height)
    v_gap = r_nxt.y0 - r_prev.y1
    if prev["cell_idx"] is not None:
        max_v_gap = line_h * 0.65
    elif same_paddle_region:
        max_v_gap = line_h * 0.85
    else:
        max_v_gap = line_h * 0.48
    if v_gap > max_v_gap or v_gap < -line_h * 0.35:
        return False

    # 3. Never merge across a drawn horizontal border/rule
    if _has_horizontal_rule_between(
        r_prev.y1,
        r_nxt.y0,
        min(r_prev.x0, r_nxt.x0),
        max(r_prev.x1, r_nxt.x1),
        h_lines,
    ):
        return False

    # 4. Typography & bullet checks
    if abs(nxt["size"] - prev["size"]) > 1.4:
        return False
    if _BULLET_START_RE.match(nxt["text"]):
        return False

    # 5. Column X-alignment check: must share left edge (allowing first-line indent in same Paddle box) OR center axis
    first_rect = group_lines[0]["rect"]
    left_tol = 28.0 if same_paddle_region else 14.0
    same_left = (
        abs(r_nxt.x0 - r_prev.x0) <= left_tol or abs(r_nxt.x0 - first_rect.x0) <= left_tol
    )
    prev_cx = (r_prev.x0 + r_prev.x1) * 0.5
    nxt_cx = (r_nxt.x0 + r_nxt.x1) * 0.5
    same_center = abs(nxt_cx - prev_cx) <= 10.0

    # Horizontal overlap required so neighboring columns never accidentally link diagonally
    h_overlap = min(r_prev.x1, r_nxt.x1) - max(r_prev.x0, r_nxt.x0)
    if h_overlap <= 2.0 and prev["cell_idx"] is None:
        return False

    if not (same_left or same_center):
        return False

    if (
        not same_paddle_region
        and abs(r_nxt.x0 - r_prev.x0) > 16.0
        and prev["text"].rstrip().endswith((".", "!", "?", ":", "。", "！", "？"))
    ):
        return False

    return True


def _slots_from_scanned_ocr_blocks(
    page_rect: Any,
    page_index: int,
    ocr_blocks: list[ScannedOcrBlock],
) -> list[_PdfTextSlot]:
    """Convert `PaddleOCR` recognized blocks on a scanned page into in-place `_PdfTextSlot` items."""
    import pymupdf

    slots: list[_PdfTextSlot] = []
    all_rects = [b.rect for b in ocr_blocks]
    for idx, blk in enumerate(ocr_blocks):
        r = pymupdf.Rect(blk.rect)
        right_limit = page_rect.x1 - 8.0
        bottom_limit = min(page_rect.y1 - 6.0, r.y1 + max(5.0, blk.font_size * 0.5))
        for j, other in enumerate(all_rects):
            if j == idx:
                continue
            if other.y1 > r.y0 + 1.0 and other.y0 < r.y1 - 1.0 and other.x0 >= r.x1 - 1.0:
                right_limit = min(right_limit, other.x0 - 2.5)
        insert_x1 = min(right_limit, max(r.x1 + 24.0, r.x0 + r.width * 1.35))
        for j, other in enumerate(all_rects):
            if j == idx:
                continue
            if other.x1 > r.x0 + 1.5 and other.x0 < insert_x1 - 1.5 and other.y0 >= r.y1 - 1.0:
                bottom_limit = min(bottom_limit, other.y0 - 1.5)

        redact_rect = pymupdf.Rect(r.x0 - 1.0, r.y0 - 1.0, r.x1 + 1.0, r.y1 + 1.0) & page_rect
        insert_rect = pymupdf.Rect(
            r.x0,
            max(page_rect.y0 + 1.5, r.y0 - 1.0),
            max(r.x1, insert_x1),
            max(r.y1, bottom_limit),
        )
        slots.append(
            _PdfTextSlot(
                page_index=page_index,
                redact_rect=redact_rect,
                insert_rect=insert_rect,
                text=blk.text,
                font_size=blk.font_size,
                is_bold=blk.is_bold,
                is_italic=False,
                font_category="sans",
                color_hex=blk.ink_color_hex,
                align=blk.align,
                bg_fill_rgb=blk.bg_fill_rgb,
            )
        )
    return slots


def _extract_page_slots(
    page: Any,
    page_index: int,
    *,
    layout_regions: list[PaddleLayoutRegion] | None = None,
    scanned_ocr_blocks: list[ScannedOcrBlock] | None = None,
) -> list[_PdfTextSlot]:
    """Extract logical paragraph/heading/cell text slots fusing Paddle `PP-DocLayout` + `PyMuPDF`."""
    import pymupdf

    page_rect = page.rect
    h_lines, v_lines = _extract_ruled_segments(page)
    table_cells = _detect_table_cells(page, h_lines, v_lines)
    text_dict = page.get_text("dict")
    regions = layout_regions or []

    all_fragments: list[dict[str, Any]] = []
    has_any_digital_span = False
    for b_idx, block in enumerate(text_dict.get("blocks") or []):
        if block.get("type") != 0:
            continue
        for ln in block.get("lines") or []:
            direction = ln.get("dir") or (1.0, 0.0)
            if abs(float(direction[0]) - 1.0) > 0.08 or abs(float(direction[1])) > 0.08:
                continue
            for frag in _split_line_into_column_fragments(ln, table_cells, v_lines):
                has_any_digital_span = True
                frag["block_idx"] = b_idx
                frag["region_id"] = None
                frag["region_rect"] = None
                if frag["cell_idx"] is None and regions:
                    matched_reg = _find_containing_layout_region(frag["rect"], regions)
                    if matched_reg is not None:
                        if matched_reg.kind == "protected":
                            # Shield math formulas, chart axes, seals & page numbers from redaction!
                            continue
                        frag["region_id"] = matched_reg.region_id
                        frag["region_rect"] = matched_reg.rect
                all_fragments.append(frag)

    if not all_fragments:
        if not has_any_digital_span and scanned_ocr_blocks:
            return _slots_from_scanned_ocr_blocks(page_rect, page_index, scanned_ocr_blocks)
        return []

    # Group fragments: inside a detected table cell, sort by y0 within that cell;
    # outside table cells, group by Paddle `region_id` (when detected) or `(block_idx, x-column)`.
    raw_groups: list[dict[str, Any]] = []

    # A. Table-cell fragments: strictly isolated per `cell_idx`!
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
        cur: list[dict[str, Any]] = []
        for frag in c_frags:
            if cur and not _can_merge_vertical_fragments(cur, frag, h_lines):
                raw_groups.append({"lines": cur, "cell_idx": c_idx, "region_rect": None})
                cur = []
            cur.append(frag)
        if cur:
            raw_groups.append({"lines": cur, "cell_idx": c_idx, "region_rect": None})

    # B. Non-table fragments: group per Paddle layout region (if matched) else per PDF block
    by_bucket: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for frag in free_frags:
        rid = frag.get("region_id")
        bucket_key = ("reg", int(rid)) if rid is not None else ("blk", int(frag["block_idx"]))
        by_bucket.setdefault(bucket_key, []).append(frag)

    for _b_key, b_frags in by_bucket.items():
        b_frags.sort(key=lambda f: (round(f["rect"].y0, 1), round(f["rect"].x0, 1)))
        open_groups: list[list[dict[str, Any]]] = []
        for frag in b_frags:
            matched_group: list[dict[str, Any]] | None = None
            for grp in reversed(open_groups):
                if _can_merge_vertical_fragments(grp, frag, h_lines):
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

    # Sort all groups into natural reading order (top-to-bottom, left-to-right)
    raw_groups.sort(
        key=lambda g: (round(g["lines"][0]["rect"].y0, 1), round(g["lines"][0]["rect"].x0, 1))
    )

    preliminary: list[dict[str, Any]] = []
    for grp in raw_groups:
        g_lines = grp["lines"]
        joined_text = _join_lines_smart([item["text"] for item in g_lines])
        if not is_translatable_segment(joined_text):
            continue

        union_rect = pymupdf.Rect(g_lines[0]["rect"])
        for item in g_lines[1:]:
            union_rect |= item["rect"]

        best_item = max(g_lines, key=lambda it: len(it["text"].strip()))
        preliminary.append(
            {
                "rect": union_rect,
                "lines": g_lines,
                "cell_idx": grp["cell_idx"],
                "region_rect": grp.get("region_rect"),
                "text": joined_text,
                "size": float(best_item["size"]),
                "bold": bool(best_item["bold"]),
                "italic": bool(best_item["italic"]),
                "cat": str(best_item["cat"]),
                "color": _int_color_to_hex(int(best_item["color"])),
            }
        )

    slots: list[_PdfTextSlot] = []
    all_rects = [p["rect"] for p in preliminary]

    for idx, item in enumerate(preliminary):
        r = pymupdf.Rect(item["rect"])
        g_lines = item["lines"]
        c_idx = item["cell_idx"]
        cell_rect = table_cells[c_idx] if c_idx is not None else None

        # Pass 1: Detect horizontal neighbors & vertical rule boundaries on the same band
        has_band_neighbor = False
        has_right_band_neighbor = False
        right_limit = page_rect.x1 - 8.0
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

        # Pass 2: Compute horizontal box `[insert_x0, insert_x1]` and column alignment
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
        else:
            insert_x1 = min(right_limit, max(r.x1 + 36.0, r.x0 + r.width * 1.75))

        if cell_rect is not None:
            # Clamp strictly within detected table cell boundaries!
            c_x0 = max(page_rect.x0 + 2.0, cell_rect.x0 + 1.5)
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
            elif left_pad > right_pad + 10.0 and right_pad <= 14.0:
                align = "right"
                insert_x0 = min(r.x0, c_x0)
                insert_x1 = max(r.x1, min(c_x1, r.x1 + 2.0))
            else:
                align = "left"
                insert_x0 = r.x0
                insert_x1 = max(r.x1, c_x1)
        else:
            # Multi-line centered block check
            if len(g_lines) >= 2:
                centered_votes = 0
                for gl in g_lines:
                    lr = gl["rect"]
                    lp = lr.x0 - r.x0
                    rp = r.x1 - lr.x1
                    if (lp + rp) > 10.0 and abs(lp - rp) < 8.0:
                        centered_votes += 1
                if centered_votes >= len(g_lines) - 1:
                    align = "center"

            # Borderless table column alignment detection using vertically aligned column peers
            if align == "left" and has_band_neighbor and r.width < page_rect.width * 0.55:
                left_peers = 0
                right_peers = 0
                center_peers = 0
                r_cx = (r.x0 + r.x1) * 0.5
                for j, other in enumerate(all_rects):
                    if j == idx or other.width >= page_rect.width * 0.55:
                        continue
                    # Different row, overlapping horizontal column band
                    if other.y1 <= r.y0 + 1.0 or other.y0 >= r.y1 - 1.0:
                        if min(r.x1, other.x1) - max(r.x0, other.x0) >= -8.0:
                            if abs(other.x0 - r.x0) <= 3.0:
                                left_peers += 1
                            if abs(other.x1 - r.x1) <= 3.0 and abs(other.x0 - r.x0) >= 4.5:
                                right_peers += 1
                            o_cx = (other.x0 + other.x1) * 0.5
                            if abs(o_cx - r_cx) <= 3.5 and abs(other.x0 - r.x0) >= 4.0:
                                center_peers += 1

                if right_peers >= 1 and right_peers > left_peers:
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

            # Single-line / standalone centered page title or heading check
            if align == "left" and not has_band_neighbor and r.width < page_rect.width * 0.8:
                lp_page = r.x0 - page_rect.x0
                rp_page = page_rect.x1 - r.x1
                if lp_page > 55.0 and rp_page > 55.0 and abs(lp_page - rp_page) <= 22.0:
                    align = "center"
                    margin = max(28.0, min(lp_page, rp_page) * 0.5)
                    insert_x0 = max(left_limit, page_rect.x0 + margin)
                    insert_x1 = min(right_limit, page_rect.x1 - margin)

        final_x0 = min(r.x0, insert_x0) if align != "left" else insert_x0
        final_x1 = max(r.x1, insert_x1)

        # Pass 3: Clamp `bottom_limit` strictly against rules/blocks below `[final_x0, final_x1]`
        bottom_limit = min(page_rect.y1 - 6.0, r.y1 + max(4.0, item["size"] * 0.45))
        if cell_rect is not None:
            bottom_limit = min(bottom_limit, cell_rect.y1 - 1.0)
        for hy, hx0, hx1 in h_lines:
            if hy >= r.y1 - 1.0 and min(final_x1, hx1) - max(final_x0, hx0) >= 6.0:
                bottom_limit = min(bottom_limit, hy - 1.0)
        for j, other in enumerate(all_rects):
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
            max(page_rect.y0 + 1.5, r.y0 - 1.0),
            final_x1,
            max(r.y1, bottom_limit),
        )
        redact_rect = pymupdf.Rect(r.x0 - 0.5, r.y0 - 0.5, r.x1 + 0.5, r.y1 + 0.5)

        slots.append(
            _PdfTextSlot(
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
            )
        )

    return slots


def _render_slot_onto_page(
    page: Any,
    slot: _PdfTextSlot,
    translated_text: str,
    *,
    target_lang: str,
    archive: Any,
) -> None:
    escaped = html.escape(translated_text.strip()).replace("\n", "<br/>")
    if not escaped:
        return
    if slot.is_bold:
        escaped = f"<b>{escaped}</b>"
    if slot.is_italic:
        escaped = f"<i>{escaped}</i>"

    font_family = _css_font_family(target_lang, slot.font_category)
    css = (
        f"* {{ font-family: {font_family}; "
        f"font-size: {slot.font_size:.1f}pt; "
        f"color: {slot.color_hex}; "
        f"line-height: 1.16; "
        f"text-align: {slot.align}; "
        f"margin: 0; padding: 0; }}"
    )
    spare_h, _scale = page.insert_htmlbox(
        slot.insert_rect,
        escaped,
        css=css,
        archive=archive,
        scale_low=0.35,
    )
    if spare_h < 0:
        tight_css = (
            f"* {{ font-family: {font_family}; "
            f"font-size: {max(5.5, slot.font_size * 0.85):.1f}pt; "
            f"color: {slot.color_hex}; "
            f"line-height: 1.05; "
            f"text-align: {slot.align}; "
            f"margin: 0; padding: 0; }}"
        )
        page.insert_htmlbox(
            slot.insert_rect,
            escaped,
            css=tight_css,
            archive=archive,
            scale_low=0.18,
        )


async def translate_pdf_bytes(
    file_bytes: bytes,
    *,
    batch_translator: BatchSegmentTranslator,
    source_lang: SourceLang = "auto",
    target_lang: TargetLang = "vi",
    mode: TranslationMode = "public",
    internal_model: str | None = None,
    tone: str | None = None,
    is_confidential: bool = False,
    glossary: dict[str, str] | None = None,
    do_not_translate: list[str] | None = None,
    paddle_settings: PaddleLayoutSettings | None = None,
    progress_cb: ProgressCallback | None = None,
) -> tuple[bytes, str, BatchTranslationStats, list[PdfPageMeta]]:
    """Translate a PDF file in-place preserving layout, tables, graphics, images, and typography."""
    import pymupdf

    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise DocumentFormatError(
            "Không đọc được file PDF. Vui lòng kiểm tra file không bị hỏng."
        ) from exc

    if doc.needs_pass:
        doc.close()
        raise DocumentFormatError(
            "File PDF đang được đặt mật khẩu bảo vệ. Vui lòng gỡ mật khẩu trước khi dịch."
        )

    use_paddle = paddle_settings is not None and paddle_settings.enabled

    try:
        all_slots: list[_PdfTextSlot] = []
        for p_idx in range(len(doc)):
            page = doc[p_idx]
            layout_regions: list[PaddleLayoutRegion] = []
            ocr_blocks: list[ScannedOcrBlock] = []

            if use_paddle and paddle_settings is not None:
                pre_rendered = await asyncio.to_thread(
                    render_page_rgb_array, page, paddle_settings.render_dpi
                )
                layout_regions = await asyncio.to_thread(
                    detect_page_layout_sync,
                    page,
                    paddle_settings,
                    pre_rendered=pre_rendered,
                )
                # Only trigger full PaddleOCR when page has zero embedded text spans (scanned PDF)
                if paddle_settings.ocr_scanned_pdf and not (page.get_text("text") or "").strip():
                    ocr_blocks = await asyncio.to_thread(
                        extract_scanned_page_ocr_sync,
                        page,
                        layout_regions,
                        paddle_settings,
                        source_lang=source_lang,
                        pre_rendered=pre_rendered,
                    )

            all_slots.extend(
                _extract_page_slots(
                    page,
                    p_idx,
                    layout_regions=layout_regions,
                    scanned_ocr_blocks=ocr_blocks,
                )
            )

        if not all_slots:
            raise DocumentFormatError(
                "Không tìm thấy văn bản nào trong file PDF này (trang trắng hoặc ảnh mờ không thể nhận diện chữ)."
            )

        source_segments = [s.text for s in all_slots]
        translated_segments, stats = await batch_translator.translate_segments(
            source_segments,
            source_lang=source_lang,
            target_lang=target_lang,
            mode=mode,
            internal_model=internal_model,
            tone=tone,
            is_confidential=is_confidential,
            glossary=glossary,
            do_not_translate=do_not_translate,
            progress_cb=progress_cb,
        )

        boxes_by_page: dict[int, list[PdfSlotBox]] = {}
        slots_by_page: dict[int, list[tuple[_PdfTextSlot, str]]] = {}

        for seg_idx, (slot, tr_text) in enumerate(
            zip(all_slots, translated_segments), start=1
        ):
            slots_by_page.setdefault(slot.page_index, []).append((slot, tr_text))
            p_rect = doc[slot.page_index].rect
            pw = max(1.0, float(p_rect.width))
            ph = max(1.0, float(p_rect.height))
            rr = slot.redact_rect
            ir = slot.insert_rect
            boxes_by_page.setdefault(slot.page_index, []).append(
                PdfSlotBox(
                    index=seg_idx,
                    page_number=slot.page_index + 1,
                    orig_norm_rect=(
                        round(max(0.0, (rr.x0 - p_rect.x0) / pw), 4),
                        round(max(0.0, (rr.y0 - p_rect.y0) / ph), 4),
                        round(min(1.0, rr.width / pw), 4),
                        round(min(1.0, rr.height / ph), 4),
                    ),
                    trans_norm_rect=(
                        round(max(0.0, (ir.x0 - p_rect.x0) / pw), 4),
                        round(max(0.0, (ir.y0 - p_rect.y0) / ph), 4),
                        round(min(1.0, ir.width / pw), 4),
                        round(min(1.0, ir.height / ph), 4),
                    ),
                    source_text=slot.text.strip(),
                    translated_text=tr_text.strip(),
                )
            )

        page_metas: list[PdfPageMeta] = []
        for p_idx in range(len(doc)):
            pr = doc[p_idx].rect
            page_metas.append(
                PdfPageMeta(
                    page_number=p_idx + 1,
                    width=round(float(pr.width), 2),
                    height=round(float(pr.height), 2),
                    boxes=boxes_by_page.get(p_idx, []),
                )
            )

        archive = _build_font_archive()
        for p_idx, page_items in slots_by_page.items():
            page = doc[p_idx]
            has_digital_redactions = False
            for slot, _ in page_items:
                if slot.bg_fill_rgb is None:
                    page.add_redact_annot(slot.redact_rect, fill=False)
                    has_digital_redactions = True
            if has_digital_redactions:
                page.apply_redactions(
                    images=pymupdf.PDF_REDACT_IMAGE_NONE,
                    graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                )
            for slot, tr_text in page_items:
                if slot.bg_fill_rgb is not None:
                    # Erase scanned raster text smoothly using sampled paper background color
                    page.draw_rect(
                        slot.redact_rect,
                        color=None,
                        fill=slot.bg_fill_rgb,
                        width=0,
                    )
                _render_slot_onto_page(
                    page,
                    slot,
                    tr_text,
                    target_lang=target_lang,
                    archive=archive,
                )

        out_bytes = doc.tobytes(garbage=3, deflate=True)
        return out_bytes, ".pdf", stats, page_metas
    finally:
        doc.close()


def render_pdf_page_png(pdf_bytes: bytes, page_number: int, *, dpi: int = 144) -> bytes:
    """Render 1-indexed `page_number` of `pdf_bytes` to PNG bytes for visual comparison."""
    import pymupdf

    safe_dpi = max(72, min(220, dpi))
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        if page_number < 1 or page_number > len(doc):
            raise DocumentFormatError(f"Trang {page_number} không tồn tại trong file PDF.")
        pix = doc[page_number - 1].get_pixmap(dpi=safe_dpi, alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()
