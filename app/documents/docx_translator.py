"""Structure- and formatting-preserving Word (.docx / .doc) translator.

Preserves:
- Document layout, margins, sections, page breaks, inline images/drawings (`w:drawing`/`w:pict`)
- Paragraph styles (Headings, Lists/Bullets, alignment, spacing, indentation)
- Inline run formatting (bold, italic, underline, font family, size, color, highlight)
  via `<rN>...</rN>` span tagging with safe fallback
- Tables (including nested tables and deduplicated merged cells)
- Headers & footers (default, first-page, even-page)
- Text boxes / shapes (`w:txbxContent`)
- Legacy `.doc` (Word 97-2003) via automatic LibreOffice or Windows Word COM conversion when available
"""

from __future__ import annotations

import asyncio
import copy
import html
import io
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.documents.batch_translator import (
    BatchSegmentTranslator,
    BatchTranslationStats,
    DocumentContext,
    ProgressCallback,
    is_translatable_segment,
    merge_stats,
)
from app.models.schemas import SourceLang, TargetLang, TranslationMode
from app.pipeline.academic import resolve_document_tone

_OLE_DOC_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_ZIP_MAGIC = b"PK\x03\x04"
_RUN_TAG_TOKEN_RE = re.compile(r"<r(\d+)>([\s\S]*?)</r\1>")
_ANY_RUN_TAG_RE = re.compile(r"</?r\d+>")
_CJK_RE = re.compile(r"[\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]")


class DocumentFormatError(ValueError):
    """Raised when an uploaded document is corrupted, unsupported, or scan-only."""


def convert_legacy_doc_to_docx(doc_bytes: bytes) -> bytes:
    """Convert legacy `.doc` (OLE binary) to `.docx` using LibreOffice or MS Word on Windows."""
    if doc_bytes.startswith(_ZIP_MAGIC):
        return doc_bytes

    with tempfile.TemporaryDirectory(prefix="aitrans_doc_") as tmpdir:
        tmp_path = Path(tmpdir)
        in_file = tmp_path / "input.doc"
        out_file = tmp_path / "input.docx"
        in_file.write_bytes(doc_bytes)

        # 1. Try LibreOffice (`soffice`)
        soffice = shutil.which("soffice")
        if not soffice and sys.platform == "win32":
            candidate = Path(r"C:\Program Files\LibreOffice\program\soffice.exe")
            if candidate.exists():
                soffice = str(candidate)

        if soffice:
            proc = subprocess.run(
                [
                    soffice,
                    "--headless",
                    "--convert-to",
                    "docx",
                    "--outdir",
                    str(tmp_path),
                    str(in_file),
                ],
                capture_output=True,
                timeout=60,
                check=False,
            )
            if proc.returncode == 0 and out_file.exists():
                return out_file.read_bytes()

        # 2. On Windows, try installed Microsoft Word COM automation
        if sys.platform == "win32":
            ps_script = (
                "$ErrorActionPreference = 'Stop'; "
                "$word = New-Object -ComObject Word.Application; "
                "try { "
                "  $word.Visible = $false; "
                "  $word.DisplayAlerts = 0; "
                f"  $doc = $word.Documents.Open('{str(in_file)}', $false, $true); "
                f"  $doc.SaveAs([ref]'{str(out_file)}', [ref]16); "
                "  $doc.Close($false); "
                "} finally { "
                "  $word.Quit(); "
                "}"
            )
            try:
                proc = subprocess.run(
                    ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
                    capture_output=True,
                    timeout=60,
                    check=False,
                )
                if proc.returncode == 0 and out_file.exists():
                    return out_file.read_bytes()
            except Exception:
                pass

    raise DocumentFormatError(
        "Không thể tự chuyển đổi file .doc cũ (Word 97-2003) trên máy chủ hiện tại. "
        "Vui lòng mở file và lưu lại dưới định dạng .docx hoặc .pdf rồi tải lên."
    )


def _run_has_non_text_payload(run_el: Any) -> bool:
    """Return True if `<w:r>` embeds drawings, pictures, fields, or page breaks."""
    for child in run_el:
        local = child.tag.rsplit("}", 1)[-1]
        if local in {"drawing", "pict", "object", "fldChar", "instrText", "ruby"}:
            return True
        if local == "br" and child.attrib:
            return True
    return False


def _paragraph_has_complex_fields(p_el: Any) -> bool:
    """Skip automatic TOC / PAGE field-code paragraphs where overwriting breaks Word fields."""
    for el in p_el.iter():
        local = el.tag.rsplit("}", 1)[-1]
        if local in {"fldSimple", "instrText"}:
            return True
    return False


def _run_style_signature(run: Any) -> tuple[Any, ...]:
    font = run.font
    color_rgb = str(font.color.rgb) if (font.color and font.color.rgb) else None
    size_pt = int(font.size) if font.size else None
    return (
        bool(run.bold),
        bool(run.italic),
        bool(run.underline),
        font.name or "",
        size_pt,
        color_rgb,
        str(font.highlight_color) if font.highlight_color else None,
        bool(font.strike),
        bool(font.subscript),
        bool(font.superscript),
    )


@dataclass(slots=True)
class _RunSpanGroup:
    runs: list[Any]
    rpr_xml: Any | None
    text: str


@dataclass(slots=True)
class _ParagraphSlot:
    paragraph: Any
    groups: list[_RunSpanGroup]
    serialized_text: str
    uses_inline_tags: bool
    tab_parts: list[str] | None = None


def _extract_paragraph_slot(paragraph: Any) -> _ParagraphSlot | None:
    """Analyze a `docx.text.paragraph.Paragraph` into translatable run groups.

    Only touches pure-text runs; runs with inline images/drawings are left untouched!
    Preserves tab-separated columns (`\\t`) deterministically by splitting on `\\t` when present,
    so tab-aligned pseudo-tables in Word never lose their tab stops!
    """
    p_el = paragraph._p
    if _paragraph_has_complex_fields(p_el):
        return None

    runs = list(paragraph.runs)
    if not runs:
        return None

    has_special_runs = any(_run_has_non_text_payload(r._r) for r in runs)
    text_runs = [r for r in runs if not _run_has_non_text_payload(r._r)]
    if not text_runs:
        return None

    combined_plain = "".join(r.text for r in text_runs)
    if not is_translatable_segment(combined_plain):
        return None

    # If paragraph uses `\t` tab stops to align columns, preserve exact `\t` structure!
    if "\t" in combined_plain:
        groups = [
            _RunSpanGroup(
                runs=text_runs,
                rpr_xml=copy.deepcopy(text_runs[0]._r.rPr)
                if text_runs[0]._r.rPr is not None
                else None,
                text=combined_plain,
            )
        ]
        return _ParagraphSlot(
            paragraph=paragraph,
            groups=groups,
            serialized_text=combined_plain,
            uses_inline_tags=False,
            tab_parts=combined_plain.split("\t"),
        )

    # Coalesce adjacent text runs with identical visual formatting
    groups = []
    if not has_special_runs:
        for r in text_runs:
            if not r.text:
                continue
            sig = _run_style_signature(r)
            rpr_copy = copy.deepcopy(r._r.rPr) if r._r.rPr is not None else None
            if groups and _run_style_signature(groups[-1].runs[0]) == sig:
                groups[-1].runs.append(r)
                groups[-1].text += r.text
            else:
                groups.append(_RunSpanGroup(runs=[r], rpr_xml=rpr_copy, text=r.text))
    else:
        groups.append(
            _RunSpanGroup(
                runs=text_runs,
                rpr_xml=copy.deepcopy(text_runs[0]._r.rPr)
                if text_runs[0]._r.rPr is not None
                else None,
                text=combined_plain,
            )
        )

    if not groups:
        return None

    uses_inline_tags = len(groups) > 1 and len(groups) <= 8 and not has_special_runs
    if uses_inline_tags:
        serialized = "".join(
            f"<r{idx}>{grp.text}</r{idx}>" for idx, grp in enumerate(groups)
        )
    else:
        serialized = "".join(grp.text for grp in groups)

    return _ParagraphSlot(
        paragraph=paragraph,
        groups=groups,
        serialized_text=serialized,
        uses_inline_tags=uses_inline_tags,
    )


def _apply_translated_slot(slot: _ParagraphSlot, translated: str) -> None:
    """Write translated text back into `slot.paragraph` preserving run formatting."""
    if not slot.uses_inline_tags:
        clean_text = _ANY_RUN_TAG_RE.sub("", translated)
        all_runs = [r for grp in slot.groups for r in grp.runs]
        if not all_runs:
            return
        all_runs[0].text = clean_text
        for extra_run in all_runs[1:]:
            extra_run.text = ""
        return

    # Parse `<rN>...</rN>` pieces (plus any untagged text outside tags)
    pieces: list[tuple[int, str]] = []
    pos = 0
    default_group_idx = max(
        range(len(slot.groups)), key=lambda i: len(slot.groups[i].text)
    )

    for match in _RUN_TAG_TOKEN_RE.finditer(translated):
        if match.start() > pos:
            outside = _ANY_RUN_TAG_RE.sub("", translated[pos : match.start()])
            if outside:
                pieces.append((default_group_idx, outside))
        grp_idx = int(match.group(1))
        if grp_idx >= len(slot.groups):
            grp_idx = default_group_idx
        inner = _ANY_RUN_TAG_RE.sub("", match.group(2))
        if inner:
            pieces.append((grp_idx, inner))
        pos = match.end()

    if pos < len(translated):
        tail = _ANY_RUN_TAG_RE.sub("", translated[pos:])
        if tail:
            pieces.append((default_group_idx, tail))

    if not pieces:
        # Fallback if model stripped all tags
        clean_text = _ANY_RUN_TAG_RE.sub("", translated)
        all_runs = [r for grp in slot.groups for r in grp.runs]
        all_runs[0].text = clean_text
        for extra_run in all_runs[1:]:
            extra_run.text = ""
        return

    # Rebuild pure-text runs cleanly in paragraph order with cloned `<w:rPr>` styles
    p_el = slot.paragraph._p
    for grp in slot.groups:
        for r in grp.runs:
            if r._r.getparent() is p_el:
                p_el.remove(r._r)

    for grp_idx, piece_text in pieces:
        new_run = slot.paragraph.add_run(piece_text)
        template_rpr = slot.groups[grp_idx].rpr_xml
        if template_rpr is not None:
            if new_run._r.rPr is not None:
                new_run._r.remove(new_run._r.rPr)
            new_run._r.insert(0, copy.deepcopy(template_rpr))


def _collect_all_paragraphs(doc: Any) -> list[Any]:
    """Collect every unique Paragraph across body, nested tables, headers/footers, and textboxes."""
    from docx.text.paragraph import Paragraph

    collected: list[Any] = []
    seen_p_elements: set[Any] = set()
    seen_tc_elements: set[Any] = set()

    def _add_paragraph(p: Any) -> None:
        if p._p not in seen_p_elements:
            seen_p_elements.add(p._p)
            collected.append(p)

    def _walk_table(table: Any) -> None:
        for row in table.rows:
            for cell in row.cells:
                if cell._tc in seen_tc_elements:
                    continue
                seen_tc_elements.add(cell._tc)
                for p in cell.paragraphs:
                    _add_paragraph(p)
                for nested in cell.tables:
                    _walk_table(nested)

    # 1. Body paragraphs & tables
    for p in doc.paragraphs:
        _add_paragraph(p)
    for t in doc.tables:
        _walk_table(t)

    # 2. Text boxes / Word shapes inside body (`w:txbxContent // w:p`)
    for p_el in doc.element.body.iter():
        if p_el.tag.rsplit("}", 1)[-1] == "p" and p_el not in seen_p_elements:
            _add_paragraph(Paragraph(p_el, doc))

    # 3. Section headers & footers
    seen_parts: set[Any] = set()
    for section in doc.sections:
        parts = [
            section.header,
            section.first_page_header,
            section.even_page_header,
            section.footer,
            section.first_page_footer,
            section.even_page_footer,
        ]
        for part in parts:
            if part is None or part.is_linked_to_previous:
                continue
            if part._element in seen_parts:
                continue
            seen_parts.add(part._element)
            for p in part.paragraphs:
                _add_paragraph(p)
            for t in part.tables:
                _walk_table(t)

    return collected


def _paragraph_to_safe_html(paragraph: Any) -> str:
    """Render a `docx` Paragraph into safe, escaped rich HTML (bold, italic, underline, RGB color, tabs)."""
    parts: list[str] = []
    for run in paragraph.runs:
        txt = run.text or ""
        if not txt:
            continue
        piece = (
            html.escape(txt)
            .replace("\t", '<span class="docx-tab">&emsp;&emsp;</span>')
            .replace("\n", "<br/>")
        )
        if run.font and run.font.color and run.font.color.rgb:
            piece = f'<span style="color:#{run.font.color.rgb}">{piece}</span>'
        if run.underline:
            piece = f"<u>{piece}</u>"
        if run.italic:
            piece = f"<em>{piece}</em>"
        if run.bold:
            piece = f"<strong>{piece}</strong>"
        parts.append(piece)
    return "".join(parts) or html.escape(paragraph.text or "").replace(
        "\t", '<span class="docx-tab">&emsp;&emsp;</span>'
    )


def _resolve_paragraph_alignment(paragraph: Any) -> str:
    """Resolve alignment directly from paragraph OR inherited style hierarchy."""
    align_val = paragraph.alignment
    if align_val is None and paragraph.paragraph_format is not None:
        align_val = paragraph.paragraph_format.alignment

    cur_style = paragraph.style
    visited = 0
    while align_val is None and cur_style is not None and visited < 5:
        visited += 1
        pf = getattr(cur_style, "paragraph_format", None)
        if pf is not None and pf.alignment is not None:
            align_val = pf.alignment
            break
        cur_style = getattr(cur_style, "base_style", None)

    if align_val is not None:
        align_str = str(align_val).upper()
        if "CENTER" in align_str:
            return "center"
        if "RIGHT" in align_str:
            return "right"
        if "JUSTIFY" in align_str or "DISTRIBUTE" in align_str:
            return "justify"
    return "left"


def _paragraph_tag_and_align(paragraph: Any) -> tuple[str, str]:
    style_name = ((paragraph.style and paragraph.style.name) or "").lower()
    if "heading 1" in style_name or style_name == "title":
        tag = "h1"
    elif "heading 2" in style_name or style_name == "subtitle":
        tag = "h2"
    elif "heading" in style_name:
        tag = "h3"
    elif "list" in style_name or "bullet" in style_name:
        tag = "li"
    else:
        tag = "p"
    return tag, _resolve_paragraph_alignment(paragraph)


def _extract_table_col_widths_pct(table: Any) -> list[float]:
    """Compute proportional column widths (%) from `<w:tblGrid>` so preview columns don't collapse left."""
    widths: list[float] = []
    try:
        tbl_grid = table._tbl.tblGrid
        if tbl_grid is not None:
            for grid_col in tbl_grid:
                if grid_col.tag.rsplit("}", 1)[-1] == "gridCol":
                    for attr_k, attr_v in grid_col.attrib.items():
                        if attr_k.rsplit("}", 1)[-1] == "w":
                            widths.append(max(1.0, float(attr_v)))
                            break
    except Exception:
        widths = []

    total = sum(widths)
    if total <= 0 or not widths:
        return []
    return [round((w / total) * 100.0, 2) for w in widths]


def _extract_cell_bg_hex(cell: Any) -> str | None:
    """Read `<w:shd w:fill="RRGGBB"/>` cell shading color if present."""
    try:
        tc_pr = cell._tc.tcPr
        if tc_pr is None:
            return None
        for child in tc_pr:
            if child.tag.rsplit("}", 1)[-1] == "shd":
                for attr_k, attr_v in child.attrib.items():
                    if attr_k.rsplit("}", 1)[-1] == "fill":
                        val = str(attr_v).strip().upper()
                        if len(val) == 6 and val != "AUTO" and all(c in "0123456789ABCDEF" for c in val):
                            return f"#{val.lower()}"
    except Exception:
        pass
    return None


def _build_docx_visual_and_items(
    orig_doc: Any,
    trans_doc: Any,
    slot_index_by_p_order: dict[int, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build structured side-by-side layout JSON + flat segment comparison items from `(orig_doc, trans_doc)`."""
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    layout: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []
    p_counter = 0

    def _next_seg_id() -> int | None:
        nonlocal p_counter
        sid = slot_index_by_p_order.get(p_counter)
        p_counter += 1
        return sid

    def _emit_paragraph_pair(
        op: Any, tp: Any, location: str, *, section_kind: str = "body"
    ) -> dict[str, Any] | None:
        sid = _next_seg_id()
        s_txt = (op.text or "").strip()
        t_txt = (tp.text or "").strip()
        if not s_txt and not t_txt:
            return None
        tag, align = _paragraph_tag_and_align(op)
        if sid is not None:
            items.append(
                {
                    "index": sid,
                    "location": location,
                    "source_text": s_txt,
                    "translated_text": t_txt,
                }
            )
        return {
            "type": "paragraph",
            "section": section_kind,
            "seg_id": sid,
            "tag": tag,
            "align": align,
            "source_html": _paragraph_to_safe_html(op),
            "translated_html": _paragraph_to_safe_html(tp),
        }

    def _emit_table_pair(ot: Any, tt: Any, location_prefix: str) -> dict[str, Any]:
        rows_out: list[list[dict[str, Any]]] = []
        col_widths = _extract_table_col_widths_pct(ot)
        seen_orig_tc: set[Any] = set()
        total_rows = min(len(ot.rows), len(tt.rows))

        for r_zero in range(total_rows):
            orow = ot.rows[r_zero]
            trow = tt.rows[r_zero]
            row_cells: list[dict[str, Any]] = []
            max_cols = min(len(orow.cells), len(trow.cells))
            c_idx = 0

            while c_idx < max_cols:
                ocell = orow.cells[c_idx]
                tcell = trow.cells[c_idx]

                # Horizontal colspan within current row
                colspan = 1
                while (
                    c_idx + colspan < max_cols
                    and orow.cells[c_idx + colspan]._tc is ocell._tc
                ):
                    colspan += 1

                if ocell._tc not in seen_orig_tc:
                    seen_orig_tc.add(ocell._tc)
                    # Compute vertical rowspan across subsequent rows so cells below don't shift left!
                    rowspan = 1
                    while (
                        r_zero + rowspan < total_rows
                        and c_idx < len(ot.rows[r_zero + rowspan].cells)
                        and ot.rows[r_zero + rowspan].cells[c_idx]._tc is ocell._tc
                    ):
                        rowspan += 1

                    cell_blocks: list[dict[str, Any]] = []
                    first_sid: int | None = None
                    for op, tp in zip(ocell.paragraphs, tcell.paragraphs):
                        p_obj = _emit_paragraph_pair(
                            op, tp, f"{location_prefix} • Hàng {r_zero + 1}"
                        )
                        if p_obj is not None:
                            if first_sid is None and p_obj["seg_id"] is not None:
                                first_sid = p_obj["seg_id"]
                            cell_blocks.append(p_obj)
                    for nested_o, nested_t in zip(ocell.tables, tcell.tables):
                        nested_tbl = _emit_table_pair(
                            nested_o, nested_t, f"{location_prefix} • Bảng con"
                        )
                        if nested_tbl["rows"]:
                            cell_blocks.append(nested_tbl)

                    width_pct: float | None = None
                    if col_widths and c_idx < len(col_widths):
                        width_pct = round(
                            sum(col_widths[c_idx : min(len(col_widths), c_idx + colspan)]),
                            2,
                        )

                    row_cells.append(
                        {
                            "colspan": colspan,
                            "rowspan": rowspan,
                            "width_pct": width_pct,
                            "bg_hex": _extract_cell_bg_hex(ocell),
                            "seg_id": first_sid,
                            "blocks": cell_blocks,
                        }
                    )
                c_idx += colspan
            # Even if all cells in a row are vertically spanned from above, keep an empty `<tr></tr>`
            rows_out.append(row_cells)
        return {"type": "table", "col_widths": col_widths, "rows": rows_out}

    # 1. Primary section header (if non-empty)
    if orig_doc.sections and trans_doc.sections:
        oh = orig_doc.sections[0].header
        th = trans_doc.sections[0].header
        if oh and th and not oh.is_linked_to_previous:
            for op, tp in zip(oh.paragraphs, th.paragraphs):
                p_item = _emit_paragraph_pair(op, tp, "Đầu trang", section_kind="header")
                if p_item is not None:
                    layout.append(p_item)

    # 2. Document body children in exact reading order (paragraphs & tables interleaved!)
    orig_children = [
        child
        for child in orig_doc.element.body
        if child.tag.rsplit("}", 1)[-1] in {"p", "tbl"}
    ]
    trans_children = [
        child
        for child in trans_doc.element.body
        if child.tag.rsplit("}", 1)[-1] in {"p", "tbl"}
    ]
    tbl_num = 0
    para_num = 0
    for o_el, t_el in zip(orig_children, trans_children):
        kind = o_el.tag.rsplit("}", 1)[-1]
        if kind == "p":
            para_num += 1
            p_item = _emit_paragraph_pair(
                Paragraph(o_el, orig_doc),
                Paragraph(t_el, trans_doc),
                f"Đoạn {para_num}",
            )
            if p_item is not None:
                layout.append(p_item)
        elif kind == "tbl":
            tbl_num += 1
            t_item = _emit_table_pair(
                Table(o_el, orig_doc),
                Table(t_el, trans_doc),
                f"Bảng {tbl_num}",
            )
            if t_item["rows"]:
                layout.append(t_item)

    # 3. Primary section footer (if non-empty)
    if orig_doc.sections and trans_doc.sections:
        of = orig_doc.sections[0].footer
        tf = trans_doc.sections[0].footer
        if of and tf and not of.is_linked_to_previous:
            for op, tp in zip(of.paragraphs, tf.paragraphs):
                p_item = _emit_paragraph_pair(op, tp, "Chân trang", section_kind="footer")
                if p_item is not None:
                    layout.append(p_item)

    return layout, items


def _page_sized_parts(
    slices: list[tuple[int, int]], segments: list[str], *, page_chars: int = 2000
) -> list[tuple[int, int]]:
    """Cut the paragraphs into `(first, last)` runs holding about one page of text."""
    parts: list[tuple[int, int]] = []
    first, size = 0, 0
    for index, (start, end) in enumerate(slices):
        # A CJK character carries roughly as much as two Latin letters
        size += sum(len(s) + len(_CJK_RE.findall(s)) for s in segments[start:end])
        if size >= page_chars:
            parts.append((first, index))
            first, size = index + 1, 0
    if first < len(slices):
        parts.append((first, len(slices) - 1))
    return parts


async def translate_docx_bytes(
    file_bytes: bytes,
    *,
    filename: str,
    batch_translator: BatchSegmentTranslator,
    source_lang: SourceLang = "auto",
    target_lang: TargetLang = "vi",
    mode: TranslationMode = "public",
    internal_model: str | None = None,
    tone: str | None = None,
    is_confidential: bool = False,
    glossary: dict[str, str] | None = None,
    do_not_translate: list[str] | None = None,
    progress_cb: ProgressCallback | None = None,
    on_layout: Callable[[list[dict[str, Any]]], None] | None = None,
    on_segments: Callable[[list[dict[str, Any]]], None] | None = None,
) -> tuple[bytes, str, BatchTranslationStats, list[dict[str, Any]], list[dict[str, Any]]]:
    """Translate a `.docx` or `.doc` file preserving full structure and return preview + comparison data.

    Word files have no fixed pages, so the text goes through in parts of about one page:
    `on_layout` gets the untranslated preview first, `on_segments` each translated part.
    """
    from docx import Document

    lower_name = filename.lower()
    if file_bytes.startswith(_OLE_DOC_MAGIC) or (
        lower_name.endswith(".doc") and not file_bytes.startswith(_ZIP_MAGIC)
    ):
        file_bytes = convert_legacy_doc_to_docx(file_bytes)

    try:
        orig_doc = Document(io.BytesIO(file_bytes))
        doc = Document(io.BytesIO(file_bytes))
    except Exception as exc:
        raise DocumentFormatError(
            "Không đọc được cấu trúc file Word. Vui lòng kiểm tra file .docx không bị hỏng hoặc đặt mật khẩu."
        ) from exc

    paragraphs = _collect_all_paragraphs(doc)
    slots: list[_ParagraphSlot] = []
    slot_paragraphs: list[Any] = []
    slot_id_by_p_el: dict[Any, int] = {}
    for p in paragraphs:
        slot = _extract_paragraph_slot(p)
        if slot is not None:
            slots.append(slot)
            slot_paragraphs.append(p)
            slot_id_by_p_el[p._p] = len(slots)

    if not slots:
        raise DocumentFormatError(
            "Không tìm thấy nội dung văn bản nào cần dịch trong file Word này."
        )

    # Flatten segments for batch translation — splitting tab-separated lines on `\t`
    # so `\t` tab stops in Word are 100% preserved and columns never collapse left!
    source_segments: list[str] = []
    slot_segment_slices: list[tuple[int, int]] = []
    for s in slots:
        start_i = len(source_segments)
        if s.tab_parts is not None:
            source_segments.extend(s.tab_parts)
        else:
            source_segments.append(s.serialized_text)
        slot_segment_slices.append((start_i, len(source_segments)))

    tone = resolve_document_tone(
        tone, target_lang, [_ANY_RUN_TAG_RE.sub("", s) for s in source_segments]
    )
    # Map sequential walkthrough order in `_build_docx_visual_and_items` to 1-indexed segment IDs
    from docx.table import Table

    walk_order_els: list[Any] = []

    def _walk_table_p_els(tbl_obj: Any) -> None:
        seen_tc: set[Any] = set()
        for row in tbl_obj.rows:
            for cell in row.cells:
                if cell._tc not in seen_tc:
                    seen_tc.add(cell._tc)
                    for p in cell.paragraphs:
                        walk_order_els.append(p._p)
                    for nested_tbl in cell.tables:
                        _walk_table_p_els(nested_tbl)

    if doc.sections and doc.sections[0].header and not doc.sections[0].header.is_linked_to_previous:
        for p in doc.sections[0].header.paragraphs:
            walk_order_els.append(p._p)
    for child in doc.element.body:
        k = child.tag.rsplit("}", 1)[-1]
        if k == "p":
            walk_order_els.append(child)
        elif k == "tbl":
            _walk_table_p_els(Table(child, doc))
    if doc.sections and doc.sections[0].footer and not doc.sections[0].footer.is_linked_to_previous:
        for p in doc.sections[0].footer.paragraphs:
            walk_order_els.append(p._p)

    slot_index_by_p_order = {
        order_idx: slot_id_by_p_el[p_el]
        for order_idx, p_el in enumerate(walk_order_els)
        if p_el in slot_id_by_p_el
    }
    if on_layout is not None:
        on_layout(_build_docx_visual_and_items(orig_doc, doc, slot_index_by_p_order)[0])

    plain_segments = [_ANY_RUN_TAG_RE.sub("", s) for s in source_segments]
    context = DocumentContext(text="\n".join(s for s in plain_segments if s.strip()))
    stats: BatchTranslationStats | None = None
    done_before = 0

    async def _progress(done: int, total: int, stage: str) -> None:
        if progress_cb is not None:
            # Segments of the later parts are not deduplicated yet, so the total is an upper bound
            later = len(source_segments) - part_end
            result = progress_cb(done_before + done, done_before + total + later, stage)
            if asyncio.iscoroutine(result):
                await result

    for first, last in _page_sized_parts(slot_segment_slices, plain_segments):
        part_start, part_end = slot_segment_slices[first][0], slot_segment_slices[last][1]
        translated_segments, part = await batch_translator.translate_segments(
            source_segments[part_start:part_end],
            source_lang=source_lang,
            target_lang=target_lang,
            mode=mode,
            internal_model=internal_model,
            tone=tone,
            is_confidential=is_confidential,
            glossary=glossary,
            do_not_translate=do_not_translate,
            progress_cb=_progress,
            context=context,
        )
        done_before += part.unique_segments
        stats = merge_stats(stats, part)

        for index in range(first, last + 1):
            s_start, s_end = (edge - part_start for edge in slot_segment_slices[index])
            if slots[index].tab_parts is not None:
                rejoined = "\t".join(translated_segments[s_start:s_end])
                _apply_translated_slot(slots[index], rejoined)
            else:
                _apply_translated_slot(slots[index], translated_segments[s_start])
        if on_segments is not None:
            on_segments(
                [
                    {"index": n + 1, "html": _paragraph_to_safe_html(slot_paragraphs[n])}
                    for n in range(first, last + 1)
                ]
            )
            await asyncio.sleep(0)

    docx_layout, comparison_items = _build_docx_visual_and_items(
        orig_doc, doc, slot_index_by_p_order
    )

    out_buf = io.BytesIO()
    doc.save(out_buf)
    return out_buf.getvalue(), ".docx", stats, docx_layout, comparison_items
