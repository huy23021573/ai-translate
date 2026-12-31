"""Dịch PDF giữ nguyên bố cục, dựa trên PyMuPDF (`pymupdf`).

Những gì được giữ:
- Lưới bảng và bố cục nhiều cột: tách ô bằng `page.find_tables()`, đường kẻ
  (`page.get_drawings()`) và khoảng trống giữa các span trong dòng,
  để các cột cạnh nhau KHÔNG BAO GIỜ dính vào nhau hay dồn sang trái
- Căn lề ô và tiêu đề (`left`, `center`, `right`) tính theo ô bảng hoặc lề trang
- Đường viền, màu nền, biểu đồ, hình vector và ảnh
  (`PDF_REDACT_IMAGE_NONE` + `PDF_REDACT_LINE_ART_NONE` với `fill=False`)
- Cỡ chữ chính, đậm/nghiêng, kiểu font có chân/không chân/đơn cách và màu chữ
- Hiển thị đủ chữ của mọi ngôn ngữ được hỗ trợ, giữ cỡ chữ gốc, dài thì xuống dòng
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import (
    Callable,
)
from dataclasses import (
    dataclass,
    replace,
)
from types import (
    SimpleNamespace,
)
from typing import (
    Any,
)

from app.core.config import (
    PaddleLayoutSettings,
)
from app.documents.batch_translator import (
    BatchSegmentTranslator,
    BatchTranslationStats,
    DocumentContext,
    ProgressCallback,
    is_translatable_segment,
    merge_stats,
)
from app.documents.docx_translator import (
    DocumentFormatError,
)
from app.documents.inline_math import (
    InlineMath,
    keep_note_marks,
    reattach,
    restore,
    same_tokens,
    shift_tokens,
)
from app.documents.inline_tags import (
    bold_pieces,
    close_tags,
    strip_tags,
)
from app.documents.options import (
    TranslationOptions,
)
from app.documents.paddle_layout import (
    PaddleLayoutRegion,
    detect_page_layout_sync,
    render_page_rgb_array,
)
from app.documents.page_text import (
    read_page_text,
)
from app.documents.pdf_draw import (
    _draw_translated_page,
)
from app.documents.pdf_fonts import (
    _build_font_archive,
    _join_lines_smart,
)
from app.documents.pdf_lines import (
    _BULLET_START_RE,
)
from app.documents.pdf_slots import (
    _extract_page_slots,
    _note_pictures,
    _PdfTextSlot,
    _slots_from_scan,
    face_right,
)
from app.documents.pdf_upright import (
    make_upright,
    turn_norm_rect,
)
from app.documents.scanned_page import (
    SCAN_DPI,
    read_scanned_page,
)
from app.models.schemas import (
    SourceLang,
)
from app.pipeline.academic import (
    is_academic,
    reference_flags,
    resolve_document_tone,
)
from app.pipeline.scripts import (
    RTL_LANGS,
)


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
    original_height: float
    boxes: list[PdfSlotBox]


_SENTENCE_END_RE = re.compile(r"[.!?。！？．:：]\W*$")


_CAPTION_RE = re.compile(r"^\s*(?:表|図|表格|图|표|그림|Table|Figure|Fig\.)\s*\d", re.IGNORECASE)


_HEADING_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*[.\s\u3000]|[A-Z][.\s\u3000])\s*\S{1,30}$")


def _plan_reading_order(
    slots: list[_PdfTextSlot], page_widths: list[float], body_size: float | None = None
) -> list[list[int]]:
    """Xếp các khung theo từng cột và nối câu bị ngắt do sang cột hoặc sang trang.

    Mỗi nhóm trả về gồm các khung được dịch chung thành một đoạn.
    """

    def _column(i: int) -> int:
        rect, width = slots[i].redact_rect, page_widths[slots[i].page_index]
        return 1 if rect.x0 >= width * 0.47 and rect.width < width * 0.55 else 0

    order = sorted(
        range(len(slots)),
        key=lambda i: (slots[i].page_index, _column(i), slots[i].redact_rect.y0),
    )
    # Tên bài và dòng tác giả trải qua hai cột thì đứng trước hai cột bên dưới
    for page in {s.page_index for s in slots}:
        ids = [i for i in order if slots[i].page_index == page]
        spanning = [
            i for i in ids
            if slots[i].redact_rect.x0 < page_widths[page] * 0.45
            and slots[i].redact_rect.x1 > page_widths[page] * 0.55
        ]
        if spanning and any(_column(i) for i in ids):
            top = min(slots[i].redact_rect.y0 for i in spanning)
            bottom = max(
                (slots[i].redact_rect.y1 for i in spanning
                 if slots[i].redact_rect.y0 < top + 0.35 * page_widths[page]),
                default=top,
            )
            header = [i for i in ids if slots[i].redact_rect.y0 < bottom]
            start = order.index(ids[0])
            header.sort(key=lambda i: (slots[i].redact_rect.y0, slots[i].redact_rect.x0))
            order[start : start + len(ids)] = header + [i for i in ids if i not in header]

    if body_size is None:
        sizes: dict[float, int] = {}
        for slot in slots:
            key = round(slot.font_size * 2) / 2
            sizes[key] = sizes.get(key, 0) + len(slot.text)
        body_size = max(sizes, key=lambda k: sizes[k], default=0.0)
    in_references = dict(zip(order, reference_flags([slots[i].text for i in order])))

    def _is_body(i: int) -> bool:
        slot = slots[i]
        return (
            abs(slot.font_size - body_size) <= 0.6
            and not in_references[i]
            and not slot.in_table
            and not _CAPTION_RE.match(slot.text)
        )

    def _is_wide(i: int) -> bool:
        return slots[i].redact_rect.width >= page_widths[slots[i].page_index] * 0.28

    # Đoạn văn cuối và đoạn văn đầu của mỗi cột, theo thứ tự đọc
    columns: list[list[int]] = []
    previous_key: tuple[int, int] | None = None
    for i in order:
        key = (slots[i].page_index, _column(i))
        if key != previous_key:
            columns.append([])
            previous_key = key
        if _is_body(i):
            columns[-1].append(i)
    follower: dict[int, int] = {}
    filled = [c for c in columns if c]
    for current, following in zip(filled, filled[1:]):
        tail = next((i for i in reversed(current) if _is_wide(i)), None)
        # Phần ngắn có thể là cuối câu; nếu không thì đó là nhãn nằm cạnh đoạn văn
        head = next(
            (i for i in following if _is_wide(i) or _SENTENCE_END_RE.search(slots[i].text)),
            following[0],
        )
        if (
            tail is None
            or len(slots[tail].text) < 40
            or _SENTENCE_END_RE.search(slots[tail].text)
            or slots[head].is_bold != slots[tail].is_bold
            or _HEADING_RE.match(slots[head].text)
            or _BULLET_START_RE.match(slots[head].text)
            or len(slots[head].text) < 6
        ):
            continue
        follower[tail] = head

    groups: list[list[int]] = []
    joined = set(follower.values())
    for i in order:
        if i in joined:
            continue
        group = [i]
        while group[-1] in follower:
            group.append(follower[group[-1]])
        groups.append(group)
    return groups


def _split_by_lengths(text: str, lengths: list[int]) -> list[str]:
    """Chia một bản dịch vào các khung theo tỉ lệ độ dài của chữ gốc."""
    parts: list[str] = []
    rest = text.strip()
    for k in range(len(lengths) - 1):
        target = round(len(rest) * lengths[k] / max(1, sum(lengths[k:])))
        cuts = [m.start() for m in re.finditer(r"\s", rest)]
        cut = min(cuts, key=lambda c: abs(c - target), default=target)
        parts.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    return [*parts, rest]


@dataclass(slots=True)
class _TextLayer:
    """Những gì biết được khi xem nhanh chữ có sẵn của cả file, trước khi phân tích từng trang."""

    paragraphs: list[str]
    lines: list[str]
    body_size: float
    has_scans: bool


async def _read_text_layer(doc: Any) -> _TextLayer:
    paragraphs: list[str] = []
    lines: list[str] = []
    sizes: dict[float, int] = {}
    has_scans = False
    for page in doc:
        page_has_text = False
        for block in read_page_text(page).get("blocks") or []:
            wrapped: list[str] = []
            bottom = 0.0
            for line in block.get("lines") or []:
                spans = line.get("spans") or []
                text = "".join(sp.get("text") or "" for sp in spans).strip()
                if not text:
                    continue
                page_has_text = True
                lines.append(text)
                # Chữ nằm cạnh dòng trước là một ô bảng khác: số liệu của các ô cạnh nhau
                # không được đọc liền thành số điện thoại
                _, y0, _, y1 = line["bbox"]
                if wrapped and (y0 + y1) / 2 < bottom:
                    paragraphs.append(_join_lines_smart(wrapped))
                    wrapped = []
                bottom = y1
                if not is_translatable_segment(text):
                    # Địa chỉ hay con số đứng một mình không được gửi đi, nhưng có thể là phần cuối của đoạn trên
                    if wrapped:
                        paragraphs.append(_join_lines_smart([*wrapped, text]))
                    wrapped = []
                    continue
                wrapped.append(text)
                for sp in spans:
                    size = round(float(sp.get("size") or 0) * 2) / 2
                    sizes[size] = sizes.get(size, 0) + len(sp.get("text") or "")
            if wrapped:
                paragraphs.append(_join_lines_smart(wrapped))
        has_scans = has_scans or (not page_has_text and bool(page.get_images()))
        await asyncio.sleep(0)  # cho các yêu cầu khác chạy xen giữa các trang
    return _TextLayer(paragraphs, lines, max(sizes, key=lambda k: sizes[k], default=0.0), has_scans)


async def _analyse_page(
    page: Any, page_index: int, settings: PaddleLayoutSettings | None, source_lang: SourceLang
) -> list[_PdfTextSlot]:
    import pymupdf

    layout_regions: list[PaddleLayoutRegion] = []
    if settings is not None:
        # PyMuPDF không dùng được từ nhiều luồng: trang được vẽ ở đây, chỉ các model chạy trong luồng riêng
        pre_rendered = render_page_rgb_array(page, settings.render_dpi)
        frame = SimpleNamespace(rect=pymupdf.Rect(page.rect))
        layout_regions = await asyncio.to_thread(
            detect_page_layout_sync, frame, settings, pre_rendered=pre_rendered
        )
        # Chỉ chạy PaddleOCR đầy đủ khi trang không có chữ nào (PDF scan)
        if settings.ocr_scanned_pdf and not (page.get_text("text") or "").strip():
            sharp = render_page_rgb_array(page, SCAN_DPI)
            scanned = await asyncio.to_thread(
                read_scanned_page, frame.rect, settings, source_lang, sharp
            )
            if not scanned.lines:
                return []
            slots = _slots_from_scan(frame.rect, page_index, scanned, layout_regions)
            _note_pictures(slots, layout_regions, frame.rect)
            return slots
    slots = _extract_page_slots(page, page_index, layout_regions=layout_regions)
    _note_pictures(slots, layout_regions, page.rect)
    return slots


def _norm_rect(rect: Any, frame: Any) -> tuple[float, float, float, float]:
    """`(trái, trên, rộng, cao)` của `rect` theo tỉ lệ của trang."""
    pw, ph = max(1.0, float(frame.width)), max(1.0, float(frame.height))
    return (
        round(max(0.0, (rect.x0 - frame.x0) / pw), 4),
        round(max(0.0, (rect.y0 - frame.y0) / ph), 4),
        round(min(1.0, rect.width / pw), 4),
        round(min(1.0, rect.height / ph), 4),
    )


def _block_preview(
    slot: _PdfTextSlot, text: str, math: list[InlineMath], frame: Any
) -> dict[str, Any]:
    """Những gì giao diện cần để đặt một khối đã dịch lên trang gốc."""
    return {
        "page_number": slot.page_index + 1,
        "cover": list(_norm_rect(slot.redact_rect, frame)),
        "rect": list(_norm_rect(slot.insert_rect, frame)),
        "text": restore(strip_tags(text).strip(), math, markup=False),
        "pieces": [
            [restore(piece, math, markup=False), bold] for piece, bold in bold_pieces(text.strip())
        ],
        "font_size": round(slot.font_size / max(1.0, float(frame.width)), 5),
        "bold": slot.is_bold,
        "italic": slot.is_italic,
        "align": slot.align,
        "underlined": slot.underlined,
        "indent": round(slot.indent / max(1.0, float(frame.width)), 5),
    }


def _page_meta(
    page: Any,
    page_index: int,
    first_index: int,
    items: list[tuple[_PdfTextSlot, str, list[InlineMath]]],
    original_frame: Any | None = None,
    turn: int = 0,
) -> PdfPageMeta:
    """`original_frame` là khung trang gốc, vì trang dịch có thể đã dài ra.

    `turn` là góc sẽ đặt lại cho trang: vị trí được tính theo trang lúc người dùng xem.
    """
    frame = page.rect
    original_frame = original_frame or frame
    width, height = float(frame.width), float(frame.height)
    original_height = float(original_frame.height)
    if turn in (90, 270):
        # Trang nằm ngang dài ra theo bề rộng; giao diện chỉ cần đúng tỉ lệ của trang gốc
        original_height = height / original_height * width
        width, height = height, width
    return PdfPageMeta(
        page_number=page_index + 1,
        width=round(width, 2),
        height=round(height, 2),
        original_height=round(original_height, 2),
        boxes=[
            PdfSlotBox(
                index=index,
                page_number=page_index + 1,
                orig_norm_rect=turn_norm_rect(_norm_rect(slot.redact_rect, original_frame), turn),
                trans_norm_rect=turn_norm_rect(_norm_rect(slot.insert_rect, frame), turn),
                source_text=restore(slot.text.strip(), slot.math, markup=False),
                translated_text=restore(strip_tags(text).strip(), math, markup=False),
            )
            for index, (slot, text, math) in enumerate(items, start=first_index)
        ],
    )


def _single_page_pdf(doc: Any, page_index: int) -> bytes:
    import pymupdf

    with pymupdf.open() as single:
        single.insert_pdf(doc, from_page=page_index, to_page=page_index)
        return single.tobytes(garbage=1, deflate=True)


async def translate_pdf_bytes(
    file_bytes: bytes,
    *,
    batch_translator: BatchSegmentTranslator,
    options: TranslationOptions | None = None,
    paddle_settings: PaddleLayoutSettings | None = None,
    progress_cb: ProgressCallback | None = None,
    on_layout: Callable[[list[PdfPageMeta]], None] | None = None,
    on_page: Callable[[PdfPageMeta, bytes], None] | None = None,
    on_blocks: Callable[[list[dict[str, Any]]], None] | None = None,
) -> tuple[bytes, str, BatchTranslationStats, list[PdfPageMeta]]:
    """Dịch PDF tại chỗ, giữ bố cục, bảng, hình vẽ, ảnh và kiểu chữ.

    Các trang xong lần lượt: `on_layout` nhận các trang trống lúc đầu, `on_page` nhận từng trang đã
    dịch kèm file PDF một trang, trong khi các trang sau vẫn đang được phân tích.
    `on_blocks` nhận các khối đã dịch của trang trước khi trang được vẽ lại.
    """
    import pymupdf

    options = options or TranslationOptions()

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

    # Trang được đọc từ bản sao chưa sửa, còn trang đã dịch thì vẽ lại trong `doc`
    source = pymupdf.open(stream=file_bytes, filetype="pdf")
    settings = paddle_settings if paddle_settings is not None and paddle_settings.enabled else None
    page_total = len(doc)
    one_at_a_time = asyncio.Lock()

    async def _analyse(page_index: int) -> list[_PdfTextSlot]:
        async with one_at_a_time:
            return await _analyse_page(source[page_index], page_index, settings, options.source_lang)

    analyses: list[asyncio.Task[list[_PdfTextSlot]]] = []
    try:
        if on_layout is not None:
            on_layout([_page_meta(page, i, 1, []) for i, page in enumerate(doc)])
        turns = [make_upright(doc, i) for i in range(page_total)]
        for i in range(page_total):
            make_upright(source, i)
        layer = await _read_text_layer(source)
        analyses = [asyncio.create_task(_analyse(i)) for i in range(page_total)]
        paragraphs, lines = layer.paragraphs, layer.lines
        if layer.has_scans and settings is not None and settings.ocr_scanned_pdf:
            # Kiểm tra riêng tư cần chữ của mọi trang, mà bản scan chỉ có chữ sau khi OCR
            read = [slot.text for page_slots in await asyncio.gather(*analyses) for slot in page_slots]
            paragraphs = [*paragraphs, *read]
            lines = [*lines, *(line for text in read for line in text.split("\n"))]

        options = replace(
            options, tone=resolve_document_tone(options.tone, options.target_lang, lines)
        )
        academic = is_academic(options.tone, options.target_lang)
        page_widths = [float(page.rect.width) for page in doc]
        context = DocumentContext(text="\n\n".join(paragraphs))
        archive = _build_font_archive(options.target_lang)
        stats: BatchTranslationStats | None = None
        page_metas: list[PdfPageMeta] = []
        all_slots: list[_PdfTextSlot] = []
        page_starts: list[int] = []
        planned: set[int] = set()
        translated: dict[int, tuple[str, list[InlineMath]]] = {}
        done_before = 0

        async def _progress(done: int, total: int, stage: str) -> None:
            if progress_cb is not None:
                result = progress_cb(done_before + done, done_before + total, stage)
                if asyncio.iscoroutine(result):
                    await result

        for p_idx in range(page_total):
            # Câu cuối của một trang bài báo có thể nối tiếp ở đầu trang sau
            last_needed = min(page_total - 1, p_idx + 1) if academic else p_idx
            while len(page_starts) <= last_needed:
                page_slots = await analyses[len(page_starts)]
                if options.target_lang in RTL_LANGS:
                    face_right(page_slots, source[len(page_starts)])
                page_starts.append(len(all_slots))
                all_slots.extend(page_slots)

            order = (
                _plan_reading_order(all_slots, page_widths, layer.body_size or None)
                if academic
                else [[i] for i in range(page_starts[p_idx], len(all_slots))]
            )
            groups: list[list[int]] = []
            for planned_group in order:
                group = [i for i in planned_group if i not in planned]
                if group and all_slots[group[0]].page_index <= p_idx:
                    groups.append(group)
                    planned.update(group)

            if groups:
                source_segments: list[str] = []
                group_math: list[list[InlineMath]] = []
                for group in groups:
                    texts: list[str] = []
                    math: list[InlineMath] = []
                    for i in group:
                        texts.append(shift_tokens(all_slots[i].tagged_text, len(math)))
                        math = math + all_slots[i].math
                    source_segments.append(_join_lines_smart(texts) if len(texts) > 1 else texts[0])
                    group_math.append(math)

                def _pieces(group: list[int], text: str) -> list[str]:
                    if len(group) == 1:
                        return [text]
                    return close_tags(
                        _split_by_lengths(text, [len(all_slots[i].text) for i in group])
                    )

                def _show_group(
                    g: int,
                    text: str,
                    groups: list[list[int]] = groups,
                    group_math: list[list[InlineMath]] = group_math,
                    sources: list[str] = source_segments,
                ) -> None:
                    if not same_tokens(sources[g], text):
                        return  # Được dịch lại ở bên dưới
                    blocks = [
                        _block_preview(
                            all_slots[i], piece, group_math[g], source[all_slots[i].page_index].rect
                        )
                        for i, piece in zip(groups[g], _pieces(groups[g], text))
                        if strip_tags(piece).strip() != all_slots[i].text.strip()
                        # Khối xem trước là chữ ngang, không đặt được lên trang còn nằm ngang
                        and not turns[all_slots[i].page_index]
                    ]
                    if blocks:
                        on_blocks(blocks)

                translated_groups, part = await batch_translator.translate_segments(
                    source_segments,
                    options=options,
                    progress_cb=_progress,
                    segment_cb=_show_group if on_blocks is not None else None,
                    context=context,
                )
                # Khi model làm mất mã công thức, câu được dịch lại với công thức viết thẳng ra
                broken = [
                    g for g, (src, out) in enumerate(zip(source_segments, translated_groups))
                    if not same_tokens(src, out)
                ]
                if broken:
                    retried, _ = await batch_translator.translate_segments(
                        [restore(source_segments[g], group_math[g], markup=False) for g in broken],
                        # Phần còn lại của tài liệu có thể riêng tư dù các câu này thì không
                        options=replace(
                            options,
                            is_confidential=options.is_confidential or part.privacy_level == "private",
                        ),
                    )
                    for g, text in zip(broken, retried):
                        translated_groups[g] = keep_note_marks(
                            source_segments[g], reattach(text, group_math[g]), group_math[g]
                        )
                if part is not None:
                    done_before += part.unique_segments
                    stats = merge_stats(stats, part)

                for group, group_text, math in zip(groups, translated_groups, group_math):
                    for i, piece in zip(group, _pieces(group, group_text)):
                        translated[i] = (piece, math)

            start = page_starts[p_idx]
            end = page_starts[p_idx + 1] if p_idx + 1 < len(page_starts) else len(all_slots)
            items = [(all_slots[i], *translated[i]) for i in range(start, end)]
            _draw_translated_page(
                doc[p_idx],
                items,
                target_lang=options.target_lang,
                archive=archive,
                original=source[p_idx],
            )
            turn = turns[p_idx]
            meta = _page_meta(doc[p_idx], p_idx, start + 1, items, source[p_idx].rect, turn)
            if turn:
                doc[p_idx].set_rotation(turn)
            page_metas.append(meta)
            if on_page is not None:
                on_page(meta, _single_page_pdf(doc, p_idx))
                await asyncio.sleep(0)

        if not all_slots:
            raise DocumentFormatError(
                "Không tìm thấy văn bản nào trong file PDF này (trang trắng hoặc ảnh mờ không thể nhận diện chữ)."
            )
        out_bytes = doc.tobytes(garbage=3, deflate=True)
        return out_bytes, ".pdf", stats, page_metas
    finally:
        for task in analyses:
            task.cancel()
        await asyncio.gather(*analyses, return_exceptions=True)
        source.close()
        doc.close()


def render_pdf_page_png(pdf_bytes: bytes, page_number: int, *, dpi: int = 144) -> bytes:
    """Vẽ trang `page_number` (đếm từ 1) của `pdf_bytes` thành PNG để đối chiếu."""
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
