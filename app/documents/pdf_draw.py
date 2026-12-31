"""Xóa chữ gốc và đặt bản dịch vào trang PDF."""

from __future__ import annotations

import html
import unicodedata
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

from app.documents.inline_math import (
    MATH_TOKEN_RE,
    InlineMath,
    restore,
)
from app.documents.inline_tags import (
    bold_pieces,
    strip_tags,
)
from app.documents.math_pictures import (
    add_pictures,
    image_bars,
    picture_areas,
)
from app.documents.outline_text import (
    outline_width,
    restore_outline_width,
)
from app.documents.page_reflow import (
    TextBox,
    apply_plan,
    is_slanted,
    plan_without_overlap,
    read_pictures,
)
from app.documents.page_text import (
    find_erased_letters,
    restore_watermark,
)
from app.documents.pdf_fonts import (
    _compact_character_maps,
    _css_font_family,
    _font_face_css,
    _measuring_font,
    line_heights,
)
from app.documents.pdf_links import (
    attach_links,
    detach_links,
    place_links,
)
from app.documents.pdf_slots import (
    _PdfTextSlot,
)
from app.documents.pdf_tables import (
    _extract_ruled_segments,
    _short_rules,
)
from app.documents.word_breaks import (
    BREAK,
    mark_breaks,
)
from app.pipeline.scripts import (
    COMPLEX_LANGS,
    RTL_LANGS,
    UNSPACED_LANGS,
)


def _top_room(slot: _PdfTextSlot, target_lang: str) -> float:
    """Chỗ trống phía trên cho dấu của chữ Thái, Hindi...: chúng nhô khỏi dòng và sẽ bị khung cắt mất."""
    return slot.font_size * 0.6 if target_lang in COMPLEX_LANGS else 0.0


def _slot_markup(
    slot: _PdfTextSlot, translated_text: str, math: list[InlineMath], target_lang: str
) -> tuple[str, Callable[[float], str]]:
    """HTML của đoạn dịch và hàm tạo CSS theo khoảng cách dòng."""
    def _words(piece: str) -> str:
        return html.escape(mark_breaks(piece, target_lang))

    markup = "".join(
        f"<b>{_words(piece)}</b>" if bold else _words(piece)
        for piece, bold in bold_pieces(translated_text.strip())
    ).replace("\n", "<br/>")
    markup = restore(markup, math, markup=True)
    if slot.is_bold:
        markup = f"<b>{markup}</b>"
    if slot.is_italic:
        markup = f"<i>{markup}</i>"

    side, align = "left", slot.align
    if target_lang in RTL_LANGS:
        # Trong khung viết từ phải sang, MuPDF hiểu ngược trái và phải
        side, align = "right", {"left": "right", "right": "left"}.get(align, align)
        markup = f'<div dir="rtl">{markup}</div>'
    faces = _font_face_css(target_lang, slot.font_category)
    family = _css_font_family(target_lang, slot.font_category)

    def _css(line_height: float) -> str:
        return faces + (
            "sub, sup { font-size: 0.68em; } "
            f"body {{ font-family: {family}; "
            f"font-size: {slot.font_size:.1f}pt; "
            f"color: {slot.color_hex}; "
            f"line-height: {line_height}; "
            f"text-align: {align}; "
            f"text-indent: {slot.indent:.1f}pt; "
            f"text-decoration: {'underline' if slot.underlined else 'none'}; "
            "overflow-wrap: break-word; "
            f"margin: 0; padding: {_top_room(slot, target_lang):.2f}pt 0 0 0; padding-{side}: {max(0.0, -slot.indent):.1f}pt; }}"
        )

    return markup, _css


def _widen_box(
    slot: _PdfTextSlot, others: list[Any], still: list[Any], text_area: Any
) -> Any:
    """Khung nới sang khoảng trống hai bên, để từ dài (như email) không bị bẻ đôi."""
    box, old = slot.insert_rect, slot.redact_rect
    most = text_area.width * 0.15
    left = min(most, box.x0 - text_area.x0)
    right = min(most, text_area.x1 - box.x1)
    # Khung bên cạnh cũng có thể nới ra nên mỗi bên được nửa khoảng trống; thứ đứng yên thì không cần chia
    for other, part in [*((o, 0.5) for o in others), *((o, 1.0) for o in still)]:
        beside = other.y1 > box.y0 + 1.0 and other.y0 < box.y1 - 1.0
        # Đoạn văn nới ra sẽ đâm vào cột bên cạnh dù lúc này ngang hàng nó đang là khoảng trống
        columns = min(old.height, other.height) >= slot.font_size * 2.2 and (
            other.x0 >= old.x1 - 1.0 or other.x1 <= old.x0 + 1.0
        )
        if not beside and not columns:
            continue
        if other.x0 >= old.x1 - 1.0:
            right = min(right, old.x1 + (other.x0 - old.x1) * part - 1.0 - box.x1)
        elif other.x1 <= old.x0 + 1.0:
            left = min(left, box.x0 - old.x0 + (old.x0 - other.x1) * part - 1.0)
        else:
            return box
    left, right = max(0.0, left), max(0.0, right)
    if slot.align == "center":
        left = right = min(left, right)
    elif slot.align == "right":
        right = 0.0
    else:
        left = 0.0
    return box + (-left, 0, right, 0)


def _room_for(slot: _PdfTextSlot) -> float:
    """Chiều cao được dùng mà không lấn vào khoảng cách với đoạn bên dưới."""
    if slot.in_table or slot.redact_rect.height < slot.font_size * 1.9:
        return slot.insert_rect.height
    # `redact_rect` rộng hơn chữ 0.5pt, còn khung bên dưới bắt đầu cao hơn chữ của nó 1pt
    own = slot.redact_rect.y1 - 1.5 - slot.insert_rect.y0 - slot.line_pad
    return min(slot.insert_rect.height, own)


def _keep_paragraph_gaps(
    drawn: list[tuple[_PdfTextSlot, float]], fixed: list[tuple[Any, Any]], page_width: float
) -> None:
    """Kéo đoạn văn lên cho khoảng cách với phần phía trên bằng đúng bản gốc.

    Cột bên cạnh dài ra, hoặc đoạn trên dịch ngắn lại, đều làm khoảng cách này rộng thêm.
    `fixed` là các cặp `(khung cũ, khung mới)` của những thứ không dời được.
    """
    placed = list(fixed)
    neighbours = [was for was, _ in fixed] + [slot.redact_rect for slot, _ in drawn]
    for slot, height in sorted(drawn, key=lambda d: d[0].redact_rect.y0):
        old, box = slot.redact_rect, slot.insert_rect
        # Có chữ ngắn ngay bên cạnh (như số mục) thì phải giữ cùng hàng với nó
        beside = any(
            other is not old
            and other.width < page_width * 0.3
            and min(old.y1, other.y1) - max(old.y0, other.y0) > 2.0
            and max(old.x0, other.x0) - min(old.x1, other.x1) < 25.0
            # Bên phải một đoạn nhiều dòng là cột khác, không phải chữ cùng hàng
            and not (other.x0 >= old.x1 - 1.0 and old.height > slot.font_size * 2.2)
            for other in neighbours
        )
        above = [
            (old.y0 - was.y1 + 1.0, now.y1)
            for was, now in placed
            if was.y0 < old.y0
            and was.y1 <= old.y0 + slot.font_size * 0.5
            and min(was.x1, max(old.x1, box.x1)) - max(was.x0, min(old.x0, box.x0)) > 1.0
        ]
        # Khoảng trống lớn thường là chân trang hoặc phần tách riêng, để yên chỗ cũ
        if above and not beside and not slot.in_table and box.width >= page_width * 0.3:
            if min(gap for gap, _ in above) <= slot.font_size * 3:
                # Phần ở xa hơn chỉ cần không bị đè, giữa hai bên còn đoạn khác
                nearest = min(gap for gap, _ in above)
                top = max(bottom + max(0.0, min(gap, nearest)) for gap, bottom in above)
                if top < box.y0:
                    box.y1 -= box.y0 - top
                    box.y0 = top
        bottom = box.y0 + height + slot.line_pad
        placed.append((old, type(old)(box.x0, box.y0, box.x1, bottom)))


def _fit_css(
    markup: str, css: Callable[[float], str], box: Any, archive: Any, room: float,
    heights: tuple[float, float], above: float,
) -> tuple[str, float]:
    """`(css, chiều cao cần)` khi giữ nguyên cỡ chữ; thiếu chỗ thì chỉ thu khoảng cách dòng."""
    import pymupdf

    used, height = "", 0.0
    for line_height in heights:
        used = css(line_height)
        story = pymupdf.Story(markup, user_css=used, archive=archive)
        height = story.place(pymupdf.Rect(0, 0, box.width, 100000))[1][3] - above
        if height <= room:
            break
    return used, height


def _covered_leader(slot: _PdfTextSlot, text: str, target_lang: str) -> Any | None:
    """Phần hàng chấm dẫn bị bản dịch che, ước theo độ dài chữ."""
    import pymupdf

    plain = unicodedata.normalize("NFD", MATH_TOKEN_RE.sub("00", strip_tags(text)))
    plain = "".join(c for c in plain if not unicodedata.combining(c)).replace("đ", "d").replace("Đ", "D")
    name = {"serif": "tibo" if slot.is_bold else "tiro", "mono": "cour"}.get(
        slot.font_category, "hebo" if slot.is_bold else "helv"
    )
    own = _measuring_font(target_lang, slot.font_category, slot.is_bold)
    if own is not None:
        plain = mark_breaks(MATH_TOKEN_RE.sub("00", strip_tags(text)), target_lang).replace(BREAK, " ")
    ends = [0.0]
    for word in plain.split():
        if own is not None:
            space = "" if target_lang in UNSPACED_LANGS else " "
            wide = own.text_length(word + space, slot.font_size) * 1.04
        else:
            wide = pymupdf.get_text_length(word + " ", name, slot.font_size) * 1.04
        if ends[-1] and ends[-1] + wide > slot.insert_rect.width:
            ends.append(0.0)
        ends[-1] += wide
    # Hàng chấm nằm ngang với dòng cuối của tên mục gốc
    rows = max(1, slot.line_count)
    if len(ends) < rows:
        return None
    end = slot.insert_rect.x0 + ends[-1] + 4.0 if len(ends) == rows else slot.insert_rect.x1
    end = min(end, slot.insert_rect.x1 + 2.0)
    if end <= slot.leader.x0 + 0.5:
        return None
    return pymupdf.Rect(slot.leader.x0 - 0.5, slot.leader.y0, end, slot.leader.y1)


def _erase_area(slot: _PdfTextSlot) -> Any:
    """Vùng để xóa chữ gốc. Chạm vào khung của chữ nào là xóa chữ đó, nên thu vào ở trên và dưới.

    Khung của font có khi cao gấp rưỡi chữ: không thu vào thì số ở dòng ngay trên cũng bị xóa.
    """
    rect = slot.redact_rect
    inset = min(slot.font_size * 0.45, rect.height / max(1, slot.line_count) * 0.3)
    return rect + (0, inset, 0, -inset)


def _join_bars(bars: list[Any]) -> list[Any]:
    """Gạch chân thường gồm nhiều đoạn nối nhau trong một nét vẽ, phải xóa cả nét một lần."""
    joined: list[Any] = []
    for bar in sorted(bars, key=lambda b: (round(b.y0, 1), b.x0)):
        last = joined[-1] if joined else None
        if last is not None and abs(last.y0 - bar.y0) <= 0.3 and bar.x0 - last.x1 <= 1.0:
            joined[-1] = type(bar)(last.x0, min(last.y0, bar.y0), max(last.x1, bar.x1), max(last.y1, bar.y1))
        else:
            joined.append(bar)
    return joined


def _draw_translated_page(
    page: Any,
    all_items: list[tuple[_PdfTextSlot, str, list[InlineMath]]],
    *,
    target_lang: str,
    archive: Any,
    original: Any | None = None,
) -> None:
    """Thay chữ của một trang bằng bản dịch. `original` là chính trang đó, chưa sửa."""
    import pymupdf

    # Chữ không đổi (tài liệu tham khảo, tên, mã) thì giữ nguyên hình dáng gốc
    page_items = [item for item in all_items if strip_tags(item[1]).strip() != item[0].text.strip()]
    if not page_items:
        return
    kept_items = [item[0] for item in all_items if not any(item is p for p in page_items)]
    # Chữ được đặt trên một tờ riêng, rút gọn font xong mới ghép vào trang,
    # nếu không thì mỗi khung chữ sẽ nhúng nguyên một bộ font.
    stroke_width = outline_width(page)
    # Xóa chữ sẽ xóa luôn liên kết nằm trên chữ đó
    links = detach_links(page, [slot.redact_rect for slot, _, _ in page_items])
    has_digital_redactions = False
    for slot, _, _ in page_items:
        if slot.bg_fill_rgb is None:
            page.add_redact_annot(_erase_area(slot), fill=False)
            has_digital_redactions = True
    # Tên mục dịch ra dài hơn thì hàng chấm dẫn ngắn lại
    covered = [_covered_leader(slot, text, target_lang) for slot, text, _ in page_items if slot.leader is not None]
    covered = [area for area in covered if area is not None]
    # Công thức được chép thành hình thì hình cũ phải được xóa hết, kể cả tử số nằm cao hơn dòng
    copied = [
        area for slot, _, _ in page_items for item in slot.math
        for area in picture_areas(item.markup, page.number)
    ]
    # Chạm vào chữ là chữ bị xóa cả con, nên thu hẹp để không lan sang công thức bên cạnh
    covered += [area + (1.0, area.height * 0.2, -1.0, -area.height * 0.2) for area in copied]
    for area in covered:
        page.add_redact_annot(area, fill=False)
    if has_digital_redactions:
        page.apply_redactions(
            images=pymupdf.PDF_REDACT_IMAGE_NONE,
            graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
        )
        # Gạch phân số và nét căn của những công thức được vẽ lại cùng với chữ
        bars = [
            bar for bar in _short_rules(page)
            if any(
                slot.math
                and slot.redact_rect.x0 - 1.0 <= bar.x0
                and bar.x1 <= slot.redact_rect.x1 + 1.0
                and slot.redact_rect.y0 + 2.0 < bar.y0 < slot.redact_rect.y1 - 0.5
                for slot, _, _ in page_items
            )
            or any(area.contains(bar.tl) and area.contains(bar.br) for area in copied)
        ]
        bars += _join_bars([bar for slot, _, _ in page_items for bar in slot.underlines])
        for bar in bars:
            page.add_redact_annot(bar + (-1.5, -2.5, 1.5, 2.5), fill=False)
        if bars:
            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_NONE,
                graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                text=pymupdf.PDF_REDACT_TEXT_NONE,
            )
        # Gạch phân số là ảnh mỏng: xóa cả ảnh, trừ khi nó nằm trên một hình khác
        pictured_bars = [
            bar for bar in image_bars(page)
            if any(area.contains((bar.tl + bar.br) / 2) for area in copied)
            and not any(
                other["bbox"][3] - other["bbox"][1] > 1.5 and pymupdf.Rect(other["bbox"]).intersects(bar)
                for other in page.get_image_info()
            )
        ]
        for bar in pictured_bars:
            page.add_redact_annot(bar, fill=False)
        if pictured_bars:
            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_REMOVE,
                graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                text=pymupdf.PDF_REDACT_TEXT_NONE,
            )
        if stroke_width is not None:
            restore_outline_width(page, stroke_width)
        if original is not None and page.rotation == 0 and page.cropbox == page.mediabox:
            replaced = [(slot.redact_rect, slot.font_size) for slot, _, _ in page_items]
            replaced += [(area, 0.0) for area in [*covered, *copied]]
            for box in find_erased_letters(original, page, replaced):
                page.show_pdf_page(box, original.parent, original.number, clip=box)
            restore_watermark(original, page)
    attach_links(page, links)
    can_grow = page.rotation == 0
    pictures = read_pictures(page, [slot.redact_rect for slot, _, _ in page_items]) if can_grow else []
    measured = all_items[0][0]
    for found in measured.pictures if can_grow else []:
        # Hai hình chồng nhau là một hình
        whole = pymupdf.Rect(found)
        for other in [p for p in pictures if p.intersects(whole)]:
            pictures.remove(other)
            whole |= other
        pictures.append(whole)
    drawings = page.get_drawings() if measured.drawings is None else measured.drawings
    # Chữ nới ra cũng không được vượt lề của trang
    text_area = pymupdf.Rect(all_items[0][0].redact_rect)
    for item in all_items:
        text_area |= item[0].redact_rect
    kept_text = [
        pymupdf.Rect(line["bbox"])
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines") or []
        if not is_slanted(line)
    ]
    borders = [
        pymupdf.Rect(x - 0.5, y0, x + 0.5, y1)
        for x, y0, y1 in _extract_ruled_segments(page, drawings)[1]
    ]
    rules = [
        pymupdf.Rect(d["rect"].x0, y - 0.1, d["rect"].x1, y + 0.1)
        for d in drawings
        if d["rect"].width > 2.0
        for y in (d["rect"].y0, d["rect"].y1)
    ]
    # Chữ không được nới đè lên dòng kẻ để điền nằm ngang chân chữ
    borders += [
        pymupdf.Rect(d["rect"].x0 - 1.0, d["rect"].y0 - 6.0, d["rect"].x1, d["rect"].y1)
        for d in drawings if d["rect"].height <= 1.5 and d["rect"].width > 10.0
    ]
    pictured: set[str] = set()
    heights = line_heights(target_lang)
    drawn: list[tuple[_PdfTextSlot, str, str, float | None]] = []
    boxes: list[TextBox] = []
    for slot, tr_text, math in page_items:
        if not tr_text.strip():
            continue
        markup, make_css = _slot_markup(slot, tr_text, math, target_lang)
        if original is not None:
            add_pictures(markup, original.parent, archive, pictured)
        css, need = _fit_css(markup, make_css, slot.insert_rect, archive, _room_for(slot), heights, _top_room(slot, target_lang))
        narrow = slot.insert_rect.width < page.rect.width * 0.3
        if can_grow and narrow and need > slot.insert_rect.height:
            others = [item[0].redact_rect for item in page_items if item[0] is not slot]
            still = [kept.redact_rect for kept in kept_items]
            still += [item[0].insert_rect for item in page_items if item[0] is not slot]
            slot.insert_rect = _widen_box(
                slot, others, [*still, *kept_text, *pictures, *borders], text_area
            )
            css, need = _fit_css(markup, make_css, slot.insert_rect, archive, _room_for(slot), heights, _top_room(slot, target_lang))
        old = slot.redact_rect
        middle = ((old.x0 + old.x1) / 2, (old.y0 + old.y1) / 2)
        # Nhãn nằm trong hình thì không thể đẩy hình ra
        in_picture = any(p.contains(middle) for p in pictures)
        height = need if can_grow and not in_picture else None
        drawn.append((slot, markup, css, height))
        own = pymupdf.Rect(slot.insert_rect)
        own.y1 = own.y0 + _room_for(slot)
        boxes.append(TextBox(own, height or 0.0))
    fixed = [slot.redact_rect for slot in kept_items]
    plan = plan_without_overlap(page, boxes, fixed, pictures, drawings) if can_grow else None

    for slot, _, _ in page_items:
        if slot.bg_fill_rgb is not None:
            # Che chữ trên ảnh scan bằng màu nền giấy đã lấy mẫu
            for area, paper in slot.cover or [(slot.redact_rect, slot.bg_fill_rgb)]:
                page.draw_rect(area, color=None, fill=paper, width=0)
    if plan is not None:
        apply_plan(page, plan)
        for slot in kept_items:
            slot.insert_rect = plan.move(slot.redact_rect)
        for slot, _, _, height in drawn:
            slot.insert_rect = plan.move(slot.insert_rect, height)
        still = [slot.redact_rect for slot in kept_items] + kept_text + pictures
        still += [slot.redact_rect for slot, _, _, height in drawn if height is None]
        still += rules
        _keep_paragraph_gaps(
            [(slot, height) for slot, _, _, height in drawn if height is not None],
            [(rect, plan.move(rect)) for rect in still],
            page.rect.width,
        )
    sheet_doc = pymupdf.open() if can_grow else None
    sheet = (
        sheet_doc.new_page(width=page.rect.width, height=page.rect.height)
        if sheet_doc is not None
        else page
    )
    for slot, markup, css, height in drawn:
        # Thêm 1pt để sai số làm tròn không làm mất chữ
        # Hình công thức ở dòng cuối nhô xuống dưới chân dòng, không nới thì mất mẫu số
        spare = slot.font_size * 0.6 if "<img " in markup else 1.0
        box = slot.insert_rect + (0, 0, 0, spare if height is not None else 0)
        if target_lang in COMPLEX_LANGS:
            box.y0 -= _top_room(slot, target_lang)
        sheet.insert_htmlbox(
            box, markup, css=css, archive=archive, scale_low=1 if height is not None else 0
        )
    if sheet_doc is not None:
        place_links(page, links, sheet, {
            tuple(slot.redact_rect): slot.insert_rect + (0, 0, 0, 1.0) for slot, *_ in drawn
        })
        sheet_doc.subset_fonts()
        written = "".join(restore(strip_tags(text), math, markup=False) for _, text, math in page_items)
        _compact_character_maps(sheet_doc, written if target_lang in COMPLEX_LANGS else "")
        with pymupdf.open(
            stream=sheet_doc.tobytes(garbage=4, deflate=True), filetype="pdf"
        ) as ready:
            page.show_pdf_page(page.rect, ready, 0)
        sheet_doc.close()
