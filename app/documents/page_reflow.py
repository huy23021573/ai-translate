"""Nới trang theo chiều dọc để bản dịch dài hơn vẫn giữ nguyên cỡ chữ.

Đoạn dịch thiếu chỗ thì trang được cắt ngang ngay dưới đoạn đó và phần bên dưới (chữ, đường kẻ,
hình vẽ) dời xuống. Khoảng trắng cuối trang được dùng trước, hết chỗ thì trang mới dài ra.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.documents.page_text import draw_watermark, lift_watermark

# Phần khoảng trắng được phép lấy bớt, và khoảng trắng nhỏ nhất đáng lấy (pt)
_GAP_SHARE = 0.4
_MIN_GAP = 12.0
# Dải mỏng được kéo giãn ở chỗ cắt, để đường kẻ dọc và màu nền không bị đứt
_STRIP = 0.3
# Chữ không có nét thò xuống dưới dòng: số, chữ hoa, ký hiệu tiền
_FLAT_TEXT_RE = re.compile(r"[\sA-PR-Z0-9.$%+=*:-]+")
# Ngoặc và dấu toán cỡ lớn cao hơn hẳn chữ thường, phải lấy cả khung của font
_TALL_RE = re.compile(r"[{}()\[\]|∫∑∏√⎧-⎭]")


@dataclass(slots=True)
class TextBox:
    """Khung của một đoạn dịch; `need` là chiều cao chữ cần khi giữ nguyên cỡ."""

    rect: Any
    need: float


@dataclass(slots=True)
class PagePlan:
    height: float
    # `(y, số pt thêm vào tại y)` và `(y, số pt bỏ đi từ y)`
    inserts: list[tuple[float, float]] = field(default_factory=list)
    removals: list[tuple[float, float]] = field(default_factory=list)
    # Hình và chữ giữ nguyên nằm vắt qua chỗ cắt: dời cả khối, không cắt đôi
    whole: list[Any] = field(default_factory=list)
    # `(trên, dưới, trái, phải)` của các nét kẻ ngang, không được lấy làm phần kéo giãn
    rules: list[tuple[float, float, float, float]] = field(default_factory=list)
    solids: list[Any] = field(default_factory=list)

    @property
    def new_height(self) -> float:
        return self.map_y(self.height)

    def map_y(self, y: float) -> float:
        added = sum(amount for at, amount in self.inserts if at <= y)
        removed = sum(min(amount, max(0.0, y - at)) for at, amount in self.removals)
        return y + added - removed

    def move(self, rect: Any, height: float | None = None) -> Any:
        """Vị trí mới của `rect`, không đổi bề rộng."""
        middle = ((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)
        holder = next((w for w in self.whole if w.contains(middle)), None)
        top = (
            rect.y0 + self.map_y(holder.y0) - holder.y0
            if holder is not None
            else self.map_y(rect.y0)
        )
        return type(rect)(rect.x0, top, rect.x1, top + (rect.height if height is None else height))


def _is_straight(drawing: dict[str, Any]) -> bool:
    """Chỉ gồm đường ngang, đường dọc và hình chữ nhật, nên kéo dài ra vẫn đúng hình."""
    for item in drawing.get("items") or []:
        if item[0] == "l":
            if abs(item[1].x - item[2].x) > 0.8 and abs(item[1].y - item[2].y) > 0.8:
                return False
        elif item[0] != "re":
            return False
    return True


def is_slanted(line: dict[str, Any]) -> bool:
    """Chữ viết chéo là dấu chìm nằm sau nội dung: khung của nó phủ lên cả bảng và đoạn văn."""
    return min(abs(value) for value in line.get("dir") or (1.0, 0.0)) > 0.08


def _drawn_size(span: dict[str, Any]) -> float:
    """Cỡ chữ theo chiều dọc: ngoặc ôm nhiều dòng được kéo cao gấp mấy lần cỡ ghi trong file."""
    high = float(span.get("ascender") or 0.0) - float(span.get("descender") or 0.0)
    size = float(span["size"])
    if high < 0.5:
        return size
    return max(size, (span["bbox"][3] - span["bbox"][1]) / high)


def _ink_box(line: dict[str, Any]) -> Any:
    """Khung sát nét chữ. Khung của font cao hơn chữ, nên hai dòng sát nhau bị tính là chồng lên nhau."""
    import pymupdf

    box = pymupdf.Rect(line["bbox"])
    spans = [span for span in line["spans"] if span["text"].strip()]
    # Ngoặc của font toán treo hẳn xuống dưới dòng, không đo theo chân chữ được
    tall = any(
        len(s["text"].strip()) == 1
        and _TALL_RE.search(s["text"])
        and float(s.get("descender") or 0.0) < -0.4
        for s in spans
    )
    if spans and not tall and tuple(line.get("dir") or (1.0, 0.0)) == (1.0, 0.0):
        sizes = [_drawn_size(span) for span in spans]
        top = min(
            span["origin"][1] - size * (0.8 if _FLAT_TEXT_RE.fullmatch(span["text"]) else 0.95)
            for span, size in zip(spans, sizes)
        )
        bottom = max(
            span["origin"][1] + size * (0.12 if _FLAT_TEXT_RE.fullmatch(span["text"]) else 0.3)
            for span, size in zip(spans, sizes)
        )
        if top < bottom:
            # Font toán có khi khai khung ngắn hơn nét chữ, như chân của chữ β
            tail = max(
                span["origin"][1] + size * (0.12 if _FLAT_TEXT_RE.fullmatch(span["text"]) else 0.22)
                for span, size in zip(spans, sizes)
            )
            box.y0, box.y1 = max(box.y0, top), min(max(box.y1, tail), bottom)
    # Nét chữ nghiêng thò ra ngoài khung ở hai bên
    lean = max((s["size"] * 0.12 for s in spans if s["flags"] & 2), default=0.0)
    box.x0, box.x1 = box.x0 - lean, box.x1 + lean
    return box


def _above_rule(box: Any, rules: list[tuple[float, float, float, float]]) -> Any:
    """Bỏ khỏi khung chữ đường kẻ dài nằm ngay dưới chân chữ, để đường kẻ không bị cắt rời một khúc."""
    for y0, y1, x0, x1 in rules:
        longer = x1 - x0 > box.width + 4.0 and x0 < box.x1 and x1 > box.x0
        if longer and box.y1 - box.height * 0.3 < y0 < box.y1 and y1 - y0 < 4.0:
            box = type(box)(box.x0, box.y0, box.x1, y0)
    return box


def _is_backdrop(box: Any, frame: Any, text_rects: list[Any]) -> bool:
    """Hình lớn có đoạn chữ chạy ngang qua mép là dấu chìm hoặc nền, không phải hình minh họa."""
    return box.get_area() > frame.get_area() * 0.04 and any(
        _overlaps(box, text, 6.0) and (text.x0 < box.x0 - 6.0 or text.x1 > box.x1 + 6.0)
        for text in text_rects
    )


def is_small_box(box: Any) -> bool:
    """Ô tích, ô điền từng chữ số."""
    return 4.0 <= box.width <= 24.0 and 4.0 <= box.height <= 24.0


def read_pictures(page: Any, text_rects: list[Any]) -> list[Any]:
    """Khung của các hình không được cắt đôi. Ảnh nền cả trang (bản scan) không tính."""
    import pymupdf

    frame = page.rect
    images = [pymupdf.Rect(info["bbox"]) for info in page.get_image_info()]
    found = list(images)
    for drawing in page.get_drawings():
        pen = float(drawing.get("width") or 0.0) / 2
        box = pymupdf.Rect(drawing["rect"])
        # Khung viền vẽ sát quanh ảnh là một phần của ảnh
        edge = box + (-pen, -pen, pen, pen)
        for image in images:
            if min(box.width, box.height) <= 1.0 and (image + (-4.0, -4.0, 4.0, 4.0)).contains(edge):
                image.include_rect(edge)
        # Khung bo góc bao quanh đoạn văn thì kéo dài theo chữ được
        is_frame = any(box.contains(t) and t.width > box.width * 0.5 for t in text_rects)
        # Ô tích và ô điền từng chữ số phải giữ hình vuông
        if (is_small_box(box) or not _is_straight(drawing)) and not is_frame:
            found.append(box)
    found = [box for box in found if not _is_backdrop(box, frame, text_rects)]
    pictures: list[Any] = []
    for box in found:
        box = (box + (-2.0, -2.0, 2.0, 2.0)) & frame
        if box.is_empty or box.get_area() > frame.get_area() * 0.8:
            continue
        # Các nét của cùng một hình được gộp lại
        while touching := [p for p in pictures if _overlaps(p, box, 0.0)]:
            for other in touching:
                pictures.remove(other)
                box |= other
        pictures.append(box)
    return pictures


def _overlaps(a: Any, b: Any, least: float = 1.5) -> bool:
    return min(a.x1, b.x1) - max(a.x0, b.x0) > least and min(a.y1, b.y1) - max(a.y0, b.y0) > least


def plan_page(
    page: Any,
    boxes: list[TextBox],
    fixed: list[Any],
    pictures: list[Any],
    drawings: list[dict[str, Any]] | None = None,
) -> PagePlan:
    """Tìm chỗ cắt cho mọi khung thiếu chỗ. `fixed` là khung của chữ giữ nguyên.

    `drawings` là các nét vẽ của trang; trang scan thì là các nét đo được trên ảnh.
    """
    import pymupdf

    if drawings is None:
        drawings = page.get_drawings()

    frame = page.rect
    plan = PagePlan(height=float(frame.height))
    plan.rules = [
        (y - 0.4 - pen, y + 0.4 + pen, r.x0, r.x1)
        for d in drawings
        for r, pen in [(d["rect"], float(d.get("width") or 0.0) / 2)]
        for y in ((r.y0, r.y1) if r.height > 6.0 else (r.y0, (r.y0 + r.y1) / 2, r.y1))
        if r.width > 2.0
    ]
    solids = plan.solids = [*pictures]
    unread = list(fixed)
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines") or []:
            if is_slanted(line):
                continue
            box = _above_rule(_ink_box(line), plan.rules)
            middle = (box.tl + box.br) / 2
            unread = [area for area in unread if not area.contains(middle)]
            if any(s["text"].strip() for s in line["spans"]) and not any(
                s.contains(box) for s in solids
            ):
                solids.append(box)
    # Chữ giữ nguyên mà trang không có lớp chữ (bản scan) thì dùng khung đo được
    solids += unread
    # Khung của nét kẻ không gồm độ dày; cắt sát quá thì mép nét bị vẽ lại thành một vạch mờ
    edges = [
        (y, r.x0, r.x1)
        for d in drawings
        for r, pen in [(d["rect"], float(d.get("width") or 0.0) / 2)]
        for y in (r.y0 - pen, r.y1 + pen)
        if r.width > 2.0
    ]
    # Nét kẻ dày: cắt ở giữa nét thì phần kéo giãn sẽ thành một mảng đen
    bars = [
        (d["rect"].y0 - pen - 0.2, d["rect"].y1 + pen + _STRIP + 0.4)
        for d in drawings
        for pen in [float(d.get("width") or 0.0) / 2]
        if d["rect"].width > 2.0 and d["rect"].height <= 6.0
    ]

    for box in sorted(boxes, key=lambda b: b.rect.y1):
        top, bottom = box.rect.y0, box.rect.y1

        def _room(end: float, top: float = top) -> float:
            return end - top + sum(a for at, a in plan.inserts if top < at <= end)

        if box.need - _room(bottom) <= 0.5:
            continue
        # Dòng ngay bên dưới có thể hơi lấn lên khung này, nó cũng phải nằm dưới chỗ cắt
        middle = (top + bottom) / 2
        for other in [*(b.rect for b in boxes if b is not box), *solids]:
            if other.y0 > middle and other.x0 < box.rect.x1 and other.x1 > box.rect.x0:
                bottom = min(bottom, other.y0)
        for y, x0, x1 in edges:
            if y > middle and x0 < box.rect.x1 and x1 > box.rect.x0:
                bottom = min(bottom, y - 1.0)
        short = box.need - _room(bottom)
        if short <= 0.5:
            continue
        # Ưu tiên chỗ cắt không đi ngang qua hình hay chữ giữ nguyên nào
        places = [
            y for y in (bottom - step * 0.5 for step in range(int((bottom - top - 1.0) * 2) + 1))
            if not any(y - _STRIP - 0.4 < e[0] < y + 0.2 for e in edges)
            and not any(y0 < y < y1 for y0, y1 in bars)
        ]
        cut = next(
            (y for y in places if not any(s.y0 < y < s.y1 for s in solids)),
            places[0] if places else bottom,
        )
        plan.inserts.append((cut, short))

    if not plan.inserts:
        return plan
    plan.inserts.sort()
    filled = [pymupdf.Rect(0, y0, frame.width, y1) for y0, y1 in _inked_rows(page)]
    _use_blank_space(plan, frame, [b.rect for b in boxes] + solids + filled, edges)

    crossing = [s for s in solids if any(s.y0 < at < s.y1 for at, _ in plan.inserts)]
    for box in crossing:
        box = pymupdf.Rect(box)
        while touching := [w for w in plan.whole if _overlaps(w, box)]:
            for other in touching:
                plan.whole.remove(other)
                box |= other
        plan.whole.append(box)
    return plan


def plan_without_overlap(
    page: Any,
    boxes: list[TextBox],
    fixed: list[Any],
    pictures: list[Any],
    drawings: list[dict[str, Any]] | None = None,
) -> PagePlan:
    """Như `plan_page`, rồi kiểm lại vị trí cuối cùng: còn chỗ nào đè nhau thì nới thêm."""
    boxes = [TextBox(box.rect, box.need) for box in boxes]
    heights = [box.need for box in boxes]
    plan = plan_page(page, boxes, fixed, pictures, drawings)
    for _ in range(4):
        placed = [plan.move(box.rect, height) for box, height in zip(boxes, heights)]
        clash = False
        for i, upper in enumerate(boxes):
            for j, lower in enumerate(boxes):
                if i == j or heights[i] <= 0 or upper.rect.y0 + 2.0 >= lower.rect.y0:
                    continue
                before = upper.rect.y1 - lower.rect.y0
                over = placed[i].y1 - placed[j].y0
                if over > max(1.5, before + 1.5) and _overlaps(placed[i], placed[j]):
                    upper.need += over
                    clash = True
        if not clash:
            break
        plan = plan_page(page, boxes, fixed, pictures, drawings)
    return plan


def _inked_rows(page: Any) -> list[tuple[float, float]]:
    """Các khoảng `(trên, dưới)` có mực trên trang scan, kể cả dấu chìm và chữ dọc mà OCR bỏ qua."""
    import numpy as np
    import pymupdf

    frame = page.rect
    if not any(
        (pymupdf.Rect(info["bbox"]) & frame).get_area() > frame.get_area() * 0.8
        for info in page.get_image_info()
    ):
        return []
    pix = page.get_pixmap(dpi=72, colorspace=pymupdf.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)[:, : pix.width]
    ink = np.abs(gray.astype(int) - int(np.median(gray))) > 20
    # Khung viền và bóng mép giấy chạy dọc cả trang thì cắt ngang qua vẫn liền
    ink = ink[:, ink.mean(axis=0) < 0.6]
    busy = np.concatenate([[False], ink.sum(axis=1) >= 2, [False]])
    turns = np.flatnonzero(busy[1:] != busy[:-1]) * (frame.height / pix.height)
    return [(float(y0), float(y1)) for y0, y1 in zip(turns[::2], turns[1::2])]


def _use_blank_space(
    plan: PagePlan, frame: Any, rects: list[Any], edges: list[tuple[float, float, float]]
) -> None:
    """Bù chỗ đã thêm bằng khoảng trắng cuối trang; khoảng cách giữa các đoạn giữ nguyên."""
    used = sorted([(r.y0, r.y1) for r in rects] + [(y, y) for y, _, _ in edges])
    if not used:
        return
    gaps: list[tuple[float, float]] = []
    end = used[0][1]
    for y0, y1 in [*used[1:], (float(frame.height), float(frame.height))]:
        if y0 - end >= _MIN_GAP and y0 > frame.height * 0.88:
            gaps.append((end, y0))
        end = max(end, y1)
    spare = sum((b - a) * _GAP_SHARE for a, b in gaps)
    if spare <= 0:
        return
    share = min(1.0, sum(amount for _, amount in plan.inserts) / spare) * _GAP_SHARE
    plan.removals = [
        ((a + b) / 2 - (b - a) * share / 2, (b - a) * share) for a, b in gaps
    ]


def _without_moved_text(before: Any, plan: PagePlan) -> int:
    """Thêm vào `before` một bản sao của trang đầu, bỏ những dòng chữ sẽ được dời riêng.

    Trả về số thứ tự của bản sao. Nhờ vậy ở chỗ cũ không còn vụn chữ.
    """
    import pymupdf

    before.fullcopy_page(0)
    number = len(before) - 1
    page, copy = before[0], before[number]
    moved: list[Any] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines") or []:
            box = _ink_box(line)
            if is_slanted(line) or not any(w.contains((box.tl + box.br) / 2) for w in plan.whole):
                continue
            moved.append(pymupdf.Rect(line["bbox"]) + (-1.0, -1.0, 1.0, 1.0))
            for span in line["spans"]:
                x0, _, x1, _ = span["bbox"]
                y = span["origin"][1] - span["size"] * 0.25
                if span["text"].strip() and x1 - x0 > 0.5:
                    copy.add_redact_annot(pymupdf.Rect(x0 + 0.2, y - 0.3, x1 - 0.2, y + 0.3), fill=False)
    if not moved:
        return 0
    copy.apply_redactions(
        images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE
    )

    def _letters(sheet: Any) -> set[tuple[int, int]]:
        return {
            (round(c[2][0] * 5), round(c[2][1] * 5))
            for span in sheet.get_texttrace() for c in span["chars"] if c[0] > 32
        }

    # Lỡ xóa lây chữ khác thì thà còn vụn chữ còn hơn mất chữ
    left = _letters(copy)
    for x, y in _letters(page) - left:
        # Lệch một nấc là do làm tròn, chữ vẫn còn
        near = any((x + i, y + j) in left for i in (-1, 0, 1) for j in (-1, 0, 1))
        if not near and not any(box.contains((x / 5, y / 5)) for box in moved):
            return 0
    return number


def apply_plan(page: Any, plan: PagePlan) -> None:
    """Vẽ lại nền của trang theo `plan`; liên kết và ghi chú dời theo."""
    import pymupdf

    if not plan.inserts:
        return
    doc = page.parent
    width, old_height, new_height = float(page.rect.width), plan.height, plan.new_height
    before = pymupdf.open()
    before.insert_pdf(doc, from_page=page.number, to_page=page.number, annots=False, links=False)
    # Phần kéo giãn lấy từ bản không có chữ, nếu không nét chữ sẽ bị kéo thành vạch đứng
    # Các bản sao nằm chung một file để dùng chung ảnh và font
    before.fullcopy_page(0)
    plain = len(before) - 1
    before[plain].add_redact_annot(before[plain].rect, fill=False)
    before[plain].apply_redactions(
        images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE
    )
    rest = _without_moved_text(before, plan)
    # Dấu chìm chạy chéo cả trang: cắt trang thành dải để giãn thì nó bị đứt ngang
    slanted = lift_watermark(page, [before[number] for number in {0, rest}])
    after = pymupdf.open()
    sheet = after.new_page(width=width, height=new_height)

    def _copy(target: Any, clip: Any, number: int = 0) -> None:
        if clip.width > 0.05 and clip.height > 0.01 and target.height > 0.01:
            sheet.show_pdf_page(target, before, number, clip=clip, keep_proportion=False)

    def _columns(y0: float, y1: float) -> list[tuple[float, float]]:
        """Phần bề ngang không thuộc về hình được dời nguyên khối."""
        spans, x = [], 0.0
        middle = (y0 + y1) / 2
        for w in sorted((w for w in plan.whole if w.y0 < middle < w.y1), key=lambda w: w.x0):
            spans.append((x, w.x0))
            x = max(x, w.x1)
        return [*spans, (x, width)]

    stops = {0.0, old_height, *(at for at, _ in plan.inserts)}
    for at, amount in plan.removals:
        stops |= {at, at + amount}
    for w in plan.whole:
        stops |= {w.y0, w.y1}
    marks = sorted(y for y in stops if 0.0 <= y <= old_height)
    for y0, y1 in zip(marks, marks[1:]):
        if any(at <= (y0 + y1) / 2 <= at + amount for at, amount in plan.removals):
            continue
        top = plan.map_y(y0)
        for x0, x1 in _columns(y0, y1):
            _copy(pymupdf.Rect(x0, top, x1, top + y1 - y0), pymupdf.Rect(x0, y0, x1, y1), rest)
    for at in sorted({at for at, _ in plan.inserts}):
        amount = sum(a for y, a in plan.inserts if y == at)
        bottom = plan.map_y(at)
        for x0, x1 in _columns(at - _STRIP, at):
            _copy(
                # Gối lên hai dải bên cạnh một chút để đường kẻ dọc không có khía ở chỗ nối
                pymupdf.Rect(x0, bottom - amount - 0.2, x1, bottom + 0.2),
                pymupdf.Rect(x0, at - _STRIP, x1, at),
                plain,
            )
    for w in plan.whole:
        moved = plan.move(w)
        _copy(moved, w)
        # Màu nền và đường kẻ dọc phải liền từ đáy khối đã dời tới phần bên dưới
        for step in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, -0.5, -1.0):
            y = w.y1 + step
            # Kéo giãn một dải có chữ thì ra những sọc như mã vạch
            in_text = any(
                o.y0 < y - _STRIP and o.y1 > y and o.x0 < w.x1 and o.x1 > w.x0
                for o in plan.solids if not w.contains(o)
            )
            if not in_text and not any(
                y0 < y and y1 > y - _STRIP and x0 < w.x1 and x1 > w.x0
                for y0, y1, x0, x1 in plan.rules
            ):
                _copy(
                    pymupdf.Rect(w.x0, moved.y1, w.x1, plan.map_y(w.y1)),
                    pymupdf.Rect(w.x0, y - _STRIP, w.x1, y),
                    plain,
                )
                break

    for mark in slanted:
        box = pymupdf.Rect(mark[0]["bbox"])
        draw_watermark(page, sheet, [mark], plan.map_y((box.y0 + box.y1) / 2) - (box.y0 + box.y1) / 2)

    origin = page.mediabox
    for xref, _, _ in page.annot_xrefs():
        kind, value = doc.xref_get_key(xref, "Rect")
        if kind != "array":
            continue
        x0, y0, x1, y1 = (float(v) for v in value.strip("[]").split())
        box = pymupdf.Rect(
            x0 - origin.x0, old_height - (y1 - origin.y0), x1 - origin.x0, old_height - (y0 - origin.y0)
        )
        moved = plan.move(box)
        doc.xref_set_key(
            xref,
            "Rect",
            f"[{moved.x0:.2f} {new_height - moved.y1:.2f} {moved.x1:.2f} {new_height - moved.y0:.2f}]",
        )

    # Giữ nguyên đối tượng trang để mục lục và liên kết tới trang này vẫn đúng
    page.set_mediabox(pymupdf.Rect(0, 0, width, new_height))
    blank = doc.get_new_xref()
    doc.update_object(blank, "<<>>")
    doc.update_stream(blank, b" ")
    page.set_contents(blank)
    doc.xref_set_key(page.xref, "Resources", "<<>>")
    page.show_pdf_page(page.rect, after, 0)
    before.close()
    after.close()
