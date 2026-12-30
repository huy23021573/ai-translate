"""Dựng thẳng trang PDF nằm ngang trước khi dịch, rồi trả lại hướng cũ.

Trang nằm ngang có hai kiểu: trang có cờ `/Rotate`, và trang mà chữ được vẽ xoay sẵn.
Cả hai đều được đổi về trang không xoay với chữ nằm ngang, nên các bước sau không cần biết đến góc xoay.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

# Hướng chữ trên trang chưa xoay -> góc `/Rotate` làm chữ đó nằm ngang khi xem
_UPRIGHT_ROTATION = {(1, 0): 0, (0, -1): 90, (-1, 0): 180, (0, 1): 270}

NormRect = tuple[float, float, float, float]


def _reading_rotation(page: Any) -> int:
    """Góc xoay để phần lớn chữ của trang nằm ngang."""
    letters: Counter[int] = Counter()
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines") or []:
            count = sum(len(span["text"].strip()) for span in line["spans"])
            x, y = (float(value) for value in line["dir"])
            rotation = _UPRIGHT_ROTATION.get((round(x), round(y)))
            # Chữ Nhật, Trung viết dọc từ trên xuống là đúng hướng, không phải chữ xoay
            if line.get("wmode") == 1 or max(abs(x), abs(y)) < 0.99:
                rotation = None
            letters[page.rotation if rotation is None else rotation] += count
    if not letters:
        return page.rotation
    best, count = letters.most_common(1)[0]
    return best if count * 2 > letters.total() else page.rotation


def make_upright(doc: Any, page_index: int) -> int:
    """Đổi trang về không xoay với chữ nằm ngang. Trả về góc cần đặt lại sau khi dịch xong."""
    import pymupdf

    page = doc[page_index]
    shown = page.rotation
    reading = _reading_rotation(page)
    if shown == reading == 0:
        return 0
    if reading:
        if page.cropbox != page.mediabox:
            # `remove_rotation` bỏ vùng cắt, nên lấy luôn vùng cắt làm khổ trang
            crop, top = page.cropbox, page.mediabox.y1
            page.set_mediabox(pymupdf.Rect(crop.x0, top - crop.y1, crop.x1, top - crop.y0))
        if shown != reading:
            page.set_rotation(reading)
            # MuPDF nhớ vị trí liên kết theo góc cũ cho đến khi trang được nạp lại
            page = doc.reload_page(page)
        page.remove_rotation()
        # Phép xoay vừa thêm vào nội dung không được ảnh hưởng đến chữ vẽ sau
        page.wrap_contents()
    else:
        page.set_rotation(0)
        doc.reload_page(page)
    return (shown - reading) % 360


def turn_norm_rect(rect: NormRect, rotation: int) -> NormRect:
    """Vị trí `(trái, trên, rộng, cao)` theo tỉ lệ trang, sau khi trang xoay theo chiều kim đồng hồ."""
    x, y, w, h = rect
    turned = {
        90: (1 - y - h, x, h, w),
        180: (1 - x - w, 1 - y - h, w, h),
        270: (y, 1 - x - w, h, w),
    }.get(rotation, rect)
    return tuple(round(max(0.0, value), 4) for value in turned)
