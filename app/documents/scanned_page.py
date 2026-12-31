"""Đọc trang PDF scan: chữ bằng OCR, đường kẻ và độ đậm bằng cách đo trên ảnh.

Kết quả được dựng thành một trang tạm có chữ và đường kẻ ở đúng chỗ của bản scan, để dùng chung
mọi quy tắc chia đoạn, bảng và căn lề với PDF thường.
"""

from __future__ import annotations

import itertools
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from app.core.config import PaddleLayoutSettings
from app.documents.paddle_layout import _get_ocr_engine, _parse_ocr_lines, _sample_region_colors

logger = logging.getLogger(__name__)

SCAN_DPI = 200
_CJK_RE = re.compile(r"[\u3000-\u30ff\u3400-\u9fff\uac00-\ud7a3\uff00-\uffef]")
# Bộ đọc mặc định biết chữ Latinh, Trung, Nhật; các hệ chữ khác cần bộ đọc riêng
_OTHER_SCRIPTS = ("ru", "ko", "ar", "th", "hi")
_GOOD_SCORE = 0.86

# `(khung, chữ, độ tin cậy)`
_Found = tuple[tuple[float, float, float, float], str, float]


@dataclass(slots=True)
class ScannedLine:
    rect: Any  # pymupdf.Rect theo điểm của trang PDF
    text: str
    size: float
    bold: bool
    background: tuple[float, float, float]
    ink: str
    # Vùng có mực của dòng, thường rộng hơn khung OCR một chút
    cover: Any = None


@dataclass(slots=True)
class ScannedPage:
    lines: list[ScannedLine] = field(default_factory=list)
    # Đường kẻ `(x0, y0, x1, y1)`
    rules: list[tuple[float, float, float, float]] = field(default_factory=list)
    # Dải màu nằm dưới chữ `(khung, màu)`
    bands: list[tuple[Any, tuple[float, float, float]]] = field(default_factory=list)


def _run_ocr(image: Any, lang: str) -> list[_Found]:
    engine = _get_ocr_engine(lang)
    if engine is None:
        return []
    try:
        raw = list(engine.predict(image)) if hasattr(engine, "predict") else engine.ocr(image, cls=False)
        return _parse_ocr_lines(raw)
    except Exception as exc:  # noqa: BLE001 - một trang đọc lỗi không được làm dừng cả file
        logger.warning("PaddleOCR failed on scanned page: %s", exc)
        return []


def _confidence(found: list[_Found]) -> float:
    # Chữ số bộ đọc nào cũng đọc được nên không cho biết đã chọn đúng hệ chữ hay chưa
    weights = [sum(not (ch.isdigit() or ch.isspace()) for ch in text) for _, text, _ in found]
    letters = sum(weights)
    return sum(score * w for (_, _, score), w in zip(found, weights)) / letters if letters else 0.0


def _read_text(image: Any, source_lang: str) -> list[_Found]:
    found = _run_ocr(image, source_lang)
    if source_lang != "auto" or not found or _confidence(found) >= _GOOD_SCORE:
        return found
    # Chữ đọc không chắc: thử vài dòng với bộ đọc của các hệ chữ khác
    rows = sorted(found, key=lambda item: item[0][1])
    # Lấy mẫu ở đoạn đọc kém nhất: chỗ khác có thể chỉ toàn số hoặc chữ Latin
    start = min(range(max(1, len(rows) - 7)), key=lambda i: _confidence(rows[i : i + 8]) or 1.0)
    middle = [box for box, _, _ in rows[start : start + 8]]
    top, bottom = int(min(b[1] for b in middle)) - 6, int(max(b[3] for b in middle)) + 6
    sample = image[max(0, top) : bottom].copy()
    best, best_score = "auto", _confidence(_run_ocr(sample, "auto")) + 0.05
    for lang in _OTHER_SCRIPTS:
        score = _confidence(_run_ocr(sample, lang))
        if score > best_score:
            best, best_score = lang, score
        if score >= 0.93:
            break
    return found if best == "auto" else (_run_ocr(image, best) or found)


def _find_rules(gray: Any, scale: float) -> list[tuple[int, int, int, int]]:
    """Đường kẻ ngang và dọc trên ảnh, theo điểm ảnh."""
    import cv2
    import numpy as np

    paper = cv2.medianBlur(cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), 21)
    paper = cv2.resize(paper, (gray.shape[1], gray.shape[0]))
    dark = (cv2.absdiff(gray, paper) > 45).astype(np.uint8)
    rules: list[tuple[int, int, int, int]] = []
    long, thick = int(26 * scale), 4.0 * scale
    for shape, closing in (((long, 1), (int(4 * scale), 1)), ((1, int(12 * scale)), (1, int(3 * scale)))):
        joined = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones(closing[::-1], np.uint8)) if shape[0] > 1 else dark
        opened = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones(shape[::-1], np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        for x, y, w, h, _area in stats[1:count]:
            if (h if shape[0] > 1 else w) <= thick:
                rules.append((int(x), int(y), int(x + w), int(y + h)))
    return rules


def _stroke(gray: Any, box: tuple[int, int, int, int]) -> float:
    """Bề dày nét chữ (điểm ảnh): diện tích mực chia cho số mép trái và phải của các nét."""
    import numpy as np

    x0, y0, x1, y1 = box
    patch = gray[y0:y1, x0:x1].astype(np.float32)
    if patch.size < 200:
        return 0.0
    border = np.concatenate([patch[0], patch[-1], patch[:, 0], patch[:, -1]])
    distance = np.abs(patch - np.median(border))
    darkest = float(np.percentile(distance, 99.5))
    if darkest < 30:
        return 0.0
    ink = np.clip(distance / darkest, 0.0, 1.0)
    return float(2 * ink.sum() / max(1.0, np.abs(np.diff(ink, axis=1)).sum()))


def _expected_stroke(scale: float) -> float:
    """Nét của chữ thường dày thêm mấy lần khi chữ to gấp `scale` lần chữ thân bài.

    Cỡ chữ đo trên ảnh lệch tới 1/3, nên chữ chỉ hơi to vẫn được so như cùng cỡ.
    """
    return max(1.0, min(scale, 1.0 + (scale - 1.35) / 0.65))


def _letter_size(text: str, width: float, height: float) -> float:
    """Cỡ chữ ước theo bề ngang của dòng, vì khung OCR cao thấp không đều."""
    import pymupdf

    wide = len(_CJK_RE.findall(text))
    rest = _CJK_RE.sub("", text)
    # Chữ Hán và chữ Nhật cao gần kín khung
    by_height = height * (0.95 if wide > len(text) * 0.5 else 0.76)
    if len(text) < 4:
        return by_height
    unit = wide + (pymupdf.get_text_length(rest, "tiro", 1.0) if rest.isascii() else len(rest) * 0.54)
    by_width = width / max(unit, 0.5)
    if not wide and not rest.isascii():
        by_width = (by_width + by_height) / 2  # Chỉ ước được bề rộng trung bình của chữ
    # Chữ giãn đều hoặc dòng có nhiều khoảng trống thì chiều cao đáng tin hơn
    return by_width if 0.7 <= by_width / by_height <= 1.35 else by_height


def _same_ink(a: str, b: str) -> bool:
    return all(abs(int(a[i : i + 2], 16) - int(b[i : i + 2], 16)) <= 70 for i in (1, 3, 5))


def _ink_area(rgb: Any, box: tuple[int, int, int, int], paper: tuple[float, float, float]) -> tuple[int, int, int, int]:
    """Nới khung OCR cho tới khi gặp giấy trống, để không sót đầu và chân chữ."""
    import numpy as np

    x0, y0, x1, y1 = box
    reach = max(2, int((y1 - y0) * 0.3))
    top, left = max(0, y0 - reach), max(0, x0 - reach)
    around = rgb[top : y1 + reach, left : x1 + reach].astype(int)
    ink = np.abs(around - (np.array(paper) * 255).astype(int)).max(axis=2) > 40
    rows = ink[:, x0 - left : x1 - left].any(axis=1)
    columns = ink[y0 - top : y1 - top].any(axis=0)

    def _grow(busy: Any, start: int, end: int) -> tuple[int, int]:
        while start > 0 and busy[start - 1]:
            start -= 1
        while end < len(busy) and busy[end]:
            end += 1
        return start, end

    up, down = _grow(rows, y0 - top, min(len(rows), y1 - top))
    west, east = _grow(columns, x0 - left, min(len(columns), x1 - left))
    return left + west - 2, top + up - 2, left + east + 2, top + down + 2


def _find_bands(
    rgb: Any, lines: list[tuple[tuple[int, int, int, int], tuple[float, float, float]]]
) -> list[tuple[tuple[int, int, int, int], tuple[float, float, float]]]:
    """Các ô, dải tô màu có chữ bên trong; đáy và đỉnh của chúng không được cắt lệch khỏi chữ."""
    import cv2
    import numpy as np

    paper = np.median(rgb[::7, ::7].reshape(-1, 3), axis=0)
    bands: list[tuple[tuple[int, int, int, int], tuple[float, float, float]]] = []
    for (x0, y0, x1, y1), color in lines:
        tone = np.array(color) * 255
        if np.abs(tone - paper).max() < 24 or any(
            b[0] <= x0 + 3 and b[1] <= y0 + 3 and b[2] >= x1 - 3 and b[3] >= y1 - 3 for b, _ in bands
        ):
            continue
        same = (np.abs(rgb.astype(np.int16) - tone.astype(np.int16)).max(axis=2) < 26).astype(np.uint8)
        # Bỏ các nét mảnh cùng màu (khung viền) dính vào dải
        same = cv2.morphologyEx(same, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(same, connectivity=4)
        inside = labels[y0:y1, x0:x1]
        inside = inside[inside > 0]
        if not inside.size:
            continue
        x, y, w, h, area = stats[np.bincount(inside).argmax()]
        if w >= (x1 - x0) * 0.9 and h >= (y1 - y0) * 0.9 and area > w * h * 0.5:
            bands.append(((int(x), int(y), int(x + w), int(y + h)), color))
    return bands


def _stack_lines(lines: list[ScannedLine]) -> list[list[ScannedLine]]:
    """Gom các dòng nằm sát dưới nhau và cao gần bằng nhau thành khối."""
    blocks: list[list[ScannedLine]] = []
    for line in sorted(lines, key=lambda item: (item.rect.y0, item.rect.x0)):
        for block in reversed(blocks):
            last = block[-1].rect
            overlap = min(last.x1, line.rect.x1) - max(last.x0, line.rect.x0)
            tall = max(last.height, line.rect.height)
            if (
                overlap > min(last.width, line.rect.width) * 0.5
                and line.rect.y0 - last.y1 <= last.height * 0.75
                and _same_ink(block[-1].ink, line.ink)
                and line.rect.y0 > last.y0 + last.height * 0.5
                and tall <= min(last.height, line.rect.height) * 1.35
            ):
                block.append(line)
                break
        else:
            blocks.append([line])
    return blocks


def _same_row_pieces(lines: list[ScannedLine]) -> list[list[ScannedLine]]:
    """Các mẩu của cùng một dòng mà OCR đọc rời nhau."""
    rows: list[list[ScannedLine]] = []
    for line in sorted(lines, key=lambda item: item.rect.x0):
        for row in rows:
            last = row[-1].rect
            tall = max(last.height, line.rect.height)
            if (
                abs((last.y0 + last.y1) - (line.rect.y0 + line.rect.y1)) < tall * 0.4
                and -tall < line.rect.x0 - last.x1 < tall * 0.5
                and tall <= min(last.height, line.rect.height) * 1.35
                and _same_ink(row[-1].ink, line.ink)
            ):
                row.append(line)
                break
        else:
            rows.append([line])
    return [row for row in rows if len(row) > 1]


def read_scanned_page(
    frame: Any, settings: PaddleLayoutSettings, source_lang: str, rendered: tuple[Any, float, float]
) -> ScannedPage:
    """Chạy được trong luồng riêng: chỉ dùng ảnh đã vẽ, không đụng đến trang PDF."""
    import cv2
    import pymupdf

    if not settings.enabled or not settings.ocr_scanned_pdf:
        return ScannedPage()
    rgb, scale_x, scale_y = rendered
    found = [item for item in _read_text(rgb[:, :, ::-1].copy(), source_lang) if item[2] >= 0.45]
    if not found:
        return ScannedPage()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    lines: list[ScannedLine] = []
    strokes: list[float] = []
    pixel_boxes: list[tuple[tuple[int, int, int, int], tuple[float, float, float]]] = []

    def _to_points(box: tuple[int, int, int, int]) -> Any:
        return pymupdf.Rect(
            box[0] / scale_x + frame.x0, box[1] / scale_y + frame.y0,
            box[2] / scale_x + frame.x0, box[3] / scale_y + frame.y0,
        )

    for (px0, py0, px1, py1), text, _ in found:
        rect = pymupdf.Rect(px0 / scale_x, py0 / scale_y, px1 / scale_x, py1 / scale_y)
        rect = (rect + (frame.x0, frame.y0, frame.x0, frame.y0)) & frame
        if rect.is_empty or rect.height < 4.0:
            continue
        box = (max(0, int(px0)), max(0, int(py0)), int(px1), int(py1))
        background, ink = _sample_region_colors(rgb, *box)
        area = _ink_area(rgb, box, background)
        pixel_boxes.append((box, background))
        lines.append(
            ScannedLine(rect, text, _letter_size(text, rect.width, rect.height), False, background, ink, _to_points(area))
        )
        strokes.append(_stroke(gray, box))
    if not lines:
        return ScannedPage()

    # Các dòng của một khối cùng cỡ chữ; đo từng dòng thì sai số làm đoạn văn bị tách ra
    blocks = _stack_lines(lines)
    for block in blocks:
        sizes = sorted(line.size for line in block for _ in range(1 + len(line.text) // 10))
        for line in block:
            line.size = sizes[len(sizes) // 2]

    weights = sorted((line.size, len(line.text)) for line in lines)
    half, body = sum(n for _, n in weights) / 2, weights[0][0]
    for size, count in weights:
        half -= count
        body = size
        if half <= 0:
            break
    for row in _same_row_pieces(lines):
        longest = max(row, key=lambda line: len(line.text)).size
        for line in row:
            line.size = longest
    for block in blocks:
        near = 0.25 if len(block) >= 3 else 0.18
        for line in block:
            # Dòng vài chữ thì không đủ để đo cỡ
            close = 0.5 if len(line.text) < 4 else near
            size = body if abs(line.size - body) <= body * close else line.size
            line.size = max(6.0, min(48.0, size))

    same = sorted(s for s, line in zip(strokes, lines) if line.size == body and s > 0)
    usual = same[len(same) // 2] if same else 0.0
    # Độ đậm so với chữ thường của trang; chữ to thì nét dày theo cỡ chữ
    weight = {
        id(line): stroke / usual / _expected_stroke(line.size / body) if usual else 0.0
        for line, stroke in zip(lines, strokes)
    }
    for block in blocks:
        for line in block:
            line.bold = weight[id(line)] >= 1.3
        # Một dòng đo lệch trong đoạn văn không phải là chữ đậm
        heavy = sum(len(line.text) for line in block if line.bold)
        # Tiêu đề đứng liền trên đoạn văn: các dòng đầu đều đậm rõ
        title = list(itertools.takewhile(lambda line: weight[id(line)] >= 1.4, block))
        if len(block) >= 3 and heavy < sum(len(line.text) for line in block) * 0.7:
            for line in block[len(title) :]:
                line.bold = False

    rules = [tuple(_to_points(rule)) for rule in _find_rules(gray, (scale_x + scale_y) / 2)]
    # Gạch ngang của chữ lớn không phải đường kẻ
    rules = [
        rule for rule in rules
        if not any(
            line.rect.x0 - 1 <= rule[0] and rule[2] <= line.rect.x1 + 1
            and line.rect.y0 + 1 <= rule[1] and rule[3] <= line.rect.y1 - 1
            for line in lines
        )
    ]
    bands = [(_to_points(box), color) for box, color in _find_bands(rgb, pixel_boxes)]
    return ScannedPage(lines, rules, bands)


def build_text_page(frame: Any, scanned: ScannedPage) -> tuple[Any, dict[str, Any]]:
    """`(trang tạm, chữ của trang)` theo dạng của `page.get_text("dict")`."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=frame.width, height=frame.height)
    for band, color in scanned.bands:
        page.draw_rect(band, color=None, fill=color, width=0)
    for x0, y0, x1, y1 in scanned.rules:
        if x1 - x0 >= y1 - y0:
            y0 = y1 = (y0 + y1) / 2
        else:
            x0 = x1 = (x0 + x1) / 2
        page.draw_line((x0, y0), (x1, y1), width=0.5)

    for line in scanned.lines:
        baseline = line.rect.y1 - line.rect.height * 0.24
        # Chữ chỉ để dò bảng, nên không cần đúng nội dung
        filler = "x" * max(1, int(line.rect.width / line.size / 0.5))
        page.insert_text((line.rect.x0, baseline), filler, fontsize=line.size, fontname="helv")

    def _as_line(line: ScannedLine) -> dict[str, Any]:
        # Khung OCR cao hơn chữ thật
        spare = max(0.0, line.rect.height - line.size * 1.2) / 2
        bbox = (line.rect.x0, line.rect.y0 + spare, line.rect.x1, line.rect.y1 - spare)
        span = {
            "text": line.text, "size": line.size, "flags": 16 if line.bold else 0,
            "font": "Scan-Bold" if line.bold else "Scan", "color": int(line.ink[1:], 16),
            "bbox": bbox, "origin": (bbox[0], bbox[3] - line.size * 0.24),
        }
        return {"dir": (1.0, 0.0), "wmode": 0, "bbox": bbox, "spans": [span]}

    text = {"blocks": [
        {"type": 0, "lines": [_as_line(line) for line in block]}
        for block in _stack_lines(scanned.lines)
    ]}
    return page, text
