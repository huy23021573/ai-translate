"""Phân tích bố cục tài liệu bằng Paddle (`PP-DocLayout`) và đọc chữ PDF scan (`PP-OCR`).

Cách kết hợp để giữ cấu trúc PDF ngay trên máy:
1. `PP-DocLayout` (qua `paddleocr.LayoutDetection`) nhìn trang đã vẽ trong RAM
   (không ghi file tạm ra đĩa!) để tìm tọa độ và thứ tự đọc của:
   - khối `title` / `text` / `header_footer` (tách riêng các cột của tạp chí, bài báo)
   - vùng `table`
   - vùng `protected` (`formula`, `chart`, `figure`, `image`, `seal`, `page_number`), KHÔNG BAO GIỜ
     được ghi đè hay gộp vào đoạn văn xung quanh.
2. Với PDF có chữ, `pdf_translator.py` kết hợp các vùng này với tọa độ chữ, cỡ chữ,
   độ đậm/nghiêng và màu `#RRGGBB` chính xác từ `PyMuPDF`.
3. Với PDF scan hoặc chỉ có ảnh, `PaddleOCR` (`PP-OCRv5`) tự đọc các dòng chữ, gom thành đoạn,
   lấy màu giấy và màu mực quanh đó, để dịch ngay tại chỗ trên bản scan.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from app.core.config import PaddleLayoutSettings

# Lưu model PaddleX / PP-DocLayout trong `<thư mục dự án>/.paddlex_cache`
# để máy chủ không có mạng hoặc tài khoản bị giới hạn quyền vẫn chạy được ngay.
_DEFAULT_LOCAL_PDX_CACHE = str(Path(__file__).resolve().parents[2] / ".paddlex_cache")
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", _DEFAULT_LOCAL_PDX_CACHE)
# Bỏ bước kiểm tra kho model 5 giây của PaddleX khi khởi động / khi không có mạng
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
# Tránh lỗi `ConvertPirAttribute2RuntimeAttribute` của Paddle 3.3 (PIR + oneDNN) trên CPU Windows
os.environ.setdefault("FLAGS_use_mkldnn", "0")

logger = logging.getLogger("hybrid_translate")

RegionKind = Literal["title", "text", "header_footer", "table", "protected"]

_TITLE_LABELS = {"doc_title", "paragraph_title", "title"}
_HEADER_FOOTER_LABELS = {"header", "footer"}
_TABLE_LABELS = {"table"}
_PROTECTED_LABELS = {
    "image",
    "figure",
    "chart",
    "formula",
    "display_formula",
    "inline_formula",
    "formula_number",
    "seal",
    "signature",
    "qrcode",
    "barcode",
    "header_image",
    "footer_image",
    "algorithm",
    "number",
    "page_number",
}
_TEXT_LABELS = {
    "text",
    "abstract",
    "content",
    "list",
    "reference",
    "reference_content",
    "footnote",
    "vision_footnote",
    "figure_title",
    "table_title",
    "chart_title",
    "caption",
    "aside_text",
}


def classify_paddle_label(raw_label: str) -> RegionKind:
    norm = (raw_label or "").strip().lower().replace(" ", "_")
    if norm in _TITLE_LABELS:
        return "title"
    if norm in _HEADER_FOOTER_LABELS:
        return "header_footer"
    if norm in _TABLE_LABELS:
        return "table"
    if norm in _PROTECTED_LABELS:
        return "protected"
    if norm in _TEXT_LABELS or "title" in norm or "text" in norm:
        return "text"
    return "text"


@dataclass(slots=True)
class PaddleLayoutRegion:
    region_id: int
    kind: RegionKind
    label: str
    rect: Any  # pymupdf.Rect theo tọa độ điểm của trang PDF
    score: float



_LAYOUT_LOCK = threading.Lock()
_LAYOUT_MODELS: dict[str, Any] = {}
_LAYOUT_UNAVAILABLE = False

_OCR_LOCK = threading.Lock()
_OCR_MODELS: dict[str, Any] = {}
_OCR_UNAVAILABLE: set[str] = set()


def _get_layout_detector(model_name: str) -> Any | None:
    global _LAYOUT_UNAVAILABLE
    if _LAYOUT_UNAVAILABLE:
        return None

    key = (model_name or "PP-DocLayout-M").strip()
    with _LAYOUT_LOCK:
        if key in _LAYOUT_MODELS:
            return _LAYOUT_MODELS[key]
        try:
            from paddleocr import LayoutDetection

            try:
                detector = LayoutDetection(model_name=key, enable_mkldnn=False)
            except TypeError:
                detector = LayoutDetection(model_name=key)
            except Exception:
                # Dùng model PP-DocLayout có sẵn của PaddleOCR nếu tên model không khớp
                detector = LayoutDetection(enable_mkldnn=False)
            _LAYOUT_MODELS[key] = detector
            return detector
        except Exception as exc:
            logger.warning("Paddle LayoutDetection unavailable, falling back to PyMuPDF geometry: %s", exc)
            _LAYOUT_UNAVAILABLE = True
            return None


# PaddleOCR không có bộ đọc cho các chữ này; đọc bằng bộ khác chỉ ra chữ vô nghĩa
_UNREADABLE_LANGS = frozenset({"lo", "km", "he"})


def _ocr_model_for_source(source_lang: str) -> str:
    """Model nhận chữ theo hệ chữ; tiếng Trung, Nhật, Anh dùng chung một model."""
    scripts = {
        "vi": "latin", "fr": "latin", "de": "latin", "es": "latin", "it": "latin", "pt": "latin",
        "id": "latin",
        "ko": "korean", "ru": "eslav", "ar": "arabic", "th": "th", "hi": "devanagari",
    }  # fmt: skip
    script = scripts.get(source_lang)
    return f"{script}_PP-OCRv5_mobile_rec" if script else "PP-OCRv5_mobile_rec"


def _get_ocr_engine(source_lang: str) -> Any | None:
    if source_lang in _UNREADABLE_LANGS:
        return None
    model = _ocr_model_for_source(source_lang)
    with _OCR_LOCK:
        if model in _OCR_UNAVAILABLE:
            return None
        if model in _OCR_MODELS:
            return _OCR_MODELS[model]
        options = {
            "text_detection_model_name": "PP-OCRv5_mobile_det",
            "text_recognition_model_name": model,
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
        }
        # onnxruntime đọc nhanh gấp khoảng 5 lần Paddle trên CPU; thiếu nó thì vẫn đọc được bằng Paddle
        for speed in ({"engine": "onnxruntime"}, {"enable_mkldnn": False}):
            try:
                from paddleocr import PaddleOCR

                _OCR_MODELS[model] = PaddleOCR(**options, **speed)
                return _OCR_MODELS[model]
            except Exception as exc:  # noqa: BLE001 - thử cách chạy kế tiếp
                logger.warning("PaddleOCR engine %s failed for %s: %s", speed, model, exc)
        _OCR_UNAVAILABLE.add(model)
        return None


def render_page_rgb_array(page: Any, dpi: int = 144) -> tuple[Any, float, float]:
    """Vẽ `pymupdf.Page` thành mảng RGB `(H, W, 3)` trong bộ nhớ, kèm `(scale_x, scale_y)`."""
    import numpy as np

    safe_dpi = max(72, min(220, dpi))
    pix = page.get_pixmap(dpi=safe_dpi, alpha=False)
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    scale_x = pix.width / max(1.0, float(page.rect.width))
    scale_y = pix.height / max(1.0, float(page.rect.height))
    return rgb, scale_x, scale_y


def _parse_layout_boxes_from_result(raw_output: Any) -> list[dict[str, Any]]:
    """Đưa dữ liệu khung của PaddleOCR 3.x / PaddleX về cùng một dạng."""
    extracted: list[dict[str, Any]] = []
    if raw_output is None:
        return extracted

    for res in raw_output:
        boxes = None
        if isinstance(res, dict):
            boxes = res.get("boxes")
            if boxes is None and isinstance(res.get("res"), dict):
                boxes = res["res"].get("boxes")
        if boxes is None and hasattr(res, "get"):
            try:
                boxes = res.get("boxes")
            except Exception:
                boxes = None
        if boxes is None and hasattr(res, "json"):
            j = res.json
            if isinstance(j, dict):
                boxes = j.get("boxes") or (
                    j.get("res", {}).get("boxes") if isinstance(j.get("res"), dict) else None
                )
        if isinstance(boxes, list):
            extracted.extend(b for b in boxes if isinstance(b, dict))
    return extracted


def detect_page_layout_sync(
    page: Any,
    settings: PaddleLayoutSettings,
    *,
    pre_rendered: tuple[Any, float, float] | None = None,
) -> list[PaddleLayoutRegion]:
    """Chạy `PP-DocLayout` cho một trang PDF (nên gọi qua `asyncio.to_thread`)."""
    if not settings.enabled:
        return []

    detector = _get_layout_detector(settings.layout_model)
    if detector is None:
        return []

    import pymupdf

    try:
        rgb, scale_x, scale_y = pre_rendered or render_page_rgb_array(
            page, dpi=settings.render_dpi
        )
        # PaddleCV cần thứ tự màu BGR
        bgr = rgb[:, :, ::-1].copy()
        try:
            raw_out = detector.predict(bgr, batch_size=1, layout_nms=True)
        except TypeError:
            raw_out = detector.predict(bgr)

        raw_boxes = _parse_layout_boxes_from_result(raw_out)
    except Exception as exc:
        logger.warning("Paddle layout prediction failed on page, falling back to geometry: %s", exc)
        return []

    p_x0 = float(page.rect.x0)
    p_y0 = float(page.rect.y0)
    regions: list[PaddleLayoutRegion] = []

    for b in raw_boxes:
        score = float(b.get("score") or 0.0)
        if score < settings.score_threshold:
            continue
        coord = b.get("coordinate") or b.get("bbox")
        if not coord or len(coord) < 4:
            continue
        x0 = p_x0 + float(coord[0]) / scale_x
        y0 = p_y0 + float(coord[1]) / scale_y
        x1 = p_x0 + float(coord[2]) / scale_x
        y1 = p_y0 + float(coord[3]) / scale_y
        rect = pymupdf.Rect(x0, y0, x1, y1) & page.rect
        if rect.is_empty or rect.width < 6.0 or rect.height < 5.0:
            continue

        label = str(b.get("label") or "text")
        regions.append(
            PaddleLayoutRegion(
                region_id=len(regions),
                kind=classify_paddle_label(label),
                label=label,
                rect=rect,
                score=score,
            )
        )

    return regions


def _sample_region_colors(
    rgb: Any, px0: int, py0: int, px1: int, py1: int
) -> tuple[tuple[float, float, float], str]:
    """Ước lượng màu nền `(r, g, b)` trong `0..1` và màu mực `#rrggbb` từ một mảnh ảnh."""
    import numpy as np

    h, w, _ = rgb.shape
    x0 = max(0, min(w - 1, px0))
    y0 = max(0, min(h - 1, py0))
    x1 = max(x0 + 1, min(w, px1))
    y1 = max(y0 + 1, min(h, py1))

    patch = rgb[y0:y1, x0:x1]
    if patch.size == 0:
        return (1.0, 1.0, 1.0), "#111111"

    # Các điểm ảnh ở viền khung cho biết màu nền giấy tại chỗ đó
    border_pixels = np.concatenate(
        [
            patch[0, :, :],
            patch[-1, :, :],
            patch[:, 0, :],
            patch[:, -1, :],
        ],
        axis=0,
    )
    bg_med = np.median(border_pixels, axis=0)
    bg_rgb = (
        round(float(bg_med[0]) / 255.0, 4),
        round(float(bg_med[1]) / 255.0, 4),
        round(float(bg_med[2]) / 255.0, 4),
    )

    # Điểm ảnh của mực: những điểm khác màu nền nhiều nhất
    flat = patch.reshape(-1, 3).astype(np.float32)
    dists = np.linalg.norm(flat - bg_med.astype(np.float32), axis=1)
    max_dist = float(np.max(dists)) if dists.size else 0.0
    if max_dist < 35.0:
        return bg_rgb, "#111111"

    # Mép chữ bị nhòe nên nhạt hơn: chỉ lấy phần lõi của nét
    ink_mask = dists >= max_dist * 0.8
    ink_pixels = flat[ink_mask]
    if ink_pixels.size == 0:
        return bg_rgb, "#111111"
    ink_med = np.median(ink_pixels, axis=0)
    ir, ig, ib = int(ink_med[0]), int(ink_med[1]), int(ink_med[2])
    if max(ir, ig, ib) < 110 and max(ir, ig, ib) - min(ir, ig, ib) < 25:
        return bg_rgb, "#111111"  # Mực đen
    return bg_rgb, f"#{ir:02x}{ig:02x}{ib:02x}"


def _is_slanted_box(points: Any) -> bool:
    """Chữ chéo như dấu chìm. Trang scan đặt lệch chỉ nghiêng vài độ."""
    dx = float(points[1][0]) - float(points[0][0])
    dy = float(points[1][1]) - float(points[0][1])
    return min(abs(dx), abs(dy)) > 0.2 * max(abs(dx), abs(dy), 1.0)


def _without_slanted(lines: list[tuple[Any, str, float, bool]]) -> list[tuple[Any, str, float]]:
    """Bỏ chữ chéo để nó được giữ nguyên trong ảnh; khung đứng của nó che lên cả nội dung khác.

    Cả trang đều chéo thì đó là trang scan bị xoay, vẫn phải đọc.
    """
    upright = [line[:3] for line in lines if not line[3]]
    return upright or [line[:3] for line in lines]


def _parse_ocr_lines(raw_ocr: Any) -> list[tuple[tuple[float, float, float, float], str, float]]:
    """Đưa kết quả OCR của PaddleOCR 3.x và 2.x về dạng `((xmin, ymin, xmax, ymax), text, score)`."""
    lines: list[tuple[tuple[float, float, float, float], str, float, bool]] = []
    if not raw_ocr:
        return []

    # Dạng `predict()` của PaddleOCR 3.x: danh sách dict có `rec_texts`, `rec_scores`, `rec_boxes`/`dt_polys`
    first = raw_ocr[0] if isinstance(raw_ocr, list) and raw_ocr else None
    if isinstance(first, dict) or hasattr(first, "get"):
        for res in raw_ocr:
            data = res
            if hasattr(res, "json") and isinstance(res.json, dict):
                data = res.json.get("res", res.json)
            texts = data.get("rec_texts") or []
            scores = data.get("rec_scores") or []
            boxes = data.get("rec_boxes")
            polys = data.get("rec_polys") or data.get("dt_polys")
            for i, txt in enumerate(texts):
                s_txt = str(txt or "").strip()
                if not s_txt:
                    continue
                sc = float(scores[i]) if i < len(scores) else 0.9
                if boxes is not None and i < len(boxes):
                    b = boxes[i]
                    bbox = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                elif polys is not None and i < len(polys):
                    pts = polys[i]
                    xs = [float(p[0]) for p in pts]
                    ys = [float(p[1]) for p in pts]
                    bbox = (min(xs), min(ys), max(xs), max(ys))
                else:
                    continue
                # `dt_polys` có thể nhiều hơn số dòng đọc được nên không dùng để đo góc
                corners = data.get("rec_polys")
                slanted = corners is not None and i < len(corners) and _is_slanted_box(corners[i])
                lines.append((bbox, s_txt, sc, slanted))
        return _without_slanted(lines)

    # Dạng `ocr()` của PaddleOCR 2.x: `[[ [ [[x1,y1],...], (text, score) ], ... ]]`
    page_items = raw_ocr[0] if (isinstance(raw_ocr, list) and raw_ocr and isinstance(raw_ocr[0], list)) else raw_ocr
    for entry in page_items or []:
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            continue
        pts, rec = entry[0], entry[1]
        if not isinstance(rec, (list, tuple)) or len(rec) < 2:
            continue
        s_txt = str(rec[0] or "").strip()
        sc = float(rec[1] or 0.0)
        if not s_txt:
            continue
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        lines.append(((min(xs), min(ys), max(xs), max(ys)), s_txt, sc, _is_slanted_box(pts)))
    return _without_slanted(lines)
