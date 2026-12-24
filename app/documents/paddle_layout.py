"""PaddlePaddle Document Layout Analysis (`PP-DocLayout`) & Scanned-PDF OCR (`PP-OCR`) engine.

Hybrid architecture for Cloud-grade local PDF structure preservation:
1. `PP-DocLayout` (via `paddleocr.LayoutDetection`) inspects the rendered page visually in RAM
   (zero temp files on disk!) to detect exact bounding coordinates & reading order of:
   - `title` / `text` / `header_footer` blocks (isolating multi-column magazine/academic layouts)
   - `table` regions
   - `protected` regions (`formula`, `chart`, `figure`, `image`, `seal`, `page_number`) that must
     NEVER be overwritten or merged into surrounding prose.
2. For digital PDFs, `pdf_translator.py` fuses these visual layout regions with `PyMuPDF`'s exact
   vector glyph coordinates, font sizes, bold/italic weights, and `#RRGGBB` colors.
3. For scanned / image-only PDF pages (0 vector text spans), `PaddleOCR` (`PP-OCRv5`) automatically
   recognizes text lines, groups them into coherent layout paragraphs, samples local paper
   background & ink colors, and enables seamless in-place translation of scanned documents.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from app.core.config import PaddleLayoutSettings
from app.documents.batch_translator import is_translatable_segment

# Store PaddleX / PP-DocLayout cached weights inside `<project_root>/.paddlex_cache`
# so offline servers, restricted service accounts, and sandboxes work out of the box.
_DEFAULT_LOCAL_PDX_CACHE = str(Path(__file__).resolve().parents[2] / ".paddlex_cache")
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", _DEFAULT_LOCAL_PDX_CACHE)
# Skip PaddleX's 5-second remote model-hoster ping on startup / offline LAN servers
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
# Avoid Paddle 3.3 Windows CPU PIR + oneDNN `ConvertPirAttribute2RuntimeAttribute` crash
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
    rect: Any  # pymupdf.Rect in PDF page point coordinates
    score: float


@dataclass(slots=True)
class ScannedOcrBlock:
    rect: Any  # pymupdf.Rect in PDF page point coordinates
    text: str
    font_size: float
    is_bold: bool
    align: str
    bg_fill_rgb: tuple[float, float, float]
    ink_color_hex: str


_LAYOUT_LOCK = threading.Lock()
_LAYOUT_MODELS: dict[str, Any] = {}
_LAYOUT_UNAVAILABLE = False

_OCR_LOCK = threading.Lock()
_OCR_MODELS: dict[str, Any] = {}
_OCR_UNAVAILABLE = False


def is_paddle_available() -> bool:
    """Return True if `paddle` and `paddleocr` are importable in the current environment."""
    try:
        import paddle  # noqa: F401
        import paddleocr  # noqa: F401

        return True
    except Exception:
        return False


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
                # Fallback to PaddleOCR's default built-in PP-DocLayout model if alias differs
                detector = LayoutDetection(enable_mkldnn=False)
            _LAYOUT_MODELS[key] = detector
            return detector
        except Exception as exc:
            logger.warning("Paddle LayoutDetection unavailable, falling back to PyMuPDF geometry: %s", exc)
            _LAYOUT_UNAVAILABLE = True
            return None


def _ocr_lang_for_source(source_lang: str) -> str:
    mapping = {
        "en": "en",
        "vi": "vi",
        "ja": "japan",
        "ko": "korean",
        "zh-CN": "ch",
        "zh-TW": "chinese_cht",
    }
    return mapping.get(source_lang, "ch")


def _get_ocr_engine(source_lang: str) -> Any | None:
    global _OCR_UNAVAILABLE
    if _OCR_UNAVAILABLE:
        return None

    ocr_lang = _ocr_lang_for_source(source_lang)
    with _OCR_LOCK:
        if ocr_lang in _OCR_MODELS:
            return _OCR_MODELS[ocr_lang]
        try:
            from paddleocr import PaddleOCR

            try:
                # Fast CPU PP-OCRv5 mobile pipeline (~8.5x faster than server/medium on CPU)
                if source_lang in {"auto", "en", "zh-CN", "ja"}:
                    engine = PaddleOCR(
                        text_detection_model_name="PP-OCRv5_mobile_det",
                        text_recognition_model_name="PP-OCRv5_mobile_rec",
                        use_doc_orientation_classify=False,
                        use_doc_unwarping=False,
                        use_textline_orientation=False,
                        enable_mkldnn=False,
                    )
                else:
                    engine = PaddleOCR(
                        lang=ocr_lang,
                        use_doc_orientation_classify=False,
                        use_doc_unwarping=False,
                        use_textline_orientation=False,
                        enable_mkldnn=False,
                    )
            except TypeError:
                # PaddleOCR 2.x compatibility signature
                engine = PaddleOCR(
                    use_angle_cls=False,
                    lang=ocr_lang,
                    show_log=False,
                    enable_mkldnn=False,
                )
            _OCR_MODELS[ocr_lang] = engine
            return engine
        except Exception as exc:
            logger.warning("PaddleOCR engine unavailable for scanned PDF fallback: %s", exc)
            _OCR_UNAVAILABLE = True
            return None


def render_page_rgb_array(page: Any, dpi: int = 144) -> tuple[Any, float, float]:
    """Render `pymupdf.Page` to an in-memory `(H, W, 3)` RGB numpy array + `(scale_x, scale_y)`."""
    import numpy as np

    safe_dpi = max(72, min(220, dpi))
    pix = page.get_pixmap(dpi=safe_dpi, alpha=False)
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    scale_x = pix.width / max(1.0, float(page.rect.width))
    scale_y = pix.height / max(1.0, float(page.rect.height))
    return rgb, scale_x, scale_y


def _parse_layout_boxes_from_result(raw_output: Any) -> list[dict[str, Any]]:
    """Normalize box dicts across PaddleOCR 3.x / PaddleX output wrappers."""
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
    """Run Paddle `PP-DocLayout` synchronously on one PDF page (intended for `asyncio.to_thread`)."""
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
        # PaddleCV expects BGR channel ordering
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
    """Estimate background fill `(r, g, b)` in `0..1` and text ink `#rrggbb` from image patch."""
    import numpy as np

    h, w, _ = rgb.shape
    x0 = max(0, min(w - 1, px0))
    y0 = max(0, min(h - 1, py0))
    x1 = max(x0 + 1, min(w, px1))
    y1 = max(y0 + 1, min(h, py1))

    patch = rgb[y0:y1, x0:x1]
    if patch.size == 0:
        return (1.0, 1.0, 1.0), "#111111"

    # Border pixels around the box represent the local paper/card background color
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

    # Foreground ink pixels: pixels with highest Euclidean distance from background median
    flat = patch.reshape(-1, 3).astype(np.float32)
    dists = np.linalg.norm(flat - bg_med.astype(np.float32), axis=1)
    max_dist = float(np.max(dists)) if dists.size else 0.0
    if max_dist < 35.0:
        return bg_rgb, "#111111"

    ink_mask = dists >= max(30.0, float(np.percentile(dists, 88)))
    ink_pixels = flat[ink_mask]
    if ink_pixels.size == 0:
        return bg_rgb, "#111111"
    ink_med = np.median(ink_pixels, axis=0)
    ir, ig, ib = int(ink_med[0]), int(ink_med[1]), int(ink_med[2])
    return bg_rgb, f"#{ir:02x}{ig:02x}{ib:02x}"


def _parse_ocr_lines(raw_ocr: Any) -> list[tuple[tuple[float, float, float, float], str, float]]:
    """Normalize OCR output into `((xmin, ymin, xmax, ymax), text, score)` across PaddleOCR 3.x & 2.x."""
    lines: list[tuple[tuple[float, float, float, float], str, float]] = []
    if not raw_ocr:
        return lines

    # PaddleOCR 3.x `predict()` format: list of result dicts with `rec_texts`, `rec_scores`, `rec_boxes`/`dt_polys`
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
                lines.append((bbox, s_txt, sc))
        return lines

    # PaddleOCR 2.x `ocr()` format: `[[ [ [[x1,y1],...], (text, score) ], ... ]]`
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
        lines.append(((min(xs), min(ys), max(xs), max(ys)), s_txt, sc))
    return lines


def extract_scanned_page_ocr_sync(
    page: Any,
    layout_regions: list[PaddleLayoutRegion],
    settings: PaddleLayoutSettings,
    *,
    source_lang: str = "auto",
    pre_rendered: tuple[Any, float, float] | None = None,
) -> list[ScannedOcrBlock]:
    """Recognize & group text blocks on a scanned/image-only PDF page using `PaddleOCR` + `PP-DocLayout`."""
    if not settings.enabled or not settings.ocr_scanned_pdf:
        return []

    ocr_engine = _get_ocr_engine(source_lang)
    if ocr_engine is None:
        return []

    import pymupdf

    try:
        rgb, scale_x, scale_y = pre_rendered or render_page_rgb_array(
            page, dpi=settings.render_dpi
        )
        bgr = rgb[:, :, ::-1].copy()
        if hasattr(ocr_engine, "predict"):
            raw_ocr = list(ocr_engine.predict(bgr))
        else:
            raw_ocr = ocr_engine.ocr(bgr, cls=False)
        parsed = _parse_ocr_lines(raw_ocr)
    except Exception as exc:
        logger.warning("PaddleOCR failed on scanned page: %s", exc)
        return []

    if not parsed:
        return []

    p_x0 = float(page.rect.x0)
    p_y0 = float(page.rect.y0)

    # Convert OCR pixel boxes to PDF point coordinates & match to PP-DocLayout paragraph boxes
    text_regions = [
        reg for reg in layout_regions if reg.kind in {"title", "text", "header_footer"}
    ]
    protected_regions = [reg for reg in layout_regions if reg.kind == "protected"]

    ocr_items: list[dict[str, Any]] = []
    for (px0, py0, px1, py1), txt, sc in parsed:
        if sc < 0.45:
            continue
        rx0 = p_x0 + px0 / scale_x
        ry0 = p_y0 + py0 / scale_y
        rx1 = p_x0 + px1 / scale_x
        ry1 = p_y0 + py1 / scale_y
        r_pt = pymupdf.Rect(rx0, ry0, rx1, ry1) & page.rect
        if r_pt.is_empty or r_pt.height < 4.0:
            continue

        cx = (r_pt.x0 + r_pt.x1) * 0.5
        cy = (r_pt.y0 + r_pt.y1) * 0.5

        # Skip OCR noise inside protected formula/chart/seal regions unless inside a text/caption region
        best_reg: PaddleLayoutRegion | None = None
        best_area = float("inf")
        for reg in text_regions:
            if (reg.rect.x0 - 2.0) <= cx <= (reg.rect.x1 + 2.0) and (
                reg.rect.y0 - 2.0
            ) <= cy <= (reg.rect.y1 + 2.0):
                area = reg.rect.width * reg.rect.height
                if area < best_area:
                    best_area = area
                    best_reg = reg

        if best_reg is None and any(
            pr.rect.x0 <= cx <= pr.rect.x1 and pr.rect.y0 <= cy <= pr.rect.y1
            for pr in protected_regions
        ):
            continue

        ocr_items.append(
            {
                "rect": r_pt,
                "px": (int(px0), int(py0), int(px1), int(py1)),
                "text": txt,
                "reg": best_reg,
            }
        )

    if not ocr_items:
        return []

    # Group OCR lines by shared PP-DocLayout paragraph region (or keep individual lines inside tables/unboxed)
    by_region: dict[int, list[dict[str, Any]]] = {}
    unboxed: list[dict[str, Any]] = []
    for it in ocr_items:
        reg = it["reg"]
        if reg is not None:
            by_region.setdefault(reg.region_id, []).append(it)
        else:
            unboxed.append(it)

    grouped: list[tuple[list[dict[str, Any]], PaddleLayoutRegion | None]] = []
    for _rid, items in by_region.items():
        items.sort(key=lambda x: (round(x["rect"].y0, 1), round(x["rect"].x0, 1)))
        grouped.append((items, items[0]["reg"]))

    # Merge vertically contiguous same-column unboxed OCR lines
    unboxed.sort(key=lambda x: (round(x["rect"].y0, 1), round(x["rect"].x0, 1)))
    open_cols: list[list[dict[str, Any]]] = []
    for it in unboxed:
        attached = False
        for col in reversed(open_cols):
            prev_r = col[-1]["rect"]
            cur_r = it["rect"]
            v_gap = cur_r.y0 - prev_r.y1
            same_left = abs(cur_r.x0 - prev_r.x0) <= 14.0
            h_overlap = min(cur_r.x1, prev_r.x1) - max(cur_r.x0, prev_r.x0)
            if (
                cur_r.y0 >= prev_r.y0 + prev_r.height * 0.5
                and -3.0 <= v_gap <= prev_r.height * 0.65
                and same_left
                and h_overlap > 4.0
            ):
                col.append(it)
                attached = True
                break
        if not attached:
            open_cols.append([it])
    for col in open_cols:
        grouped.append((col, None))

    grouped.sort(key=lambda g: (round(g[0][0]["rect"].y0, 1), round(g[0][0]["rect"].x0, 1)))

    blocks: list[ScannedOcrBlock] = []
    for lines_grp, reg in grouped:
        joined = " ".join(x["text"].strip() for x in lines_grp if x["text"].strip())
        if not is_translatable_segment(joined):
            continue

        u_rect = pymupdf.Rect(lines_grp[0]["rect"])
        px0 = min(x["px"][0] for x in lines_grp)
        py0 = min(x["px"][1] for x in lines_grp)
        px1 = max(x["px"][2] for x in lines_grp)
        py1 = max(x["px"][3] for x in lines_grp)
        for x in lines_grp[1:]:
            u_rect |= x["rect"]

        median_h = sorted(float(x["rect"].height) for x in lines_grp)[len(lines_grp) // 2]
        est_font_size = max(7.0, min(36.0, median_h * 0.76))
        is_title = reg is not None and reg.kind == "title"
        align = "center" if (is_title and u_rect.width < page.rect.width * 0.75) else "left"
        bg_rgb, ink_hex = _sample_region_colors(rgb, px0, py0, px1, py1)

        blocks.append(
            ScannedOcrBlock(
                rect=u_rect,
                text=joined,
                font_size=est_font_size,
                is_bold=is_title,
                align=align,
                bg_fill_rgb=bg_rgb,
                ink_color_hex=ink_hex,
            )
        )

    return blocks
