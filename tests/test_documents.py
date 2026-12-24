"""Tests for structure-preserving Word (.docx) and PDF (.pdf) document translation."""

from __future__ import annotations

import io
import re
import time
import unittest

from app.core.config import Settings
from app.core.observability import MetricsCollector
from app.documents.service import DocumentTranslationService
from app.pipeline.cache import InMemoryTranslationCache
from app.pipeline.glossary import Glossary
from app.pipeline.service import TranslationService
from app.providers.base import ProviderRequest, ProviderResult
from app.routing.router import TranslationRouter
from tests.fakes import FakeProvider

try:
    import docx
    import pymupdf
    from docx.shared import RGBColor
    from fastapi.testclient import TestClient

    from app.main import create_app

    HAS_DOC_DEPS = True
except ImportError:
    HAS_DOC_DEPS = False

_SEG_RE = re.compile(r'<seg\s+id=["\']?(\d+)["\']?\s*>([\s\S]*?)</seg>', re.IGNORECASE)


class _BatchAwareDocFakeProvider(FakeProvider):
    """Fake LLM provider that honors `<seg id="N">...</seg>` batch protocol and `<rN>` inline tags."""

    def __init__(self, *, name: str, kind: str, is_internal: bool, prefix: str) -> None:
        super().__init__(name=name, kind=kind, is_internal=is_internal)  # type: ignore[arg-type]
        self.prefix = prefix

    def _translate_piece(self, text: str, target_lang: str) -> str:
        if target_lang == "ja":
            return re.sub(
                r"(<r\d+>)([\s\S]*?)(</r\d+>)",
                lambda m: f"{m.group(1)}翻訳された太字{m.group(3)}",
                text,
            ) if "<r" in text else "明日の会議の報告書です。"

        # Default Vietnamese output with full diacritics while keeping <rN> tags intact
        if "<r" in text:
            return re.sub(
                r"(<r\d+>)([\s\S]*?)(</r\d+>)",
                lambda m: f"{m.group(1)}{self.prefix} {m.group(2)} đã dịch{m.group(3)}",
                text,
            )
        return f"{self.prefix} Bản dịch Tiếng Việt: {text}"

    async def translate(self, request: ProviderRequest) -> ProviderResult:
        self.calls.append(request)
        matches = list(_SEG_RE.finditer(request.text))
        if matches:
            out_lines = []
            for m in matches:
                seg_id = m.group(1)
                seg_body = m.group(2)
                tr = self._translate_piece(seg_body, request.target_lang)
                out_lines.append(f'<seg id="{seg_id}">{tr}</seg>')
            return ProviderResult(
                translated_text="\n".join(out_lines),
                provider_name=self.name,
                model_name=self.model_name,
                input_tokens=30,
                output_tokens=35,
            )
        return ProviderResult(
            translated_text=self._translate_piece(request.text, request.target_lang),
            provider_name=self.name,
            model_name=self.model_name,
            input_tokens=15,
            output_tokens=18,
        )


def _make_sample_docx() -> bytes:
    document = docx.Document()

    # Header & Footer
    section = document.sections[0]
    section.header.paragraphs[0].text = "Quarterly Engineering Report"
    section.footer.paragraphs[0].text = "Confidential Footer Note"

    # Heading 1
    document.add_heading("System Architecture Overview", level=1)

    # Mixed inline formatting paragraph (Normal + Bold Colored + Normal)
    p = document.add_paragraph()
    r1 = p.add_run("Please check the ")
    r2 = p.add_run("deployment pipeline")
    r2.bold = True
    r2.font.color.rgb = RGBColor(0x25, 0x63, 0xEB)
    p.add_run(" before release.")

    # Table with merged header row + numeric cell
    table = document.add_table(rows=2, cols=2)
    merged = table.cell(0, 0).merge(table.cell(0, 1))
    merged.text = "Service Summary Table"
    table.cell(1, 0).text = "Active Workers"
    table.cell(1, 1).text = "2048"  # Pure number -> must remain "2048"

    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


def _make_sample_pdf(*, include_pii_on_page2: bool = False, scan_only: bool = False) -> bytes:
    pdf = pymupdf.open()
    page1 = pdf.new_page(width=595, height=842)

    # Draw a colored header banner & table border (must survive redaction!)
    page1.draw_rect(
        pymupdf.Rect(40, 35, 555, 95),
        color=(0.15, 0.39, 0.92),
        fill=(0.93, 0.96, 1.0),
        width=1.5,
    )

    # Embed a tiny 2x2 PNG image (must survive redaction!)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8), False)
    pix.clear_with(200)
    page1.insert_image(pymupdf.Rect(500, 45, 540, 85), pixmap=pix)

    if not scan_only:
        page1.insert_text((55, 68), "Project Status Report", fontsize=16)
        # Two side-by-side columns
        page1.insert_text((55, 140), "Left column summary of architecture.", fontsize=11)
        page1.insert_text((310, 140), "Right column deployment schedule.", fontsize=11)
        # Pure numeric cell -> must not be sent for translation
        page1.insert_text((55, 200), "99.95%", fontsize=11)

        if include_pii_on_page2:
            page2 = pdf.new_page(width=595, height=842)
            page2.insert_text(
                (55, 80),
                "For inquiries contact alice@company.vn or call 0912 345 678.",
                fontsize=11,
            )

    raw = pdf.tobytes()
    pdf.close()
    return raw


def _build_doc_service(
    *, enable_paddle: bool = False
) -> tuple[DocumentTranslationService, dict[str, _BatchAwareDocFakeProvider]]:
    settings = Settings()
    settings.paddle_layout.enabled = enable_paddle
    providers = {
        "public_llm": _BatchAwareDocFakeProvider(
            name="public_llm", kind="public_llm", is_internal=False, prefix="[PUB]"
        ),
        "internal_llm": _BatchAwareDocFakeProvider(
            name="internal_llm", kind="internal_llm", is_internal=True, prefix="[INT]"
        ),
    }
    router = TranslationRouter(
        providers=providers,  # type: ignore[arg-type]
        routing_settings=settings.routing,
        circuit_settings=settings.circuit_breaker,
    )
    t_service = TranslationService(
        settings=settings,
        router=router,
        cache=InMemoryTranslationCache(max_items=200, ttl_seconds=60),
        base_glossary=Glossary(),
        metrics=MetricsCollector(),
    )
    return DocumentTranslationService(t_service, max_upload_mb=10), providers


@unittest.skipUnless(HAS_DOC_DEPS, "pymupdf / python-docx / fastapi not installed")
class TestDocumentTranslation(unittest.IsolatedAsyncioTestCase):
    async def test_docx_preserves_headings_inline_styles_tables_and_headers(self) -> None:
        doc_service, _ = _build_doc_service()
        # Use a clean non-confidential sample so it routes to public_llm
        raw_docx = _make_sample_docx()
        result = await doc_service.translate_document(
            raw_docx,
            filename="report.docx",
            source_lang="en",
            target_lang="vi",
            mode="public",
        )
        self.assertEqual(result.output_filename, "report.vi.docx")

        out_doc = docx.Document(io.BytesIO(result.content))
        # Heading 1 style preserved
        self.assertEqual(out_doc.paragraphs[0].style.name, "Heading 1")
        self.assertIn("System Architecture Overview", out_doc.paragraphs[0].text)
        self.assertIn("Tiếng Việt", out_doc.paragraphs[0].text)

        # Inline bold + RGB color preserved on the styled run!
        styled_p = out_doc.paragraphs[1]
        bold_runs = [r for r in styled_p.runs if r.bold]
        self.assertTrue(bold_runs, "Expected bold inline run to be preserved")
        self.assertEqual(str(bold_runs[0].font.color.rgb), "2563EB")

        # Table structure & merged cell + numeric cell intact
        self.assertEqual(len(out_doc.tables), 1)
        tbl = out_doc.tables[0]
        self.assertIn("Service Summary Table", tbl.cell(0, 0).text)
        self.assertEqual(tbl.cell(1, 1).text, "2048")

        # Header & footer translated
        self.assertIn("Quarterly Engineering Report", out_doc.sections[0].header.paragraphs[0].text)
        self.assertIn("Tiếng Việt", out_doc.sections[0].header.paragraphs[0].text)

    async def test_pdf_preserves_drawings_images_and_renders_unicode_vi_and_ja(self) -> None:
        doc_service, _ = _build_doc_service()
        raw_pdf = _make_sample_pdf()

        # 1. Translate EN -> VI
        res_vi = await doc_service.translate_document(
            raw_pdf,
            filename="architecture.pdf",
            source_lang="en",
            target_lang="vi",
            mode="public",
        )
        self.assertEqual(res_vi.output_filename, "architecture.vi.pdf")

        out_pdf = pymupdf.open(stream=res_vi.content, filetype="pdf")
        try:
            page = out_pdf[0]
            extracted = page.get_text()
            self.assertIn("Tiếng Việt", extracted)
            self.assertIn("99.95%", extracted)
            # Vector banner & embedded image survived redaction!
            self.assertGreaterEqual(len(page.get_drawings()), 1)
            self.assertEqual(len(page.get_images()), 1)
        finally:
            out_pdf.close()

        # 2. Reverse translate -> JA (verifies CJK font rendering in output PDF)
        res_ja = await doc_service.translate_document(
            raw_pdf,
            filename="architecture.pdf",
            source_lang="auto",
            target_lang="ja",
            mode="public",
        )
        out_ja = pymupdf.open(stream=res_ja.content, filetype="pdf")
        try:
            self.assertIn("会議", out_ja[0].get_text())
        finally:
            out_ja.close()

    async def test_whole_document_pii_locks_all_pages_to_internal_llm(self) -> None:
        doc_service, providers = _build_doc_service()
        pii_pdf = _make_sample_pdf(include_pii_on_page2=True)

        res = await doc_service.translate_document(
            pii_pdf,
            filename="contract.pdf",
            source_lang="en",
            target_lang="vi",
            mode="public",  # User left mode=public, but Page 2 has email + phone!
        )
        self.assertEqual(res.stats.privacy_level, "private")
        self.assertTrue(res.stats.pii_detected)
        # Critical invariant: ZERO segments (not even Page 1!) sent to public_llm
        self.assertEqual(len(providers["public_llm"].calls), 0)
        self.assertGreater(len(providers["internal_llm"].calls), 0)

    async def test_scan_only_pdf_raises_clear_format_error(self) -> None:
        doc_service, _ = _build_doc_service()
        scan_pdf = _make_sample_pdf(scan_only=True)
        from app.documents.docx_translator import DocumentFormatError

        with self.assertRaises(DocumentFormatError):
            await doc_service.translate_document(scan_pdf, filename="scan.pdf")

    def test_document_job_and_direct_file_api_endpoints(self) -> None:
        settings = Settings()
        settings.public_llm.backend = "mock"
        settings.internal_llm.backend = "mock"
        settings.paddle_layout.enabled = False
        app = create_app(settings)

        raw_docx = _make_sample_docx()
        with TestClient(app) as client:
            # 1. Direct file endpoint
            direct_res = client.post(
                "/v1/translate/file",
                files={
                    "file": (
                        "Báo cáo kỹ thuật.docx",
                        raw_docx,
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    )
                },
                data={"source_lang": "en", "target_lang": "vi", "mode": "public"},
            )
            self.assertEqual(direct_res.status_code, 200)
            self.assertIn("filename*=UTF-8''", direct_res.headers["content-disposition"])

            # 2. Async job workflow (start -> poll -> download)
            start_res = client.post(
                "/v1/translate/document",
                files={"file": ("spec.pdf", _make_sample_pdf(), "application/pdf")},
                data={"source_lang": "en", "target_lang": "vi", "mode": "internal"},
            )
            self.assertEqual(start_res.status_code, 200)
            job_id = start_res.json()["job_id"]

            status_data = {}
            for _ in range(30):
                poll_res = client.get(f"/v1/translate/document/{job_id}")
                self.assertEqual(poll_res.status_code, 200)
                status_data = poll_res.json()
                if status_data["status"] in {"completed", "failed"}:
                    break
                time.sleep(0.05)

            self.assertEqual(status_data.get("status"), "completed")
            self.assertEqual(status_data.get("privacy_level"), "private")

            dl_res = client.get(f"/v1/translate/document/{job_id}/download")
            self.assertEqual(dl_res.status_code, 200)
            self.assertEqual(dl_res.headers["content-type"], "application/pdf")
            self.assertTrue(dl_res.content.startswith(b"%PDF"))

            # 3. PDF side-by-side comparison metadata & PNG page rendering endpoints
            cmp_pdf = client.get(f"/v1/translate/document/{job_id}/comparison")
            self.assertEqual(cmp_pdf.status_code, 200)
            cmp_pdf_body = cmp_pdf.json()
            self.assertEqual(cmp_pdf_body["doc_type"], "pdf")
            self.assertEqual(cmp_pdf_body["page_count"], 1)
            self.assertTrue(cmp_pdf_body["pdf_pages"][0]["boxes"])
            self.assertTrue(cmp_pdf_body["items"])

            for side in ("original", "translated"):
                img_res = client.get(f"/v1/translate/document/{job_id}/page/{side}/1")
                self.assertEqual(img_res.status_code, 200)
                self.assertEqual(img_res.headers["content-type"], "image/png")
                self.assertTrue(img_res.content.startswith(b"\x89PNG\r\n\x1a\n"))

            # 4. DOCX structured comparison layout (headings, inline HTML, merged table colspan)
            start_docx = client.post(
                "/v1/translate/document",
                files={
                    "file": (
                        "report.docx",
                        raw_docx,
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    )
                },
                data={"source_lang": "en", "target_lang": "vi", "mode": "public"},
            )
            self.assertEqual(start_docx.status_code, 200)
            docx_job_id = start_docx.json()["job_id"]
            for _ in range(30):
                st = client.get(f"/v1/translate/document/{docx_job_id}").json()
                if st["status"] in {"completed", "failed"}:
                    break
                time.sleep(0.05)

            cmp_docx = client.get(f"/v1/translate/document/{docx_job_id}/comparison")
            self.assertEqual(cmp_docx.status_code, 200)
            docx_data = cmp_docx.json()
            self.assertEqual(docx_data["doc_type"], "docx")
            self.assertTrue(docx_data["docx_layout"])
            table_blocks = [b for b in docx_data["docx_layout"] if b["type"] == "table"]
            self.assertEqual(len(table_blocks), 1)
            # Merged first row cell must carry colspan=2
            self.assertEqual(table_blocks[0]["rows"][0][0]["colspan"], 2)

    async def test_pdf_preserves_multicol_bordered_and_borderless_table_columns_and_alignment(
        self,
    ) -> None:
        """Regression test: PDF table columns (bordered & borderless) must stay in their columns, never collapsing left."""
        pdf = pymupdf.open()
        page = pdf.new_page(width=595, height=842)

        # 1. Bordered 3-column x 3-row table: Col1=[50..200], Col2=[200..350], Col3=[350..500]
        col_xs = [50, 200, 350, 500]
        row_ys = [100, 136, 172, 208]
        for y in row_ys:
            page.draw_line((col_xs[0], y), (col_xs[-1], y), color=(0.2, 0.2, 0.2), width=1.0)
        for x in col_xs:
            page.draw_line((x, row_ys[0]), (x, row_ys[-1]), color=(0.2, 0.2, 0.2), width=1.0)

        rows_data = [
            ("Module", "Region", "Status"),
            ("Gateway", "Asia", "Ready"),
            ("Billing", "Europe", "Active"),
        ]
        for r_idx, (c1, c2, c3) in enumerate(rows_data):
            y_base = row_ys[r_idx] + 22
            # Col 1: left-aligned at x = 58
            page.insert_text((58, y_base), c1, fontsize=10.5)
            # Col 2: centered inside [200..350]
            w2 = pymupdf.get_text_length(c2, fontname="helv", fontsize=10.5)
            x2 = 200 + (150 - w2) * 0.5
            page.insert_text((x2, y_base), c2, fontsize=10.5)
            # Col 3: right-aligned near x = 492 inside [350..500]
            w3 = pymupdf.get_text_length(c3, fontname="helv", fontsize=10.5)
            x3 = 492 - w3
            page.insert_text((x3, y_base), c3, fontsize=10.5)

        # 2. Borderless 3-column rows below (no vertical lines, separated by X-gaps)
        for y_base, (b1, b2, b3) in [
            (270, ("Product", "Category", "Notes")),
            (296, (" Router", "Hardware", "Approved")),
        ]:
            page.insert_text((55, y_base), b1.strip(), fontsize=10.5)
            page.insert_text((240, y_base), b2, fontsize=10.5)
            page.insert_text((425, y_base), b3, fontsize=10.5)

        raw_pdf = pdf.tobytes()
        pdf.close()

        doc_service, _ = _build_doc_service()
        res = await doc_service.translate_document(
            raw_pdf,
            filename="table_layout.pdf",
            source_lang="en",
            target_lang="vi",
            mode="public",
        )

        out_pdf = pymupdf.open(stream=res.content, filetype="pdf")
        try:
            out_page = out_pdf[0]
            words = out_page.get_text("words")  # (x0, y0, x1, y1, word, block, line, wno)

            # Check bordered table band (y in 95..215)
            bordered_words = [w for w in words if 95 <= w[1] <= 215]
            col1_words = [w for w in bordered_words if 48 <= w[0] < 198]
            col2_words = [w for w in bordered_words if 200 <= w[0] < 348]
            col3_words = [w for w in bordered_words if 350 <= w[0] <= 502]

            self.assertGreaterEqual(len(col1_words), 3, "Col 1 must retain translated words")
            self.assertGreaterEqual(len(col2_words), 3, "Col 2 must NOT collapse into Col 1")
            self.assertGreaterEqual(len(col3_words), 3, "Col 3 must NOT collapse into Col 1/2")
            # Right-aligned Col 3 words must reach near the right border of Col 3 (~492)
            max_col3_x1 = max(w[2] for w in col3_words)
            self.assertGreaterEqual(max_col3_x1, 470.0)

            # Check borderless multi-column band (y in 252..325)
            borderless_words = [w for w in words if 252 <= w[1] <= 325]
            bl_col1 = [w for w in borderless_words if w[0] < 210]
            bl_col2 = [w for w in borderless_words if 225 <= w[0] < 405]
            bl_col3 = [w for w in borderless_words if w[0] >= 415]

            self.assertGreaterEqual(len(bl_col1), 2)
            self.assertGreaterEqual(len(bl_col2), 2, "Borderless Col 2 must stay at x >= 225")
            self.assertGreaterEqual(len(bl_col3), 2, "Borderless Col 3 must stay at x >= 415")
        finally:
            out_pdf.close()

    async def test_docx_preserves_vertical_rowspan_horizontal_colspan_and_tab_stops(self) -> None:
        """Regression test: DOCX tables with vMerge/gridSpan and tab-aligned paragraphs preserve column structure."""
        document = docx.Document()
        # 1. Tab-aligned 3-column line
        document.add_paragraph("Department\tOwner\tBudget Status")

        # 2. 3x3 Table with horizontal colspan=2 on Row 0 Col 1..2 and vertical rowspan=2 on Row 1..2 Col 0
        tbl = document.add_table(rows=3, cols=3)
        tbl.cell(0, 0).text = "Group"
        merged_top = tbl.cell(0, 1).merge(tbl.cell(0, 2))
        merged_top.text = "Quarterly Metrics"

        merged_side = tbl.cell(1, 0).merge(tbl.cell(2, 0))
        merged_side.text = "Platform Team"
        tbl.cell(1, 1).text = "Latency Target"
        tbl.cell(1, 2).text = "Passed"
        tbl.cell(2, 1).text = "Availability Goal"
        tbl.cell(2, 2).text = "Verified"

        buf = io.BytesIO()
        document.save(buf)

        doc_service, _ = _build_doc_service()
        result = await doc_service.translate_document(
            buf.getvalue(),
            filename="matrix.docx",
            source_lang="en",
            target_lang="vi",
            mode="public",
        )

        # Verify actual `.docx` preserves exact `\t` tab delimiters
        out_doc = docx.Document(io.BytesIO(result.content))
        tab_text = out_doc.paragraphs[0].text
        self.assertEqual(tab_text.count("\t"), 2, f"Expected 2 tab stops preserved, got: {tab_text!r}")
        tab_cols = tab_text.split("\t")
        self.assertIn("Department", tab_cols[0])
        self.assertIn("Owner", tab_cols[1])
        self.assertIn("Budget Status", tab_cols[2])

        # Verify preview `docx_layout` emits exact rowspan, colspan, and column widths
        table_layouts = [b for b in result.docx_layout if b["type"] == "table"]
        self.assertEqual(len(table_layouts), 1)
        t_lay = table_layouts[0]
        self.assertEqual(len(t_lay["col_widths"]), 3)
        self.assertAlmostEqual(sum(t_lay["col_widths"]), 100.0, delta=0.5)

        # Row 0: [colspan=1, colspan=2]
        self.assertEqual(len(t_lay["rows"][0]), 2)
        self.assertEqual(t_lay["rows"][0][0]["colspan"], 1)
        self.assertEqual(t_lay["rows"][0][1]["colspan"], 2)

        # Row 1: [rowspan=2, rowspan=1, rowspan=1]
        self.assertEqual(len(t_lay["rows"][1]), 3)
        self.assertEqual(t_lay["rows"][1][0]["rowspan"], 2)
        self.assertEqual(t_lay["rows"][1][1]["rowspan"], 1)
        self.assertEqual(t_lay["rows"][1][2]["rowspan"], 1)

        # Row 2: only 2 cells emitted because Col 0 is occupied by Row 1's rowspan=2!
        self.assertEqual(len(t_lay["rows"][2]), 2)

    async def test_paddle_hybrid_pdf_layout_formula_shielding_and_scanned_ocr(self) -> None:
        """Integration test: verifies Paddle layout formula protection + real PP-DocLayout-M & PaddleOCR on scanned PDF."""
        from app.documents.paddle_layout import PaddleLayoutRegion, is_paddle_available
        from app.documents.pdf_translator import _extract_page_slots

        # 1. Verify formula/seal protected-region shielding in `_extract_page_slots`
        pdf = pymupdf.open()
        p = pdf.new_page(width=595, height=842)
        p.insert_text((55, 90), "Introduction to the optimization theorem.", fontsize=12)
        p.insert_text((180, 160), "Sigma(x_i + alpha_j) = Beta_max", fontsize=12)
        p.insert_text((55, 230), "Conclusion of experimental evaluation.", fontsize=12)

        synthetic_regions = [
            PaddleLayoutRegion(
                region_id=0,
                kind="text",
                label="text",
                rect=pymupdf.Rect(50, 70, 520, 110),
                score=0.92,
            ),
            PaddleLayoutRegion(
                region_id=1,
                kind="protected",
                label="display_formula",
                rect=pymupdf.Rect(160, 140, 430, 180),
                score=0.95,
            ),
            PaddleLayoutRegion(
                region_id=2,
                kind="text",
                label="text",
                rect=pymupdf.Rect(50, 210, 520, 250),
                score=0.91,
            ),
        ]
        slots = _extract_page_slots(p, 0, layout_regions=synthetic_regions)
        slot_texts = [s.text for s in slots]
        pdf.close()

        self.assertEqual(len(slot_texts), 2)
        self.assertTrue(any("Introduction" in t for t in slot_texts))
        self.assertTrue(any("Conclusion" in t for t in slot_texts))
        # Protected formula region must NOT be extracted for redaction/translation!
        self.assertFalse(any("Sigma" in t for t in slot_texts))

        if not is_paddle_available():
            return

        # 2. Build a 100% raster SCANNED PDF (0 embedded text glyphs — pure PNG image of English text!)
        src_doc = pymupdf.open()
        sp = src_doc.new_page(width=595, height=400)
        sp.insert_text((70, 110), "Quarterly Security Report", fontsize=20)
        sp.insert_text(
            (70, 165),
            "Internal deployment architecture preserves strict data privacy.",
            fontsize=13,
        )
        raster_png = sp.get_pixmap(dpi=150, alpha=False).tobytes("png")
        src_doc.close()

        scanned_doc = pymupdf.open()
        scan_page = scanned_doc.new_page(width=595, height=400)
        scan_page.insert_image(pymupdf.Rect(0, 0, 595, 400), stream=raster_png)
        # Confirm input PDF truly has ZERO digital text layer
        self.assertEqual(scan_page.get_text("text").strip(), "")
        scanned_bytes = scanned_doc.tobytes()
        scanned_doc.close()

        doc_service, providers = _build_doc_service(enable_paddle=True)
        res = await doc_service.translate_document(
            scanned_bytes,
            filename="scanned_report.pdf",
            source_lang="en",
            target_lang="vi",
            mode="internal",
            internal_model="translategemma:12b",
        )
        self.assertEqual(res.stats.privacy_level, "private")
        self.assertEqual(len(providers["public_llm"].calls), 0)

        out_pdf = pymupdf.open(stream=res.content, filetype="pdf")
        try:
            rendered_text = out_pdf[0].get_text("text")
            self.assertIn("Tiếng Việt", rendered_text)
        finally:
            out_pdf.close()


if __name__ == "__main__":
    unittest.main()
