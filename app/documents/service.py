"""Document translation orchestrator & async background job manager (PDF / DOCX / DOC)."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from app.core.observability import log_translation_event
from app.documents.batch_translator import BatchSegmentTranslator, BatchTranslationStats
from app.documents.docx_translator import DocumentFormatError, translate_docx_bytes
from app.documents.pdf_translator import (
    PdfPageMeta,
    render_pdf_page_png,
    translate_pdf_bytes,
)
from app.models.schemas import (
    DetectedLang,
    PrivacyLevel,
    SourceLang,
    TargetLang,
    TranslationMode,
)
from app.pipeline.service import TranslationService

SUPPORTED_DOC_EXTENSIONS = {".pdf", ".docx", ".doc"}
JobStatus = Literal[
    "queued",
    "extracting",
    "translating",
    "rebuilding",
    "completed",
    "failed",
    "cancelled",
]

MIME_BY_EXT: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


def build_output_filename(original_filename: str, out_ext: str, target_lang: str) -> str:
    stem = Path(original_filename or "document").stem or "document"
    return f"{stem}.{target_lang}{out_ext}"


def _pdf_metas_to_dicts(
    page_metas: list[PdfPageMeta],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pages_out: list[dict[str, Any]] = []
    items_out: list[dict[str, Any]] = []
    for pm in page_metas:
        boxes_json: list[dict[str, Any]] = []
        for b in pm.boxes:
            boxes_json.append(
                {
                    "index": b.index,
                    "orig": list(b.orig_norm_rect),
                    "trans": list(b.trans_norm_rect),
                }
            )
            items_out.append(
                {
                    "index": b.index,
                    "location": f"Trang {pm.page_number}",
                    "source_text": b.source_text,
                    "translated_text": b.translated_text,
                }
            )
        pages_out.append(
            {
                "page_number": pm.page_number,
                "width": pm.width,
                "height": pm.height,
                "boxes": boxes_json,
            }
        )
    return pages_out, items_out


@dataclass(slots=True)
class TranslatedDocumentResult:
    content: bytes
    doc_type: Literal["pdf", "docx"]
    output_filename: str
    media_type: str
    stats: BatchTranslationStats
    latency_ms: float
    page_count: int = 0
    pdf_pages: list[dict[str, Any]] = field(default_factory=list)
    docx_layout: list[dict[str, Any]] = field(default_factory=list)
    comparison_items: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class DocumentTranslationJob:
    job_id: str
    original_filename: str
    source_lang_requested: SourceLang
    target_lang: TargetLang
    mode: TranslationMode
    doc_type: Literal["pdf", "docx"] = "docx"
    status: JobStatus = "queued"
    progress_percent: int = 0
    done_segments: int = 0
    total_segments: int = 0
    detected_lang: DetectedLang | None = None
    actual_detected_lang: DetectedLang | None = None
    lang_mismatch: bool = False
    privacy_level: PrivacyLevel = "public"
    pii_detected: bool = False
    pii_types: list[str] = field(default_factory=list)
    provider_used: str = ""
    model_used: str = ""
    fallback_triggered: bool = False
    output_filename: str = ""
    media_type: str = "application/octet-stream"
    page_count: int = 0
    latency_ms: float = 0.0
    error: str | None = None
    created_at: float = field(default_factory=time.monotonic)
    original_bytes: bytes | None = field(default=None, repr=False)
    result_bytes: bytes | None = field(default=None, repr=False)
    pdf_pages: list[dict[str, Any]] = field(default_factory=list, repr=False)
    docx_layout: list[dict[str, Any]] = field(default_factory=list, repr=False)
    comparison_items: list[dict[str, Any]] = field(default_factory=list, repr=False)
    task: asyncio.Task[None] | None = field(default=None, repr=False)


class DocumentTranslationService:
    """Handles synchronous and async job-based PDF / Word structure-preserving translation."""

    def __init__(
        self,
        translation_service: TranslationService,
        *,
        max_upload_mb: int = 25,
        job_ttl_seconds: float = 1200.0,
        private_job_ttl_seconds: float = 300.0,
        max_stored_jobs: int = 25,
    ) -> None:
        self.translation_service = translation_service
        self.batch_translator = BatchSegmentTranslator(translation_service)
        self.max_upload_bytes = max(1, max_upload_mb) * 1024 * 1024
        self.job_ttl_seconds = job_ttl_seconds
        self.private_job_ttl_seconds = private_job_ttl_seconds
        self.max_stored_jobs = max_stored_jobs
        self._jobs: dict[str, DocumentTranslationJob] = {}

    def validate_upload(self, filename: str, size_bytes: int) -> str:
        ext = Path(filename or "").suffix.lower()
        if ext not in SUPPORTED_DOC_EXTENSIONS:
            raise DocumentFormatError(
                f"Định dạng file '{ext or 'không rõ'}' chưa hỗ trợ. Chỉ hỗ trợ file .pdf, .docx, .doc."
            )
        if size_bytes <= 0:
            raise DocumentFormatError("File tải lên đang trống (0 byte).")
        if size_bytes > self.max_upload_bytes:
            max_mb = self.max_upload_bytes // (1024 * 1024)
            raise DocumentFormatError(
                f"Dung lượng file vượt quá giới hạn cho phép ({max_mb} MB)."
            )
        return ext

    async def translate_document(
        self,
        file_bytes: bytes,
        *,
        filename: str,
        source_lang: SourceLang = "auto",
        target_lang: TargetLang = "vi",
        mode: TranslationMode = "public",
        internal_model: str | None = None,
        tone: str | None = None,
        is_confidential: bool = False,
        glossary: dict[str, str] | None = None,
        do_not_translate: list[str] | None = None,
        progress_cb: Any | None = None,
    ) -> TranslatedDocumentResult:
        ext = self.validate_upload(filename, len(file_bytes))
        start = time.perf_counter()

        pdf_pages: list[dict[str, Any]] = []
        docx_layout: list[dict[str, Any]] = []
        comparison_items: list[dict[str, Any]] = []
        page_count = 0
        doc_type: Literal["pdf", "docx"]

        if ext == ".pdf":
            doc_type = "pdf"
            out_bytes, out_ext, stats, page_metas = await translate_pdf_bytes(
                file_bytes,
                batch_translator=self.batch_translator,
                source_lang=source_lang,
                target_lang=target_lang,
                mode=mode,
                internal_model=internal_model,
                tone=tone,
                is_confidential=is_confidential,
                glossary=glossary,
                do_not_translate=do_not_translate,
                paddle_settings=self.translation_service.settings.paddle_layout,
                progress_cb=progress_cb,
            )
            page_count = len(page_metas)
            pdf_pages, comparison_items = _pdf_metas_to_dicts(page_metas)
        else:
            doc_type = "docx"
            out_bytes, out_ext, stats, docx_layout, comparison_items = (
                await translate_docx_bytes(
                    file_bytes,
                    filename=filename,
                    batch_translator=self.batch_translator,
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
            )

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        out_name = build_output_filename(filename, out_ext, target_lang)
        media_type = MIME_BY_EXT.get(out_ext, "application/octet-stream")

        self.translation_service.metrics.record_success(
            provider_used=stats.provider_used or "cache",
            detected_lang=stats.detected_lang,
            cache_hit=stats.cache_hits == stats.unique_segments and stats.unique_segments > 0,
            fallback_triggered=stats.fallback_triggered,
            is_private=stats.privacy_level == "private",
            pii_detected=stats.pii_detected,
            input_tokens=stats.input_tokens,
            output_tokens=stats.output_tokens,
        )
        log_translation_event(
            "document_translation_completed",
            doc_ext=ext,
            provider_used=stats.provider_used,
            detected_lang=stats.detected_lang,
            actual_detected_lang=stats.actual_detected_lang,
            lang_mismatch=stats.lang_mismatch,
            target_lang=target_lang,
            privacy_level=stats.privacy_level,
            pii_types_detected=stats.pii_types,
            total_segments=stats.total_segments,
            unique_segments=stats.unique_segments,
            cache_hits=stats.cache_hits,
            fallback_triggered=stats.fallback_triggered,
            latency_ms=latency_ms,
            input_tokens=stats.input_tokens,
            output_tokens=stats.output_tokens,
        )

        return TranslatedDocumentResult(
            content=out_bytes,
            doc_type=doc_type,
            output_filename=out_name,
            media_type=media_type,
            stats=stats,
            latency_ms=latency_ms,
            page_count=page_count,
            pdf_pages=pdf_pages,
            docx_layout=docx_layout,
            comparison_items=comparison_items,
        )

    def _cleanup_jobs(self) -> None:
        now = time.monotonic()
        expired_ids: list[str] = []
        for jid, job in self._jobs.items():
            ttl = (
                self.private_job_ttl_seconds
                if job.privacy_level == "private"
                else self.job_ttl_seconds
            )
            if (now - job.created_at) > ttl and job.status in {
                "completed",
                "failed",
                "cancelled",
            }:
                expired_ids.append(jid)
        for jid in expired_ids:
            self._jobs.pop(jid, None)

        while len(self._jobs) > self.max_stored_jobs:
            oldest_id = next(iter(self._jobs))
            oldest = self._jobs[oldest_id]
            if oldest.task and not oldest.task.done():
                break
            self._jobs.pop(oldest_id, None)

    def start_job(
        self,
        file_bytes: bytes,
        *,
        filename: str,
        source_lang: SourceLang = "auto",
        target_lang: TargetLang = "vi",
        mode: TranslationMode = "public",
        internal_model: str | None = None,
        tone: str | None = None,
        is_confidential: bool = False,
        glossary: dict[str, str] | None = None,
        do_not_translate: list[str] | None = None,
    ) -> DocumentTranslationJob:
        self._cleanup_jobs()
        ext = self.validate_upload(filename, len(file_bytes))
        doc_type: Literal["pdf", "docx"] = "pdf" if ext == ".pdf" else "docx"

        job_id = f"doc_{uuid.uuid4().hex[:12]}"
        job = DocumentTranslationJob(
            job_id=job_id,
            original_filename=filename,
            source_lang_requested=source_lang,
            target_lang=target_lang,
            mode=mode,
            doc_type=doc_type,
            status="extracting",
            progress_percent=5,
            privacy_level="private" if (mode == "internal" or is_confidential) else "public",
            original_bytes=file_bytes if doc_type == "pdf" else None,
        )
        self._jobs[job_id] = job

        def _on_progress(done: int, total: int, stage: str) -> None:
            job.done_segments = done
            job.total_segments = total
            if stage == "translating":
                job.status = "translating"
                ratio = (done / total) if total > 0 else 1.0
                job.progress_percent = min(92, max(10, int(10 + ratio * 82)))

        async def _runner() -> None:
            try:
                res = await self.translate_document(
                    file_bytes,
                    filename=filename,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    mode=mode,
                    internal_model=internal_model,
                    tone=tone,
                    is_confidential=is_confidential,
                    glossary=glossary,
                    do_not_translate=do_not_translate,
                    progress_cb=_on_progress,
                )
                job.status = "rebuilding"
                job.progress_percent = 97
                job.result_bytes = res.content
                job.doc_type = res.doc_type
                job.output_filename = res.output_filename
                job.media_type = res.media_type
                job.page_count = res.page_count
                job.pdf_pages = res.pdf_pages
                job.docx_layout = res.docx_layout
                job.comparison_items = res.comparison_items
                job.latency_ms = res.latency_ms
                job.detected_lang = res.stats.detected_lang
                job.actual_detected_lang = res.stats.actual_detected_lang
                job.lang_mismatch = res.stats.lang_mismatch
                job.privacy_level = res.stats.privacy_level
                job.pii_detected = res.stats.pii_detected
                job.pii_types = res.stats.pii_types
                job.provider_used = res.stats.provider_used
                job.model_used = res.stats.model_used
                job.fallback_triggered = res.stats.fallback_triggered
                job.done_segments = res.stats.unique_segments
                job.total_segments = res.stats.unique_segments
                job.progress_percent = 100
                job.status = "completed"
            except asyncio.CancelledError:
                job.status = "cancelled"
                job.original_bytes = None
                job.result_bytes = None
                raise
            except DocumentFormatError as exc:
                job.status = "failed"
                job.original_bytes = None
                job.error = str(exc)
            except Exception as exc:
                self.translation_service.metrics.record_error(
                    is_private=job.privacy_level == "private"
                )
                job.status = "failed"
                job.original_bytes = None
                job.error = f"Không thể dịch tài liệu: {exc}"

        job.task = asyncio.create_task(_runner())
        return job

    def get_job(self, job_id: str) -> DocumentTranslationJob | None:
        self._cleanup_jobs()
        return self._jobs.get(job_id)

    def render_job_pdf_page(
        self,
        job_id: str,
        side: Literal["original", "translated"],
        page_number: int,
        *,
        dpi: int = 144,
    ) -> bytes:
        job = self.get_job(job_id)
        if job is None or job.status != "completed" or job.doc_type != "pdf":
            raise DocumentFormatError("Không tìm thấy trang xem trước PDF.")
        target_bytes = (
            job.original_bytes if side == "original" else job.result_bytes
        )
        if not target_bytes:
            raise DocumentFormatError("Dữ liệu PDF xem trước không khả dụng.")
        return render_pdf_page_png(target_bytes, page_number, dpi=dpi)

    def cancel_job(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        if job.task and not job.task.done():
            job.task.cancel()
        job.status = "cancelled"
        job.original_bytes = None
        job.result_bytes = None
        job.pdf_pages = []
        job.docx_layout = []
        job.comparison_items = []
        return True
