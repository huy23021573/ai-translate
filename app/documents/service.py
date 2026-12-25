"""Document translation orchestrator & async background job manager (PDF / DOCX / DOC)."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator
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
from app.documents.word_copy import build_word_from_pictures, iter_page_pictures
from app.models.schemas import (
    DetectedLang,
    PrivacyLevel,
    SourceLang,
    TargetLang,
    TranslationMode,
)
from app.pipeline.service import TranslationService
from app.providers.base import AllProvidersFailedError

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


def _page_to_dict(page: PdfPageMeta) -> dict[str, Any]:
    return {
        "page_number": page.page_number,
        "width": page.width,
        "height": page.height,
        "boxes": [
            {"index": b.index, "orig": list(b.orig_norm_rect), "trans": list(b.trans_norm_rect)}
            for b in page.boxes
        ],
    }


def _pdf_metas_to_dicts(
    page_metas: list[PdfPageMeta],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pages_out: list[dict[str, Any]] = []
    items_out: list[dict[str, Any]] = []
    for pm in page_metas:
        for b in pm.boxes:
            items_out.append(
                {
                    "index": b.index,
                    "location": f"Trang {pm.page_number}",
                    "source_text": b.source_text,
                    "translated_text": b.translated_text,
                }
            )
        pages_out.append(_page_to_dict(pm))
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
    academic: bool = False
    output_filename: str = ""
    media_type: str = "application/octet-stream"
    page_count: int = 0
    latency_ms: float = 0.0
    error: str | None = None
    created_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    original_bytes: bytes | None = field(default=None, repr=False)
    result_bytes: bytes | None = field(default=None, repr=False)
    pdf_pages: list[dict[str, Any]] = field(default_factory=list, repr=False)
    docx_layout: list[dict[str, Any]] = field(default_factory=list, repr=False)
    comparison_items: list[dict[str, Any]] = field(default_factory=list, repr=False)
    task: asyncio.Task[None] | None = field(default=None, repr=False)
    pages_done: int = 0
    # Finished parts, in order, so a viewer that connects late or reconnects gets all of them
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list, repr=False)
    page_pdfs: dict[int, bytes] = field(default_factory=dict, repr=False)
    changed: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    @property
    def is_finished(self) -> bool:
        return self.status in {"completed", "failed", "cancelled"}

    def notify(self) -> None:
        """Wake every viewer that waits for news about this job."""
        changed, self.changed = self.changed, asyncio.Event()
        changed.set()

    def add_event(self, name: str, data: dict[str, Any]) -> None:
        self.events.append((name, data))
        self.notify()

    def forget_content(self) -> None:
        self.original_bytes = None
        self.result_bytes = None
        self.pdf_pages = []
        self.docx_layout = []
        self.comparison_items = []
        self.events = []
        self.page_pdfs = {}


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
        job: DocumentTranslationJob | None = None,
    ) -> TranslatedDocumentResult:
        """Translate a whole file; with `job`, each finished page is published on it at once."""
        ext = self.validate_upload(filename, len(file_bytes))
        start = time.perf_counter()

        pdf_pages: list[dict[str, Any]] = []
        docx_layout: list[dict[str, Any]] = []
        comparison_items: list[dict[str, Any]] = []
        page_count = 0
        doc_type: Literal["pdf", "docx"]

        def _pdf_layout(pages: list[PdfPageMeta]) -> None:
            job.page_count = len(pages)
            job.add_event("layout", {"pdf_pages": [_page_to_dict(p) for p in pages]})

        def _pdf_page(page: PdfPageMeta, page_pdf: bytes) -> None:
            job.pages_done = page.page_number
            job.page_pdfs[page.page_number] = page_pdf
            job.add_event("page", _page_to_dict(page))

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
                on_layout=_pdf_layout if job else None,
                on_page=_pdf_page if job else None,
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
                    on_layout=(
                        (lambda layout: job.add_event("layout", {"docx_layout": layout}))
                        if job
                        else None
                    ),
                    on_segments=(
                        (lambda items: job.add_event("segments", {"items": items}))
                        if job
                        else None
                    ),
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
            # Count from completion, otherwise a slow translation expires before it can be downloaded
            if (now - (job.finished_at or job.created_at)) > ttl and job.status in {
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
                if job.page_count:
                    # Later pages are still being analysed, so their text cannot be counted yet
                    ratio = job.pages_done / job.page_count
                percent = min(92, max(10, int(10 + ratio * 82)))
                job.progress_percent = max(job.progress_percent, percent)
                job.notify()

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
                    job=job,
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
                job.academic = res.stats.academic
                job.fallback_triggered = res.stats.fallback_triggered
                job.done_segments = res.stats.unique_segments
                job.total_segments = res.stats.unique_segments
                job.progress_percent = 100
                job.page_pdfs = {}
                job.status = "completed"
            except asyncio.CancelledError:
                job.status = "cancelled"
                job.forget_content()
                raise
            except DocumentFormatError as exc:
                job.status = "failed"
                job.error = str(exc)
            except Exception as exc:
                self.translation_service.metrics.record_error(
                    is_private=job.privacy_level == "private"
                )
                job.status = "failed"
                # The UI already puts "Không thể dịch tài liệu:" in front
                job.error = (
                    exc.user_message if isinstance(exc, AllProvidersFailedError) else str(exc)
                ) or type(exc).__name__
            finally:
                if job.status == "failed" and not job.pages_done:
                    job.original_bytes = None  # otherwise the finished pages stay viewable
                job.finished_at = time.monotonic()
                job.notify()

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
        if job is None or job.doc_type != "pdf":
            raise DocumentFormatError("Không tìm thấy trang xem trước PDF.")
        target_bytes = (
            job.original_bytes if side == "original" else job.result_bytes
        )
        if side == "translated" and page_number in job.page_pdfs:
            # The whole file is not ready yet, but this page is
            target_bytes, page_number = job.page_pdfs[page_number], 1
        if not target_bytes:
            raise DocumentFormatError("Dữ liệu PDF xem trước không khả dụng.")
        return render_pdf_page_png(target_bytes, page_number, dpi=dpi)

    async def build_job_word_copy(self, job: DocumentTranslationJob) -> tuple[bytes, str]:
        """Return `(docx bytes, filename)` that shows the translated PDF unchanged in Word."""
        if job.doc_type != "pdf" or not job.result_bytes:
            raise DocumentFormatError("Bản cho Word chỉ dùng cho tài liệu PDF đã dịch.")
        pictures = []
        for picture in iter_page_pictures(job.result_bytes):
            pictures.append(picture)
            await asyncio.sleep(0)  # let other requests through between pages
        content = await asyncio.to_thread(build_word_from_pictures, pictures)
        return content, f"{Path(job.output_filename).stem}.word.docx"

    def cancel_job(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        if job.task and not job.task.done():
            job.task.cancel()
        job.status = "cancelled"
        job.forget_content()
        job.notify()
        return True

    @staticmethod
    async def watch_job(
        job: DocumentTranslationJob, *, after: int = 0, idle_seconds: float = 15.0
    ) -> AsyncIterator[tuple[int, str, dict[str, Any] | None]]:
        """Yield `(number, name, data)` for each finished part, then `status` news until the end.

        `after` skips the parts a reconnecting viewer already has. `ping` keeps the connection open.
        """
        sent = max(0, after)
        while True:
            changed = job.changed
            while sent < len(job.events):
                name, data = job.events[sent]
                sent += 1
                yield sent, name, data
            finished = job.is_finished and sent >= len(job.events)
            yield sent, "status", None
            if finished:
                return
            try:
                await asyncio.wait_for(changed.wait(), idle_seconds)
            except TimeoutError:
                yield sent, "ping", None
