"""FastAPI route definitions for Hybrid Text & Document Translation Service."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import Any, Literal
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import Response, StreamingResponse

from app.core.config import Settings
from app.core.observability import MetricsCollector
from app.documents.docx_translator import DocumentFormatError
from app.documents.service import (
    MIME_BY_EXT,
    DocumentTranslationJob,
    DocumentTranslationService,
)
from app.models.schemas import (
    DocumentJobResponse,
    HealthResponse,
    ProviderStatus,
    SourceLang,
    TargetLang,
    TranslateRequest,
    TranslateResponse,
    TranslationMode,
)
from app.pipeline.service import TranslationService
from app.providers.base import AllProvidersFailedError

router = APIRouter()


def get_service(request: Request) -> TranslationService:
    return request.app.state.translation_service


def get_document_service(request: Request) -> DocumentTranslationService:
    return request.app.state.document_service


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_metrics(request: Request) -> MetricsCollector:
    return request.app.state.metrics


def _content_disposition_attachment(filename: str) -> str:
    ascii_fallback = re.sub(r"[^\x20-\x7E]", "_", filename).replace('"', "")
    encoded = quote(filename, safe="")
    return f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{encoded}'


def _parse_glossary_and_dnt(
    glossary_json: str, do_not_translate: str
) -> tuple[dict[str, str], list[str]]:
    glossary: dict[str, str] = {}
    if glossary_json and glossary_json.strip():
        try:
            parsed = json.loads(glossary_json)
            if isinstance(parsed, dict):
                glossary = {
                    str(k).strip(): str(v).strip()
                    for k, v in parsed.items()
                    if str(k).strip() and str(v).strip()
                }
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Invalid JSON in 'glossary_json'.",
            ) from exc

    dnt = [s.strip() for s in (do_not_translate or "").split(",") if s.strip()]
    return glossary, dnt


def _job_to_response(job: DocumentTranslationJob) -> DocumentJobResponse:
    return DocumentJobResponse(
        job_id=job.job_id,
        original_filename=job.original_filename,
        output_filename=job.output_filename,
        source_lang_requested=job.source_lang_requested,
        target_lang=job.target_lang,
        status=job.status,
        progress_percent=job.progress_percent,
        done_segments=job.done_segments,
        total_segments=job.total_segments,
        detected_lang=job.detected_lang,
        actual_detected_lang=job.actual_detected_lang,
        lang_mismatch=job.lang_mismatch,
        privacy_level=job.privacy_level,
        pii_detected=job.pii_detected,
        pii_types=list(job.pii_types),
        provider_used=job.provider_used,
        model_used=job.model_used,
        fallback_triggered=job.fallback_triggered,
        academic=job.academic,
        doc_type=job.doc_type,
        page_count=job.page_count,
        pages_done=job.pages_done,
        latency_ms=job.latency_ms,
        error=job.error,
    )


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health(
    service: TranslationService = Depends(get_service),
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    enabled_providers = [p for p in service.router.providers.values() if p.enabled]
    internal_available = [p for p in enabled_providers if p.is_internal]
    return HealthResponse(
        status="ok" if enabled_providers else "degraded",
        service=settings.app_name,
        cache_backend=service.cache.backend_name,
        providers_available=len(enabled_providers),
        internal_providers_available=len(internal_available),
    )


@router.get("/v1/providers", response_model=list[ProviderStatus], tags=["system"])
async def list_providers(
    service: TranslationService = Depends(get_service),
) -> list[ProviderStatus]:
    items: list[ProviderStatus] = []
    for name, provider in service.router.providers.items():
        breaker = service.router.get_breaker(name)
        items.append(
            ProviderStatus(
                name=name,
                kind=provider.kind,
                backend=provider.backend,
                model=provider.model_name,
                available_models=list(provider.available_models),
                is_internal=provider.is_internal,
                supports_streaming=provider.supports_streaming,
                enabled=provider.enabled,
                circuit_state=breaker.state,
                failure_count=breaker.failure_count,
            )
        )
    return items


@router.get("/v1/metrics", tags=["system"])
async def get_metrics_snapshot(
    metrics: MetricsCollector = Depends(get_metrics),
) -> dict[str, Any]:
    return metrics.snapshot()


@router.post("/v1/translate", response_model=TranslateResponse, tags=["translation"])
async def translate_text(
    payload: TranslateRequest,
    service: TranslationService = Depends(get_service),
) -> TranslateResponse:
    if not payload.text.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Field 'text' must not be blank.",
        )
    try:
        return await service.translate(payload)
    except AllProvidersFailedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "all_providers_failed",
                "privacy_enforced": exc.is_private,
                "message": exc.user_message,
            },
        ) from exc


@router.post("/v1/translate/stream", tags=["translation"])
async def translate_text_stream(
    payload: TranslateRequest,
    service: TranslationService = Depends(get_service),
) -> StreamingResponse:
    if not payload.text.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Field 'text' must not be blank.",
        )
    return StreamingResponse(
        service.translate_stream(payload),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/v1/translate/document",
    response_model=DocumentJobResponse,
    tags=["document-translation"],
)
async def start_document_translation(
    file: UploadFile = File(...),
    source_lang: SourceLang = Form("auto"),
    target_lang: TargetLang = Form("vi"),
    mode: TranslationMode = Form("public"),
    internal_model: str = Form(""),
    tone: str = Form(""),
    is_confidential: bool = Form(False),
    glossary_json: str = Form(""),
    do_not_translate: str = Form(""),
    doc_service: DocumentTranslationService = Depends(get_document_service),
) -> DocumentJobResponse:
    glossary, dnt = _parse_glossary_and_dnt(glossary_json, do_not_translate)
    file_bytes = await file.read()
    try:
        job = doc_service.start_job(
            file_bytes,
            filename=file.filename or "document",
            source_lang=source_lang,
            target_lang=target_lang,
            mode=mode,
            internal_model=internal_model.strip() or None,
            tone=tone or None,
            is_confidential=is_confidential or (mode == "internal"),
            glossary=glossary,
            do_not_translate=dnt,
        )
        return _job_to_response(job)
    except DocumentFormatError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.get(
    "/v1/translate/document/{job_id}",
    response_model=DocumentJobResponse,
    tags=["document-translation"],
)
async def get_document_translation_status(
    job_id: str,
    doc_service: DocumentTranslationService = Depends(get_document_service),
) -> DocumentJobResponse:
    job = doc_service.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Không tìm thấy tiến trình dịch tài liệu (hoặc đã hết hạn).",
        )
    return _job_to_response(job)


@router.get(
    "/v1/translate/document/{job_id}/events",
    tags=["document-translation"],
)
async def stream_document_translation(
    job_id: str,
    request: Request,
    doc_service: DocumentTranslationService = Depends(get_document_service),
) -> StreamingResponse:
    """Server-Sent Events of a job: `layout`, then `page` (PDF) or `segments` (Word), and `status`."""
    job = doc_service.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Không tìm thấy tiến trình dịch tài liệu (hoặc đã hết hạn).",
        )
    # Browsers send the last event they received when they reconnect
    last_id = request.headers.get("last-event-id", "")
    after = int(last_id) if last_id.isascii() and last_id.isdigit() else 0

    async def _events() -> AsyncIterator[str]:
        async for number, name, data in doc_service.watch_job(job, after=after):
            if name == "ping":
                yield ": ping\n\n"
                continue
            body = (
                _job_to_response(job).model_dump_json()
                if data is None
                else json.dumps(data, ensure_ascii=False)
            )
            yield f"id: {number}\nevent: {name}\ndata: {body}\n\n"

    return StreamingResponse(
        _events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "private, no-store", "X-Accel-Buffering": "no"},
    )


@router.get(
    "/v1/translate/document/{job_id}/download",
    tags=["document-translation"],
)
async def download_translated_document(
    job_id: str,
    format: Literal["original", "word"] = Query(default="original"),
    doc_service: DocumentTranslationService = Depends(get_document_service),
) -> Response:
    job = doc_service.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Không tìm thấy file đã dịch (hoặc đã hết hạn).",
        )
    if job.status != "completed" or job.result_bytes is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Tài liệu chưa dịch xong.",
        )
    if format == "word":
        try:
            content, filename = await doc_service.build_job_word_copy(job)
        except DocumentFormatError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc
        return Response(
            content=content,
            media_type=MIME_BY_EXT[".docx"],
            headers={
                "Content-Disposition": _content_disposition_attachment(filename),
                "Cache-Control": "private, no-store",
            },
        )
    return Response(
        content=job.result_bytes,
        media_type=job.media_type,
        headers={
            "Content-Disposition": _content_disposition_attachment(job.output_filename),
            "Cache-Control": "private, no-store",
        },
    )


@router.get(
    "/v1/translate/document/{job_id}/comparison",
    tags=["document-translation"],
)
async def get_document_comparison_data(
    job_id: str,
    doc_service: DocumentTranslationService = Depends(get_document_service),
) -> dict[str, Any]:
    """Return structured side-by-side layout and segment comparison data for a completed job."""
    job = doc_service.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Không tìm thấy tài liệu đối chiếu (hoặc đã hết hạn).",
        )
    if job.status != "completed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Tài liệu chưa dịch xong.",
        )
    return {
        "job_id": job.job_id,
        "doc_type": job.doc_type,
        "original_filename": job.original_filename,
        "output_filename": job.output_filename,
        "detected_lang": job.detected_lang,
        "target_lang": job.target_lang,
        "privacy_level": job.privacy_level,
        "model_used": job.model_used,
        "page_count": job.page_count,
        "pdf_pages": job.pdf_pages,
        "docx_layout": job.docx_layout,
        "items": job.comparison_items,
    }


@router.get(
    "/v1/translate/document/{job_id}/page/{side}/{page_number}",
    tags=["document-translation"],
)
async def get_document_pdf_page_image(
    job_id: str,
    side: Literal["original", "translated"],
    page_number: int,
    dpi: int = Query(default=144, ge=72, le=220),
    doc_service: DocumentTranslationService = Depends(get_document_service),
) -> Response:
    """Render a single page of the original or translated PDF as PNG for visual side-by-side review."""
    try:
        png_bytes = doc_service.render_job_pdf_page(
            job_id, side, page_number, dpi=dpi
        )
    except DocumentFormatError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "private, no-store"},
    )


@router.delete(
    "/v1/translate/document/{job_id}",
    tags=["document-translation"],
)
async def cancel_document_translation(
    job_id: str,
    doc_service: DocumentTranslationService = Depends(get_document_service),
) -> dict[str, Any]:
    cancelled = doc_service.cancel_job(job_id)
    if not cancelled:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Không tìm thấy tiến trình dịch tài liệu.",
        )
    return {"job_id": job_id, "status": "cancelled"}


@router.post("/v1/translate/file", tags=["document-translation"])
async def translate_document_direct(
    file: UploadFile = File(...),
    source_lang: SourceLang = Form("auto"),
    target_lang: TargetLang = Form("vi"),
    mode: TranslationMode = Form("public"),
    internal_model: str = Form(""),
    tone: str = Form(""),
    is_confidential: bool = Form(False),
    glossary_json: str = Form(""),
    do_not_translate: str = Form(""),
    doc_service: DocumentTranslationService = Depends(get_document_service),
) -> Response:
    """Synchronous one-shot file translation endpoint returning the translated file directly."""
    glossary, dnt = _parse_glossary_and_dnt(glossary_json, do_not_translate)
    file_bytes = await file.read()
    try:
        result = await doc_service.translate_document(
            file_bytes,
            filename=file.filename or "document",
            source_lang=source_lang,
            target_lang=target_lang,
            mode=mode,
            internal_model=internal_model.strip() or None,
            tone=tone or None,
            is_confidential=is_confidential or (mode == "internal"),
            glossary=glossary,
            do_not_translate=dnt,
        )
    except DocumentFormatError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except AllProvidersFailedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "all_providers_failed",
                "privacy_enforced": exc.is_private,
                "message": exc.user_message,
            },
        ) from exc

    return Response(
        content=result.content,
        media_type=result.media_type,
        headers={
            "Content-Disposition": _content_disposition_attachment(
                result.output_filename
            ),
            "X-Detected-Lang": result.stats.detected_lang,
            "X-Privacy-Level": result.stats.privacy_level,
            "X-Provider-Used": result.stats.provider_used,
            "X-Latency-Ms": str(result.latency_ms),
        },
    )
