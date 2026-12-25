"""Tạo ứng dụng FastAPI và nối các thành phần khi khởi động (2 chế độ: Public và Internal)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.core.config import Settings
from app.core.observability import MetricsCollector, configure_logging
from app.documents.service import DocumentTranslationService
from app.pipeline.cache import create_cache
from app.pipeline.glossary import Glossary
from app.pipeline.service import TranslationService
from app.providers.internal_llm import InternalLLMProvider
from app.providers.public_llm import PublicLLMProvider
from app.routing.pii_guard import PIIGuard
from app.routing.router import TranslationRouter


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings.from_env()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Tách riêng HTTP client để API Public LUÔN kiểm tra chứng chỉ TLS chặt chẽ,
        # còn LLM trong mạng LAN có thể cho phép chứng chỉ tự ký qua INTERNAL_LLM_VERIFY_SSL.
        public_http_client = httpx.AsyncClient(
            timeout=cfg.http_timeout_seconds, verify=True
        )
        internal_http_client = httpx.AsyncClient(
            timeout=cfg.http_timeout_seconds,
            verify=cfg.internal_llm.verify_ssl,
            trust_env=False,
        )
        cache = create_cache(
            enabled=cfg.cache.enabled,
            redis_url=cfg.cache.redis_url,
            ttl_seconds=cfg.cache.ttl_seconds,
            max_memory_items=cfg.cache.max_memory_items,
        )
        base_glossary = Glossary.from_file(cfg.glossary_path)
        metrics = MetricsCollector()

        providers = {
            "public_llm": PublicLLMProvider(cfg.public_llm, public_http_client),
            "internal_llm": InternalLLMProvider(cfg.internal_llm, internal_http_client),
        }
        translation_router = TranslationRouter(
            providers=providers,
            routing_settings=cfg.routing,
            circuit_settings=cfg.circuit_breaker,
            pii_guard=PIIGuard(enabled=cfg.routing.pii_detection_enabled),
        )
        service = TranslationService(
            settings=cfg,
            router=translation_router,
            cache=cache,
            base_glossary=base_glossary,
            metrics=metrics,
        )
        document_service = DocumentTranslationService(
            service, max_upload_mb=cfg.max_upload_mb
        )

        app.state.settings = cfg
        app.state.public_http_client = public_http_client
        app.state.internal_http_client = internal_http_client
        app.state.cache = cache
        app.state.metrics = metrics
        app.state.translation_service = service
        app.state.document_service = document_service
        try:
            yield
        finally:
            await cache.close()
            await public_http_client.aclose()
            await internal_http_client.aclose()

    app = FastAPI(
        title="AI Translate — Text & Document Translation",
        description=(
            "Dịch hai chiều đa ngôn ngữ (VI ↔ EN, JA, KO, ZH-CN, ZH-TW) cho văn bản và tài liệu "
            "(.pdf, .docx, .doc) giữ nguyên bố cục, với 2 chế độ Công khai và Nội bộ."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.include_router(api_router)

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_ui() -> FileResponse:
            return FileResponse(static_dir / "index.html")

    return app


app = create_app()
