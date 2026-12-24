"""Environment-driven application settings for 2-mode Hybrid Translation (Public & Internal)."""

from __future__ import annotations

import os
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


def _get_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    return int(raw.strip())


def _get_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    return float(raw.strip())


def _get_str(key: str, default: str) -> str:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip()


class RoutingSettings(BaseModel):
    pii_detection_enabled: bool = True
    fallback_public_to_internal: bool = True


class ChunkingSettings(BaseModel):
    max_chars: int = Field(default=2000, ge=100)
    max_chars_cjk: int = Field(default=250, ge=80)
    context_sentences: int = Field(default=3, ge=0, le=5)


class CacheSettings(BaseModel):
    enabled: bool = True
    redis_url: str = ""
    ttl_seconds: int = Field(default=604800, ge=1)
    max_memory_items: int = Field(default=1000, ge=10)


class CircuitBreakerSettings(BaseModel):
    failure_threshold: int = Field(default=3, ge=1)
    recovery_seconds: float = Field(default=30.0, gt=0.0)


class InternalLLMSettings(BaseModel):
    enabled: bool = True
    backend: Literal["openai_compat", "mock"] = "mock"
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    model: str = "translategemma:12b"
    secondary_model: str = "qwen3:14b"
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    max_tokens: int = Field(default=2048, ge=64)
    disable_thinking: bool = True
    verify_ssl: bool = False

    @property
    def available_models(self) -> list[str]:
        out: list[str] = []
        for candidate in (self.model, self.secondary_model):
            cleaned = (candidate or "").strip()
            if cleaned and cleaned not in out:
                out.append(cleaned)
        return out


class PaddleLayoutSettings(BaseModel):
    enabled: bool = True
    layout_model: str = "PP-DocLayout-M"
    ocr_scanned_pdf: bool = True
    render_dpi: int = Field(default=120, ge=72, le=220)
    score_threshold: float = Field(default=0.38, ge=0.1, le=0.95)


class PublicLLMSettings(BaseModel):
    enabled: bool = True
    backend: Literal["gemini", "openai", "openai_compat", "mock"] = "mock"
    base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    api_key: str = ""
    model: str = "gemini-2.5-flash"
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    max_tokens: int = Field(default=4096, ge=64)


class Settings(BaseModel):
    app_name: str = "ai-translate"
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    default_target_lang: str = "vi"
    default_tone: str = "Tự nhiên, mạch lạc, chuẩn tiếng Việt hiện đại"
    default_mode: Literal["public", "internal"] = "public"
    glossary_path: str = "config/default_glossary.yaml"
    http_timeout_seconds: float = Field(default=90.0, gt=0.0)
    max_upload_mb: int = Field(default=25, ge=1, le=200)

    routing: RoutingSettings = Field(default_factory=RoutingSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    circuit_breaker: CircuitBreakerSettings = Field(default_factory=CircuitBreakerSettings)

    internal_llm: InternalLLMSettings = Field(default_factory=InternalLLMSettings)
    public_llm: PublicLLMSettings = Field(default_factory=PublicLLMSettings)
    paddle_layout: PaddleLayoutSettings = Field(default_factory=PaddleLayoutSettings)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            app_name=_get_str("APP_NAME", "ai-translate"),
            app_env=_get_str("APP_ENV", "development"),
            app_host=_get_str("APP_HOST", "0.0.0.0"),
            app_port=_get_int("APP_PORT", 8000),
            log_level=_get_str("LOG_LEVEL", "INFO"),
            default_target_lang=_get_str("DEFAULT_TARGET_LANG", "vi"),
            default_tone=_get_str(
                "DEFAULT_TONE", "Tự nhiên, mạch lạc, chuẩn tiếng Việt hiện đại"
            ),
            default_mode=_get_str("DEFAULT_MODE", "public"),  # type: ignore[arg-type]
            glossary_path=_get_str("GLOSSARY_PATH", "config/default_glossary.yaml"),
            http_timeout_seconds=_get_float("HTTP_TIMEOUT_SECONDS", 90.0),
            max_upload_mb=_get_int("MAX_UPLOAD_MB", 25),
            routing=RoutingSettings(
                pii_detection_enabled=_get_bool("PII_DETECTION_ENABLED", True),
                fallback_public_to_internal=_get_bool(
                    "FALLBACK_PUBLIC_TO_INTERNAL", True
                ),
            ),
            chunking=ChunkingSettings(
                max_chars=_get_int("CHUNK_MAX_CHARS", 2000),
                max_chars_cjk=_get_int("CHUNK_MAX_CHARS_CJK", 250),
                context_sentences=_get_int("CHUNK_CONTEXT_SENTENCES", 3),
            ),
            cache=CacheSettings(
                enabled=_get_bool("CACHE_ENABLED", True),
                redis_url=_get_str("REDIS_URL", ""),
                ttl_seconds=_get_int("CACHE_TTL_SECONDS", 604800),
                max_memory_items=_get_int("CACHE_MAX_MEMORY_ITEMS", 1000),
            ),
            circuit_breaker=CircuitBreakerSettings(
                failure_threshold=_get_int("CIRCUIT_BREAKER_FAILURE_THRESHOLD", 3),
                recovery_seconds=_get_float("CIRCUIT_BREAKER_RECOVERY_SECONDS", 30.0),
            ),
            internal_llm=InternalLLMSettings(
                enabled=_get_bool("INTERNAL_LLM_ENABLED", True),
                backend=_get_str("INTERNAL_LLM_BACKEND", "mock"),  # type: ignore[arg-type]
                base_url=_get_str(
                    "INTERNAL_LLM_BASE_URL", "http://localhost:11434/v1"
                ),
                api_key=_get_str("INTERNAL_LLM_API_KEY", "ollama"),
                model=_get_str("INTERNAL_LLM_MODEL", "translategemma:12b"),
                secondary_model=_get_str("INTERNAL_LLM_SECONDARY_MODEL", "qwen3:14b"),
                temperature=_get_float("INTERNAL_LLM_TEMPERATURE", 0.1),
                max_tokens=_get_int("INTERNAL_LLM_MAX_TOKENS", 2048),
                disable_thinking=_get_bool("INTERNAL_LLM_DISABLE_THINKING", True),
                verify_ssl=_get_bool("INTERNAL_LLM_VERIFY_SSL", False),
            ),
            public_llm=PublicLLMSettings(
                enabled=_get_bool("PUBLIC_LLM_ENABLED", True),
                backend=_get_str("PUBLIC_LLM_BACKEND", "mock"),  # type: ignore[arg-type]
                base_url=_get_str(
                    "PUBLIC_LLM_BASE_URL",
                    "https://generativelanguage.googleapis.com/v1beta/openai",
                ),
                api_key=_get_str("PUBLIC_LLM_API_KEY", ""),
                model=_get_str("PUBLIC_LLM_MODEL", "gemini-2.5-flash"),
                temperature=_get_float("PUBLIC_LLM_TEMPERATURE", 0.1),
                max_tokens=_get_int("PUBLIC_LLM_MAX_TOKENS", 4096),
            ),
            paddle_layout=PaddleLayoutSettings(
                enabled=_get_bool("PADDLE_LAYOUT_ENABLED", True),
                layout_model=_get_str("PADDLE_LAYOUT_MODEL", "PP-DocLayout-M"),
                ocr_scanned_pdf=_get_bool("PADDLE_OCR_SCANNED_PDF", True),
                render_dpi=_get_int("PADDLE_LAYOUT_DPI", 120),
                score_threshold=_get_float("PADDLE_LAYOUT_SCORE_THRESHOLD", 0.38),
            ),
        )
