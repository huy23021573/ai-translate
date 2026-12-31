"""Kiểu dữ liệu của API và nội bộ cho dịch vụ dịch 2 chế độ."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SourceLang = Literal["auto", "vi", "en", "ko", "ja", "zh-CN", "zh-TW", "fr", "de", "es", "pt", "it", "ru", "id", "th", "lo", "km", "hi", "ar", "he"]
DetectedLang = Literal["vi", "en", "ko", "ja", "zh-CN", "zh-TW", "fr", "de", "es", "pt", "it", "ru", "id", "th", "lo", "km", "hi", "ar", "he"]
TargetLang = Literal["vi", "en", "ko", "ja", "zh-CN", "zh-TW", "fr", "de", "es", "pt", "it", "ru", "id", "th", "lo", "km", "hi", "ar", "he"]
TranslationMode = Literal["public", "internal"]
PrivacyLevel = Literal["public", "private"]


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Source text to translate.")
    source_lang: SourceLang = Field(
        default="auto",
        description="Source language code or 'auto' for automatic detection.",
    )
    target_lang: TargetLang = Field(
        default="vi",
        description="Target language: vi | en | ja | ko | zh-CN | zh-TW | fr | de | es | pt | it | ru | id | th | lo | km | hi | ar | he.",
    )
    mode: TranslationMode = Field(
        default="public",
        description="Translation mode: 'public' (Cloud LLM) or 'internal' (Self-hosted private LLM).",
    )
    internal_model: str | None = Field(
        default=None,
        description="Optional internal model selector (e.g. 'translategemma:12b' or 'qwen3:14b').",
    )
    tone: str | None = Field(
        default=None,
        description="Desired Vietnamese tone/register (e.g. 'Trang trọng', 'Thân mật').",
    )
    is_confidential: bool = Field(
        default=False,
        description="Forces 'internal' mode and strictly forbids Public API routing or fallback.",
    )
    glossary: dict[str, str] = Field(
        default_factory=dict,
        description="Per-request terminology map {'source_term': 'target_term'}.",
    )
    do_not_translate: list[str] = Field(
        default_factory=list,
        description="Terms that must be kept verbatim in the output.",
    )
    document_context: str | None = Field(
        default=None,
        description="Set when `text` is one segment of a document: context only, never translated.",
    )
    skip_cache: bool = Field(
        default=False,
        description="Bypass Translation Memory lookup when true.",
    )


class TranslateResponse(BaseModel):
    request_id: str
    translated_text: str
    source_lang_requested: SourceLang = "auto"
    detected_lang: DetectedLang
    actual_detected_lang: DetectedLang | None = None
    lang_mismatch: bool = False
    target_lang: TargetLang = "vi"
    provider_used: str
    model_used: str
    routing_reason: str
    privacy_level: PrivacyLevel
    pii_detected: bool
    pii_types: list[str] = Field(default_factory=list)
    cache_hit: bool
    fallback_triggered: bool
    fallback_from: str | None = None
    chunk_count: int
    cjk_leakage_repaired: bool = False
    glossary_terms_applied: list[str] = Field(default_factory=list)
    format_warnings: list[str] = Field(default_factory=list)
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0


class ProviderStatus(BaseModel):
    name: str
    kind: Literal["internal_llm", "public_llm"]
    backend: str
    model: str
    available_models: list[str] = Field(default_factory=list)
    is_internal: bool
    supports_streaming: bool
    enabled: bool
    circuit_state: Literal["closed", "open", "half_open"]
    failure_count: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    cache_backend: str
    providers_available: int
    internal_providers_available: int


class DocumentJobResponse(BaseModel):
    job_id: str
    original_filename: str
    output_filename: str = ""
    source_lang_requested: SourceLang = "auto"
    target_lang: TargetLang = "vi"
    status: Literal[
        "queued",
        "extracting",
        "translating",
        "rebuilding",
        "completed",
        "failed",
        "cancelled",
    ]
    progress_percent: int = 0
    done_segments: int = 0
    total_segments: int = 0
    detected_lang: DetectedLang | None = None
    actual_detected_lang: DetectedLang | None = None
    lang_mismatch: bool = False
    privacy_level: PrivacyLevel = "public"
    pii_detected: bool = False
    pii_types: list[str] = Field(default_factory=list)
    provider_used: str = ""
    model_used: str = ""
    fallback_triggered: bool = False
    academic: bool = False
    doc_type: Literal["pdf", "docx"] = "docx"
    page_count: int = 0
    pages_done: int = 0
    latency_ms: float = 0.0
    error: str | None = None
