"""Lớp chung cho các nhà cung cấp model (Adapter Pattern) của dịch vụ 2 chế độ."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from app.prompts.translation_prompt import build_system_prompt, build_user_prompt
from app.providers.failure_message import describe_failure

ProviderKind = Literal["internal_llm", "public_llm"]


class ProviderError(RuntimeError):
    """Báo khi một nhà cung cấp gặp lỗi (hết giờ, HTTP, SSL, quá giới hạn, v.v.)."""

    def __init__(
        self,
        message: str,
        *,
        provider_name: str,
        retryable: bool = True,
        status_code: int | None = None,
        reason: str = "unknown",
    ) -> None:
        super().__init__(message)
        self.provider_name = provider_name
        self.retryable = retryable
        self.status_code = status_code
        self.reason = reason


class AllProvidersFailedError(RuntimeError):
    """Báo khi mọi nhà cung cấp được phép đều lỗi."""

    def __init__(
        self,
        message: str,
        *,
        is_private: bool,
        errors: list[str],
        causes: list[tuple[str, str]] | None = None,
        pii_types: Iterable[str] = (),
    ) -> None:
        super().__init__(message)
        self.is_private = is_private
        self.errors = errors
        self.causes = causes or []  # (tên nhà cung cấp, lý do) của từng lần gọi lỗi
        self.pii_types = list(pii_types)

    @property
    def user_message(self) -> str:
        """Lời giải thích tiếng Việt, hiện lên giao diện được mà không lộ dữ liệu."""
        return describe_failure(
            is_private=self.is_private, causes=self.causes, pii_types=self.pii_types
        )


@dataclass(slots=True)
class ProviderRequest:
    """Yêu cầu theo dạng chung, gửi cho mọi TranslationProvider."""

    text: str
    source_lang: str
    target_lang: str = "vi"
    tone: str | None = None
    glossary_section: str = ""
    previous_context: str | None = None
    retry_note: str | None = None
    temperature_override: float | None = None
    preferred_model: str | None = None
    strict_terms: dict[str, str] = field(default_factory=dict)
    strict_dnt: list[str] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class ProviderResult:
    """Kết quả theo dạng chung của TranslationProvider khi không stream."""

    translated_text: str
    provider_name: str
    model_name: str
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(slots=True)
class StreamDelta:
    """Một mẩu chữ do `translate_stream()` phát ra."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    done: bool = False
    model_name: str = ""  # được điền khi nhà cung cấp có thể đổi sang model khác


def mock_tokens(*texts: str | None) -> int:
    """Số token ước chừng khi chạy giả lập."""
    return max(1, sum(len(text or "") for text in texts) // 4)


async def stream_mock_text(text: str, *, input_tokens: int) -> AsyncIterator[StreamDelta]:
    """Phát từng từ của câu trả lời giả lập, như model thật."""
    for idx, part in enumerate(text.split(" ")):
        await asyncio.sleep(0)
        yield StreamDelta(text=part if idx == 0 else f" {part}")
    yield StreamDelta(
        text="",
        input_tokens=input_tokens,
        output_tokens=mock_tokens(text),
        done=True,
    )


class TranslationProvider(ABC):
    """Lớp cơ sở cho bộ kết nối Internal LLM và Public LLM."""

    name: str
    kind: ProviderKind
    backend: str
    model_name: str
    is_internal: bool
    supports_streaming: bool
    enabled: bool = True
    settings: Any
    client: Any

    @property
    def available_models(self) -> list[str]:
        return [self.model_name] if self.model_name else []

    @staticmethod
    def _instruction_prompts(request: ProviderRequest) -> tuple[str, str]:
        """Prompt system + user cho các model làm theo lời dặn."""
        system_prompt = build_system_prompt(
            source_lang=request.source_lang,
            target_lang=request.target_lang,
            tone=request.tone,
            glossary_section=request.glossary_section,
            previous_context=request.previous_context,
            retry_note=request.retry_note,
        )
        return system_prompt, build_user_prompt(request.text, target_lang=request.target_lang)

    def _call_args(self, model: str, system_prompt: str | None, user_prompt: str) -> dict[str, Any]:
        """Các tham số chung khi gọi API kiểu OpenAI."""
        return {
            "client": self.client,
            "provider_name": self.name,
            "base_url": self.settings.base_url,
            "api_key": self.settings.api_key,
            "model": model,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens,
        }

    def _mock_result(self, text: str, model: str, *prompts: str | None) -> ProviderResult:
        return ProviderResult(
            translated_text=text,
            provider_name=self.name,
            model_name=f"mock-{model}",
            input_tokens=mock_tokens(*prompts),
            output_tokens=mock_tokens(text),
        )

    @abstractmethod
    async def translate(self, request: ProviderRequest) -> ProviderResult:
        """Dịch văn bản và trả về kết quả đầy đủ."""

    async def translate_stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[StreamDelta]:
        """Phát dần từng mẩu của bản dịch."""
        result = await self.translate(request)
        yield StreamDelta(
            text=result.translated_text,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            done=True,
        )
