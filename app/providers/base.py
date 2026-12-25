"""Provider abstraction layer (Adapter Pattern) for 2-mode Hybrid Translation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field
from typing import Literal

from app.providers.failure_message import describe_failure

ProviderKind = Literal["internal_llm", "public_llm"]


class ProviderError(RuntimeError):
    """Raised when a translation provider fails (timeout, HTTP, SSL, rate-limit, etc.)."""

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
    """Raised when every allowed provider in the routing chain fails."""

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
        self.causes = causes or []  # (provider_name, reason) of every failed call
        self.pii_types = list(pii_types)

    @property
    def user_message(self) -> str:
        """Vietnamese explanation that is safe to show in the UI."""
        return describe_failure(
            is_private=self.is_private, causes=self.causes, pii_types=self.pii_types
        )


@dataclass(slots=True)
class ProviderRequest:
    """Normalized request passed to every TranslationProvider adapter."""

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
    """Normalized non-streaming response from a TranslationProvider."""

    translated_text: str
    provider_name: str
    model_name: str
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(slots=True)
class StreamDelta:
    """Incremental chunk emitted by `translate_stream()`."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    done: bool = False


class TranslationProvider(ABC):
    """Abstract base class implemented by Internal LLM and Public LLM adapters."""

    name: str
    kind: ProviderKind
    backend: str
    model_name: str
    is_internal: bool
    supports_streaming: bool
    enabled: bool = True

    @property
    def available_models(self) -> list[str]:
        return [self.model_name] if self.model_name else []

    @abstractmethod
    async def translate(self, request: ProviderRequest) -> ProviderResult:
        """Translate text and return the complete result."""

    async def translate_stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[StreamDelta]:
        """Stream translated text deltas."""
        result = await self.translate(request)
        yield StreamDelta(
            text=result.translated_text,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            done=True,
        )

    async def healthcheck(self) -> bool:
        return self.enabled
