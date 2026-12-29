"""Bộ kết nối API LLM trên mạng (Gemini Flash / OpenAI / kiểu OpenAI)."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx

from app.core.config import PublicLLMSettings
from app.providers.base import (
    ProviderError,
    ProviderRequest,
    ProviderResult,
    StreamDelta,
    TranslationProvider,
    mock_tokens,
    stream_mock_text,
)
from app.providers.openai_compat import openai_compat_complete, openai_compat_stream


class PublicLLMProvider(TranslationProvider):
    """Bộ kết nối LLM trên mạng. LUÔN có `is_internal = False`."""

    name = "public_llm"
    kind = "public_llm"
    is_internal = False
    supports_streaming = True

    def __init__(self, settings: PublicLLMSettings, client: httpx.AsyncClient) -> None:
        self.settings = settings
        self.client = client
        self.backend = settings.backend
        self.model_name = settings.model
        self.enabled = settings.enabled

    def _validate_api_key(self) -> None:
        if not self.settings.api_key:
            raise ProviderError(
                f"PUBLIC_LLM_API_KEY is missing for backend '{self.backend}'",
                provider_name=self.name,
                retryable=False,
                reason="auth",
            )

    @staticmethod
    def _mock_text(request: ProviderRequest) -> str:
        return f"[VI-PUBLIC-LLM:{request.source_lang}] {request.text}"

    async def translate(self, request: ProviderRequest) -> ProviderResult:
        prompts = self._instruction_prompts(request)
        if self.backend == "mock":
            return self._mock_result(self._mock_text(request), self.model_name, *prompts)

        self._validate_api_key()
        args = self._call_args(self.settings.model, *prompts)
        if request.temperature_override is not None:
            args["temperature"] = request.temperature_override
        return await openai_compat_complete(**args)

    async def translate_stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[StreamDelta]:
        prompts = self._instruction_prompts(request)
        if self.backend == "mock":
            async for delta in stream_mock_text(
                self._mock_text(request), input_tokens=mock_tokens(*prompts)
            ):
                yield delta
            return

        self._validate_api_key()
        async for delta in openai_compat_stream(**self._call_args(self.settings.model, *prompts)):
            yield delta
