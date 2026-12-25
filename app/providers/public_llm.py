"""PublicLLMProvider adapter for cloud LLM APIs (Gemini Flash / OpenAI / OpenAI-compat)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import httpx

from app.core.config import PublicLLMSettings
from app.prompts.translation_prompt import build_system_prompt, build_user_prompt
from app.providers.base import (
    ProviderError,
    ProviderRequest,
    ProviderResult,
    StreamDelta,
    TranslationProvider,
)
from app.providers.openai_compat import openai_compat_complete, openai_compat_stream


class PublicLLMProvider(TranslationProvider):
    """Cloud LLM adapter. ALWAYS marked `is_internal = False`."""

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

    def _build_prompts(self, request: ProviderRequest) -> tuple[str, str]:
        system_prompt = build_system_prompt(
            source_lang=request.source_lang,
            target_lang=request.target_lang,
            tone=request.tone,
            glossary_section=request.glossary_section,
            previous_context=request.previous_context,
            retry_note=request.retry_note,
        )
        user_prompt = build_user_prompt(request.text, target_lang=request.target_lang)
        return system_prompt, user_prompt

    def _validate_api_key(self) -> None:
        if not self.settings.api_key:
            raise ProviderError(
                f"PUBLIC_LLM_API_KEY is missing for backend '{self.backend}'",
                provider_name=self.name,
                retryable=False,
                reason="auth",
            )

    async def translate(self, request: ProviderRequest) -> ProviderResult:
        system_prompt, user_prompt = self._build_prompts(request)

        if self.backend == "mock":
            translated = f"[VI-PUBLIC-LLM:{request.source_lang}] {request.text}"
            return ProviderResult(
                translated_text=translated,
                provider_name=self.name,
                model_name=f"mock-{self.model_name}",
                input_tokens=max(1, (len(system_prompt) + len(user_prompt)) // 4),
                output_tokens=max(1, len(translated) // 4),
            )

        self._validate_api_key()
        return await openai_compat_complete(
            client=self.client,
            provider_name=self.name,
            base_url=self.settings.base_url,
            api_key=self.settings.api_key,
            model=self.settings.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=(
                request.temperature_override
                if request.temperature_override is not None
                else self.settings.temperature
            ),
            max_tokens=self.settings.max_tokens,
        )

    async def translate_stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[StreamDelta]:
        system_prompt, user_prompt = self._build_prompts(request)

        if self.backend == "mock":
            full = f"[VI-PUBLIC-LLM:{request.source_lang}] {request.text}"
            parts = full.split(" ")
            for idx, part in enumerate(parts):
                piece = part if idx == 0 else f" {part}"
                await asyncio.sleep(0)
                yield StreamDelta(text=piece, done=False)
            yield StreamDelta(
                text="",
                input_tokens=max(1, (len(system_prompt) + len(user_prompt)) // 4),
                output_tokens=max(1, len(full) // 4),
                done=True,
            )
            return

        self._validate_api_key()
        async for delta in openai_compat_stream(
            client=self.client,
            provider_name=self.name,
            base_url=self.settings.base_url,
            api_key=self.settings.api_key,
            model=self.settings.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=self.settings.temperature,
            max_tokens=self.settings.max_tokens,
        ):
            yield delta
