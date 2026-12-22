"""InternalLLMProvider adapter for self-hosted OpenAI-compatible LLMs (Ollama / vLLM).

Optimized for Qwen3 (`qwen3:14b`) with optional thinking-mode suppression (`think: false`
+ streaming `<think>...</think>` filtering) and configurable SSL verification for LAN IPs.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.core.config import InternalLLMSettings
from app.prompts.translation_prompt import build_system_prompt, build_user_prompt
from app.providers.base import (
    ProviderRequest,
    ProviderResult,
    StreamDelta,
    TranslationProvider,
)
from app.providers.openai_compat import openai_compat_complete, openai_compat_stream


class InternalLLMProvider(TranslationProvider):
    """Self-hosted LLM adapter. ALWAYS marked `is_internal = True`."""

    name = "internal_llm"
    kind = "internal_llm"
    is_internal = True
    supports_streaming = True

    def __init__(self, settings: InternalLLMSettings, client: httpx.AsyncClient) -> None:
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

    def _extra_body(self) -> dict[str, Any] | None:
        if self.settings.disable_thinking:
            # Ollama `/v1/chat/completions` disables Qwen3 thinking cleanly via `reasoning_effort="none"`.
            return {"reasoning_effort": "none"}
        return None

    async def translate(self, request: ProviderRequest) -> ProviderResult:
        system_prompt, user_prompt = self._build_prompts(request)

        if self.backend == "mock":
            translated = f"[VI-INTERNAL-LLM:{request.source_lang}] {request.text}"
            return ProviderResult(
                translated_text=translated,
                provider_name=self.name,
                model_name=f"mock-{self.model_name}",
                input_tokens=max(1, (len(system_prompt) + len(user_prompt)) // 4),
                output_tokens=max(1, len(translated) // 4),
            )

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
            extra_body=self._extra_body(),
        )

    async def translate_stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[StreamDelta]:
        system_prompt, user_prompt = self._build_prompts(request)

        if self.backend == "mock":
            full = f"[VI-INTERNAL-LLM:{request.source_lang}] {request.text}"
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
            extra_body=self._extra_body(),
            strip_think_tags=self.settings.disable_thinking,
        ):
            yield delta
