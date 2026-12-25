"""Bộ kết nối LLM tự chạy có API kiểu OpenAI (Ollama / vLLM).

Cho phép so sánh các model nội bộ, và tự chọn prompt theo model:
1. `TranslateGemma` (`translategemma:12b`, `translategemma:4b`, `translategemma:27b`):
   - Dùng prompt một lượt chính thức của Google (2 dòng trống, không có vai `system`)
   - Giữ đúng thuật ngữ và từ không dịch bằng cách khóa mã `ZXK00Q`
2. `Qwen3` (`qwen3:14b`, v.v.) và các LLM làm theo lời dặn:
   - Dùng prompt system + user, `reasoning_effort="none"` và lọc `<think>`
3. Dự phòng an toàn, chỉ trong nội bộ:
   - Nếu model chính chưa được tải về Ollama (HTTP 404), tự chuyển sang
     `secondary_model` (ví dụ `qwen3:14b`) trên CÙNG máy chủ nội bộ,
     KHÔNG BAO GIỜ gọi API bên ngoài.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.core.config import InternalLLMSettings
from app.pipeline.glossary import protect_terms_for_mt, restore_protected_terms
from app.prompts.translation_prompt import (
    build_system_prompt,
    build_translategemma_prompt,
    build_user_prompt,
    is_translategemma_model,
)
from app.providers.base import (
    ProviderError,
    ProviderRequest,
    ProviderResult,
    StreamDelta,
    TranslationProvider,
    stream_mock_text,
)
from app.providers.openai_compat import openai_compat_complete, openai_compat_stream


class _ProtectedTokenStreamRestorer:
    """Trả lại dần các mã `ZXK00Q` thành thuật ngữ trong lúc stream SSE."""

    _MAX_HOLD = 8  # `ZXK00Q` dài 6 ký tự; giữ lại tối đa 8 ký tự cuối gần chữ `Z`

    def __init__(self, token_map: dict[str, str]) -> None:
        self._map = token_map
        self._buf = ""

    def feed(self, chunk: str) -> str:
        if not self._map:
            return chunk
        if not chunk:
            return ""
        self._buf += chunk
        self._buf = restore_protected_terms(self._buf, self._map)

        # Giữ lại phần đầu `ZXK...` có thể chưa trọn ở cuối bộ đệm
        upper_tail = self._buf[-self._MAX_HOLD :].upper()
        z_pos = upper_tail.rfind("Z")
        if z_pos != -1:
            cut_from_end = len(upper_tail) - z_pos
            candidate_tail = self._buf[-cut_from_end:]
            if len(candidate_tail) < 7:
                emit = self._buf[:-cut_from_end]
                self._buf = candidate_tail
                return emit

        emit = self._buf
        self._buf = ""
        return emit

    def flush(self) -> str:
        if not self._buf:
            return ""
        out = restore_protected_terms(self._buf, self._map)
        self._buf = ""
        return out


class InternalLLMProvider(TranslationProvider):
    """Bộ kết nối LLM tự chạy (`translategemma:12b` + `qwen3:14b`). LUÔN có `is_internal = True`."""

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

    @property
    def available_models(self) -> list[str]:
        return self.settings.available_models

    def resolve_model(self, preferred_model: str | None = None) -> str:
        cleaned = (preferred_model or "").strip()
        if cleaned:
            # Chỉ nhận các model nội bộ đã cấu hình nếu danh sách không rỗng,
            # hoặc các họ model được phép (`translategemma:*`, `qwen*`) trên máy chủ nội bộ.
            allowed = set(self.settings.available_models)
            if cleaned in allowed or cleaned.startswith(("translategemma", "qwen")):
                return cleaned
        return self.settings.model

    def _fallback_internal_model(self, failed_model: str) -> str | None:
        for candidate in self.settings.available_models:
            if candidate != failed_model:
                return candidate
        return None

    def _build_prompts_for_model(
        self, request: ProviderRequest, active_model: str
    ) -> tuple[str | None, str, dict[str, str]]:
        if is_translategemma_model(active_model):
            protected_text, token_map = protect_terms_for_mt(
                request.text,
                terms=request.strict_terms,
                do_not_translate=request.strict_dnt,
            )
            user_prompt = build_translategemma_prompt(
                protected_text,
                source_lang=request.source_lang,
                target_lang=request.target_lang,
            )
            return None, user_prompt, token_map

        system_prompt = build_system_prompt(
            source_lang=request.source_lang,
            target_lang=request.target_lang,
            tone=request.tone,
            glossary_section=request.glossary_section,
            previous_context=request.previous_context,
            retry_note=request.retry_note,
        )
        user_prompt = build_user_prompt(request.text, target_lang=request.target_lang)
        return system_prompt, user_prompt, {}

    @staticmethod
    def _mock_text(request: ProviderRequest, token_map: dict[str, str]) -> str:
        text = request.text
        if token_map:
            # Thử cả bước che và trả lại thuật ngữ khi chạy giả lập
            text, _ = protect_terms_for_mt(
                text, terms=request.strict_terms, do_not_translate=request.strict_dnt
            )
        return restore_protected_terms(f"[VI-INTERNAL-LLM:{request.source_lang}] {text}", token_map)

    def _extra_body_for_model(self, active_model: str) -> dict[str, Any] | None:
        if is_translategemma_model(active_model):
            return None
        if self.settings.disable_thinking:
            # Ollama `/v1/chat/completions` tắt phần suy nghĩ của Qwen3 bằng `reasoning_effort="none"`.
            return {"reasoning_effort": "none"}
        return None

    @staticmethod
    def _is_model_missing_error(exc: ProviderError) -> bool:
        if exc.status_code == 404:
            return True
        msg = str(exc).lower()
        return "not found" in msg or "does not exist" in msg

    async def _complete_once(
        self, request: ProviderRequest, active_model: str
    ) -> ProviderResult:
        system_prompt, user_prompt, token_map = self._build_prompts_for_model(
            request, active_model
        )

        if self.backend == "mock":
            raw_mock = self._mock_text(request, token_map)
            return ProviderResult(
                translated_text=raw_mock,
                provider_name=self.name,
                model_name=f"mock-{active_model}",
                input_tokens=max(1, (len(system_prompt or "") + len(user_prompt)) // 4),
                output_tokens=max(1, len(raw_mock) // 4),
            )

        res = await openai_compat_complete(
            client=self.client,
            provider_name=self.name,
            base_url=self.settings.base_url,
            api_key=self.settings.api_key,
            model=active_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=(
                request.temperature_override
                if request.temperature_override is not None
                else self.settings.temperature
            ),
            max_tokens=self.settings.max_tokens,
            extra_body=self._extra_body_for_model(active_model),
        )
        if token_map:
            res.translated_text = restore_protected_terms(res.translated_text, token_map)
        return res

    async def translate(self, request: ProviderRequest) -> ProviderResult:
        active_model = self.resolve_model(request.preferred_model)
        try:
            return await self._complete_once(request, active_model)
        except ProviderError as exc:
            backup_model = self._fallback_internal_model(active_model)
            if backup_model and self._is_model_missing_error(exc):
                return await self._complete_once(request, backup_model)
            raise

    async def _stream_once(
        self, request: ProviderRequest, active_model: str
    ) -> AsyncIterator[StreamDelta]:
        system_prompt, user_prompt, token_map = self._build_prompts_for_model(
            request, active_model
        )
        is_tg = is_translategemma_model(active_model)

        if self.backend == "mock":
            full = self._mock_text(request, token_map)
            input_tokens = max(1, (len(system_prompt or "") + len(user_prompt)) // 4)
            async for delta in stream_mock_text(full, input_tokens=input_tokens):
                yield delta
            return

        restorer = _ProtectedTokenStreamRestorer(token_map) if token_map else None
        async for delta in openai_compat_stream(
            client=self.client,
            provider_name=self.name,
            base_url=self.settings.base_url,
            api_key=self.settings.api_key,
            model=active_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=self.settings.temperature,
            max_tokens=self.settings.max_tokens,
            extra_body=self._extra_body_for_model(active_model),
            strip_think_tags=(not is_tg) and self.settings.disable_thinking,
        ):
            if restorer is not None:
                if delta.text:
                    emitted = restorer.feed(delta.text)
                    if emitted:
                        yield StreamDelta(
                            text=emitted,
                            input_tokens=delta.input_tokens,
                            output_tokens=delta.output_tokens,
                            done=False,
                        )
                if delta.done:
                    tail = restorer.flush()
                    if tail:
                        yield StreamDelta(text=tail, done=False)
                    yield delta
                elif not delta.text and (delta.input_tokens or delta.output_tokens):
                    yield delta
            else:
                yield delta

    async def translate_stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[StreamDelta]:
        active_model = self.resolve_model(request.preferred_model)
        emitted_any = False
        try:
            async for delta in self._stream_once(request, active_model):
                if delta.text:
                    emitted_any = True
                delta.model_name = active_model
                yield delta
        except ProviderError as exc:
            backup_model = self._fallback_internal_model(active_model)
            if not emitted_any and backup_model and self._is_model_missing_error(exc):
                async for delta in self._stream_once(request, backup_model):
                    delta.model_name = backup_model
                    yield delta
                return
            raise
