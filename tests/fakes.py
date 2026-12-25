"""Nhà cung cấp giả lập cho kết quả cố định, để test chọn đường, dự phòng và stream."""

from __future__ import annotations

from collections.abc import AsyncIterator

from app.providers.base import (
    ProviderError,
    ProviderKind,
    ProviderRequest,
    ProviderResult,
    StreamDelta,
    TranslationProvider,
)


class FakeProvider(TranslationProvider):
    def __init__(
        self,
        *,
        name: str,
        kind: ProviderKind,
        is_internal: bool,
        supports_streaming: bool = True,
        should_fail: bool = False,
        response_prefix: str | None = None,
        enabled: bool = True,
    ) -> None:
        self.name = name
        self.kind = kind
        self.backend = "fake"
        self.model_name = f"fake-{name}"
        self.is_internal = is_internal
        self.supports_streaming = supports_streaming
        self.should_fail = should_fail
        self.response_prefix = response_prefix or f"[{name}]"
        self.enabled = enabled
        self.calls: list[ProviderRequest] = []

    async def translate(self, request: ProviderRequest) -> ProviderResult:
        self.calls.append(request)
        if self.should_fail:
            raise ProviderError(f"{self.name} simulated failure", provider_name=self.name)
        return ProviderResult(
            translated_text=f"{self.response_prefix} {request.text}",
            provider_name=self.name,
            model_name=self.model_name,
            input_tokens=10,
            output_tokens=12,
        )

    async def translate_stream(
        self, request: ProviderRequest
    ) -> AsyncIterator[StreamDelta]:
        self.calls.append(request)
        if self.should_fail:
            raise ProviderError(f"{self.name} simulated stream failure", provider_name=self.name)
        full = f"{self.response_prefix} {request.text}"
        mid = max(1, len(full) // 2)
        yield StreamDelta(text=full[:mid], done=False)
        yield StreamDelta(text=full[mid:], input_tokens=10, output_tokens=12, done=True)
