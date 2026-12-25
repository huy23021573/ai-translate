"""Nơi duy nhất thử lần lượt các nhà cung cấp được phép cho đến khi có một nơi trả lời."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass

from app.providers.base import (
    AllProvidersFailedError,
    ProviderError,
    ProviderResult,
    TranslationProvider,
)
from app.routing.router import RoutingDecision, TranslationRouter


@dataclass(slots=True)
class FallbackResult:
    result: ProviderResult
    provider: TranslationProvider
    fallback_from: str | None  # tên của lựa chọn đầu tiên, khi nơi khác đã trả lời thay

    @property
    def fallback_triggered(self) -> bool:
        return self.fallback_from is not None


class ProviderAttempts:
    """Các nhà cung cấp một yêu cầu được dùng, và lỗi của những nơi đã thử.

    Duyệt qua đối tượng này và báo kết quả bằng `succeeded` hoặc `failed`. `call` làm sẵn việc đó cho
    yêu cầu trả về một kết quả; khi stream thì nơi gọi tự chạy vòng lặp.
    """

    def __init__(self, router: TranslationRouter, decision: RoutingDecision) -> None:
        self.router = router
        self.decision = decision
        self.candidates = router.assert_safe_candidates(decision)
        self.errors: list[str] = []
        self.causes: list[tuple[str, str]] = []
        if not self.candidates:
            self.errors.append("no_healthy_candidates")
            raise self.error()

    def __iter__(self) -> Iterator[TranslationProvider]:
        for provider in self.candidates:
            # Kiểm tra thêm một lớp bảo vệ trước mỗi lần gọi ra ngoài.
            if self.decision.is_private and not provider.is_internal:
                self.errors.append(f"{provider.name}:blocked_by_privacy_firewall")
                continue
            yield provider

    def is_fallback(self, provider: TranslationProvider) -> bool:
        return provider is not self.candidates[0]

    def succeeded(self, provider: TranslationProvider) -> None:
        self.router.get_breaker(provider.name).record_success()

    def failed(self, provider: TranslationProvider, exc: Exception) -> None:
        self.router.get_breaker(provider.name).record_failure()
        # Chỉ lỗi của nhà cung cấp mới có thông báo chắc chắn không chứa nội dung tài liệu
        detail = str(exc) if isinstance(exc, ProviderError) else type(exc).__name__
        self.errors.append(f"{provider.name}:{detail}")
        self.causes.append((provider.name, getattr(exc, "reason", "unknown")))

    def error(self) -> AllProvidersFailedError:
        return AllProvidersFailedError(
            "All permitted translation providers failed."
            if self.causes
            else "No permitted translation provider is available.",
            is_private=self.decision.is_private,
            errors=self.errors,
            causes=self.causes,
            pii_types=self.decision.pii_scan.pii_types,
        )

    async def call(
        self, send: Callable[[TranslationProvider], Awaitable[ProviderResult]]
    ) -> FallbackResult:
        """Trả về câu trả lời đầu tiên, hoặc báo `AllProvidersFailedError`."""
        for provider in self:
            try:
                result = await send(provider)
            except Exception as exc:
                self.failed(provider, exc)
                continue
            self.succeeded(provider)
            first_choice = self.candidates[0].name if self.is_fallback(provider) else None
            return FallbackResult(result, provider, first_choice)
        raise self.error()
