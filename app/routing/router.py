"""Chọn đường dịch 2 chế độ (Public hoặc Internal) với lớp chặn lộ dữ liệu bắt buộc.

Luật chọn đường:
1. Chặn lộ dữ liệu (ƯU TIÊN CAO NHẤT):
   Nếu `mode == "internal"`, `is_confidential == True` hoặc `PIIGuard` tìm thấy dữ liệu cá nhân
   -> CHỈ dùng `internal_llm` (`provider.is_internal == True`).
   -> KHÔNG BAO GIỜ gửi hay chuyển dự phòng sang `public_llm`.
2. Chế độ Public:
   `mode == "public"` và không có dấu hiệu bảo mật hay dữ liệu cá nhân
   -> `public_llm` (chính), có thể chuyển dự phòng an toàn sang `internal_llm` khi
      `fallback_public_to_internal=True`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.core.config import CircuitBreakerSettings, RoutingSettings
from app.models.schemas import PrivacyLevel, TranslationMode
from app.providers.base import TranslationProvider
from app.routing.circuit_breaker import CircuitBreaker
from app.routing.pii_guard import PIIGuard, PIIScanResult


@dataclass(slots=True)
class RoutingDecision:
    candidates: list[TranslationProvider]
    privacy_level: PrivacyLevel
    reason: str
    pii_scan: PIIScanResult = field(default_factory=lambda: PIIScanResult(has_pii=False))

    @property
    def is_private(self) -> bool:
        return self.privacy_level == "private"


class TranslationRouter:
    """Chọn danh sách nhà cung cấp theo thứ tự, tách biệt chặt chẽ Public và Internal."""

    def __init__(
        self,
        *,
        providers: dict[str, TranslationProvider],
        routing_settings: RoutingSettings,
        circuit_settings: CircuitBreakerSettings,
        pii_guard: PIIGuard | None = None,
    ) -> None:
        self.providers = providers
        self.routing = routing_settings
        self.pii_guard = pii_guard or PIIGuard(enabled=routing_settings.pii_detection_enabled)
        self.breakers: dict[str, CircuitBreaker] = {
            name: CircuitBreaker(
                failure_threshold=circuit_settings.failure_threshold,
                recovery_seconds=circuit_settings.recovery_seconds,
            )
            for name in providers
        }

    def get_breaker(self, provider_name: str) -> CircuitBreaker:
        return self.breakers[provider_name]

    def _by_names(self, names: list[str], *, require_internal: bool) -> list[TranslationProvider]:
        selected: list[TranslationProvider] = []
        seen: set[str] = set()
        for name in names:
            if name in seen:
                continue
            provider = self.providers.get(name)
            if provider is None or not provider.enabled:
                continue
            # CHẶN CỨNG: loại mọi nhà cung cấp bên ngoài khi dữ liệu là riêng tư.
            if require_internal and not provider.is_internal:
                continue
            selected.append(provider)
            seen.add(name)
        return selected

    def _filter_by_circuit_breaker(
        self, ordered: list[TranslationProvider]
    ) -> list[TranslationProvider]:
        return [p for p in ordered if self.breakers[p.name].allow_request()]

    def route(
        self,
        *,
        text: str,
        mode: TranslationMode = "public",
        is_confidential: bool = False,
    ) -> RoutingDecision:
        pii_scan = self.pii_guard.scan(text)
        force_private = is_confidential or mode == "internal" or pii_scan.has_pii

        if force_private:
            if is_confidential:
                reason = "confidential_flag"
            elif mode == "internal":
                reason = "mode_internal"
            else:
                reason = f"pii_detected:{','.join(pii_scan.pii_types)}"

            preferred_names = ["internal_llm"]
            for name, provider in self.providers.items():
                if provider.is_internal and name not in preferred_names:
                    preferred_names.append(name)

            allowed = self._by_names(preferred_names, require_internal=True)
            candidates = self._filter_by_circuit_breaker(allowed)
            return RoutingDecision(
                candidates=candidates,
                privacy_level="private",
                reason=reason,
                pii_scan=pii_scan,
            )

        preferred = ["public_llm"]
        if self.routing.fallback_public_to_internal:
            preferred.append("internal_llm")

        allowed = self._by_names(preferred, require_internal=False)
        candidates = self._filter_by_circuit_breaker(allowed)
        return RoutingDecision(
            candidates=candidates,
            privacy_level="public",
            reason="mode_public",
            pii_scan=pii_scan,
        )

    def assert_safe_candidates(
        self, decision: RoutingDecision
    ) -> list[TranslationProvider]:
        """Lớp bảo vệ thêm lúc chạy, bảo đảm không nhà cung cấp public nào nhận dữ liệu riêng tư."""
        if not decision.is_private:
            return decision.candidates
        return [p for p in decision.candidates if p.is_internal]
