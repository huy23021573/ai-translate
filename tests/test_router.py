"""Test quan trọng cho TranslationRouter 2 chế độ (Public / Internal + chặn lộ dữ liệu)."""

from __future__ import annotations

import unittest

from app.core.config import CircuitBreakerSettings, RoutingSettings
from app.routing.router import TranslationRouter
from tests.fakes import FakeProvider


def _make_router(
    *,
    internal_enabled: bool = True,
    public_enabled: bool = True,
    fallback_public_to_internal: bool = True,
) -> tuple[TranslationRouter, dict[str, FakeProvider]]:
    providers = {
        "internal_llm": FakeProvider(
            name="internal_llm",
            kind="internal_llm",
            is_internal=True,
            enabled=internal_enabled,
        ),
        "public_llm": FakeProvider(
            name="public_llm",
            kind="public_llm",
            is_internal=False,
            enabled=public_enabled,
        ),
    }
    router = TranslationRouter(
        providers=providers,
        routing_settings=RoutingSettings(
            pii_detection_enabled=True,
            fallback_public_to_internal=fallback_public_to_internal,
        ),
        circuit_settings=CircuitBreakerSettings(failure_threshold=2, recovery_seconds=30.0),
    )
    return router, providers


class TestTranslationRouter(unittest.TestCase):
    def test_public_mode_routes_to_public_with_internal_fallback(self) -> None:
        router, _ = _make_router(fallback_public_to_internal=True)
        decision = router.route(text="Hello team!", mode="public")
        self.assertFalse(decision.is_private)
        self.assertEqual(decision.reason, "mode_public")
        self.assertEqual([p.name for p in decision.candidates], ["public_llm", "internal_llm"])

    def test_public_mode_without_fallback_only_uses_public(self) -> None:
        router, _ = _make_router(fallback_public_to_internal=False)
        decision = router.route(text="Hello team!", mode="public")
        self.assertEqual([p.name for p in decision.candidates], ["public_llm"])

    def test_internal_mode_never_includes_public_provider(self) -> None:
        router, _ = _make_router()
        decision = router.route(text="Internal roadmap", mode="internal")
        self.assertTrue(decision.is_private)
        self.assertEqual(decision.reason, "mode_internal")
        self.assertEqual([p.name for p in decision.candidates], ["internal_llm"])
        self.assertTrue(all(p.is_internal for p in decision.candidates))

    def test_confidential_flag_overrides_public_mode(self) -> None:
        router, _ = _make_router()
        decision = router.route(text="Hello world", mode="public", is_confidential=True)
        self.assertTrue(decision.is_private)
        self.assertEqual(decision.reason, "confidential_flag")
        self.assertEqual([p.name for p in decision.candidates], ["internal_llm"])

    def test_pii_forces_internal_only_and_blocks_public_api(self) -> None:
        router, _ = _make_router()
        decision = router.route(
            text="Please email alice@corp.vn with sk-abcdefghijklmnopqrstuvwxyz123456",
            mode="public",
        )
        self.assertTrue(decision.is_private)
        self.assertTrue(decision.pii_scan.has_pii)
        self.assertIn("email", decision.pii_scan.pii_types)
        self.assertIn("api_key_or_secret", decision.pii_scan.pii_types)
        self.assertEqual([p.name for p in decision.candidates], ["internal_llm"])

    def test_internal_down_returns_empty_not_public(self) -> None:
        router, _ = _make_router(internal_enabled=False)
        decision = router.route(text="Top secret policy", mode="internal")
        self.assertTrue(decision.is_private)
        self.assertEqual(decision.candidates, [])

    def test_internal_circuit_open_never_falls_back_to_public(self) -> None:
        router, _ = _make_router()
        breaker = router.get_breaker("internal_llm")
        breaker.record_failure()
        breaker.record_failure()
        self.assertEqual(breaker.state, "open")

        decision = router.route(text="Confidential doc", mode="internal")
        self.assertTrue(decision.is_private)
        self.assertEqual(decision.candidates, [])


if __name__ == "__main__":
    unittest.main()
