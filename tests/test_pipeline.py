"""End-to-end tests for 2-mode TranslationService (privacy leak guard, cache, fallback, SSE, logs)."""

from __future__ import annotations

import logging
import unittest

from app.core.config import Settings
from app.core.observability import LOGGER_NAME, MetricsCollector
from app.models.schemas import TranslateRequest
from app.pipeline.cache import InMemoryTranslationCache
from app.pipeline.glossary import Glossary
from app.pipeline.service import TranslationService
from app.providers.base import AllProvidersFailedError, ProviderRequest, ProviderResult, StreamDelta
from app.routing.router import TranslationRouter
from tests.fakes import FakeProvider


class _FlakyCJKLeakProvider(FakeProvider):
    """Returns a translation with leaked Chinese characters on call 1, then clean Vietnamese on retry."""

    def __init__(self) -> None:
        super().__init__(name="internal_llm", kind="internal_llm", is_internal=True)

    async def translate(self, request: ProviderRequest) -> ProviderResult:
        self.calls.append(request)
        if not request.retry_note:
            return ProviderResult(
                translated_text="Chúng tôi tìm được một nơi yên tĩnh dưới một棵大树 và ngồi xuống.",
                provider_name=self.name,
                model_name=self.model_name,
                input_tokens=20,
                output_tokens=20,
            )
        return ProviderResult(
            translated_text="Chúng tôi tìm được một nơi yên tĩnh dưới một gốc cây lớn rồi ngồi xuống.",
            provider_name=self.name,
            model_name=self.model_name,
            input_tokens=25,
            output_tokens=22,
        )

    async def translate_stream(self, request: ProviderRequest):
        self.calls.append(request)
        yield StreamDelta(
            text="Chúng tôi tìm được một nơi yên tĩnh dưới một棵大树 và ngồi xuống.",
            input_tokens=20,
            output_tokens=20,
            done=True,
        )


class _CaptureHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _build_service(
    *,
    internal_fail: bool = False,
    public_fail: bool = False,
) -> tuple[TranslationService, dict[str, FakeProvider], InMemoryTranslationCache]:
    settings = Settings()
    providers = {
        "internal_llm": FakeProvider(
            name="internal_llm",
            kind="internal_llm",
            is_internal=True,
            should_fail=internal_fail,
        ),
        "public_llm": FakeProvider(
            name="public_llm",
            kind="public_llm",
            is_internal=False,
            should_fail=public_fail,
        ),
    }
    cache = InMemoryTranslationCache(max_items=100, ttl_seconds=60)
    router = TranslationRouter(
        providers=providers,
        routing_settings=settings.routing,
        circuit_settings=settings.circuit_breaker,
    )
    glossary = Glossary(
        terms={"deployment pipeline": "luồng triển khai"},
        do_not_translate=["main"],
        version="test-v1",
    )
    service = TranslationService(
        settings=settings,
        router=router,
        cache=cache,
        base_glossary=glossary,
        metrics=MetricsCollector(),
    )
    return service, providers, cache


class TestTranslationPipeline(unittest.IsolatedAsyncioTestCase):
    async def test_internal_failure_never_leaks_to_public_api(self) -> None:
        service, providers, _ = _build_service(internal_fail=True)
        with self.assertRaises(AllProvidersFailedError) as ctx:
            await service.translate(
                TranslateRequest(
                    text="Confidential salary sheet for Alice.",
                    mode="internal",
                )
            )
        self.assertTrue(ctx.exception.is_private)
        # Critical security assertion: ZERO outbound calls to public_llm
        self.assertEqual(len(providers["public_llm"].calls), 0)
        self.assertEqual(len(providers["internal_llm"].calls), 1)

    async def test_pii_in_public_mode_routes_to_internal_only(self) -> None:
        service, providers, _ = _build_service()
        resp = await service.translate(
            TranslateRequest(
                text="Contact bob@company.vn immediately.",
                mode="public",
            )
        )
        self.assertEqual(resp.privacy_level, "private")
        self.assertTrue(resp.pii_detected)
        self.assertEqual(resp.provider_used, "internal_llm")
        self.assertEqual(len(providers["public_llm"].calls), 0)
        self.assertEqual(len(providers["internal_llm"].calls), 1)

    async def test_public_fallback_triggers_when_primary_fails(self) -> None:
        service, providers, _ = _build_service(public_fail=True)
        resp = await service.translate(
            TranslateRequest(text="Hello team, please check the report.", mode="public")
        )
        self.assertEqual(resp.detected_lang, "en")
        self.assertTrue(resp.fallback_triggered)
        self.assertEqual(resp.fallback_from, "public_llm")
        self.assertEqual(resp.provider_used, "internal_llm")
        self.assertEqual(len(providers["public_llm"].calls), 1)
        self.assertEqual(len(providers["internal_llm"].calls), 1)

    async def test_translation_memory_cache_hit_and_privacy_isolation(self) -> None:
        service, providers, _ = _build_service()
        req_public = TranslateRequest(text="Good morning!", mode="public")
        r1 = await service.translate(req_public)
        r2 = await service.translate(req_public)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)
        self.assertEqual(len(providers["public_llm"].calls), 1)

        # Same text in internal mode MUST NOT hit the public cache entry
        r_priv = await service.translate(
            TranslateRequest(text="Good morning!", mode="internal")
        )
        self.assertFalse(r_priv.cache_hit)
        self.assertEqual(r_priv.privacy_level, "private")
        self.assertEqual(r_priv.provider_used, "internal_llm")

    async def test_glossary_injection_only_sends_matching_terms(self) -> None:
        service, providers, _ = _build_service()
        resp = await service.translate(
            TranslateRequest(
                text="Please check the **deployment pipeline** before pushing to `main`.",
                source_lang="en",
            )
        )
        self.assertEqual(resp.provider_used, "public_llm")
        sent_req = providers["public_llm"].calls[0]
        self.assertIn("deployment pipeline", sent_req.glossary_section)
        self.assertIn("main", sent_req.glossary_section)
        self.assertIn("deployment pipeline", resp.glossary_terms_applied)

    async def test_observability_does_not_log_sensitive_text(self) -> None:
        logger = logging.getLogger(LOGGER_NAME)
        capture = _CaptureHandler()
        logger.addHandler(capture)
        logger.setLevel(logging.INFO)
        try:
            service, _, _ = _build_service()
            secret_token = "sk-supersecretkey1234567890abcdef"
            await service.translate(
                TranslateRequest(text=f"My key is {secret_token}", source_lang="en")
            )
            self.assertTrue(capture.records)
            for rec in capture.records:
                metadata = getattr(rec, "metadata", {})
                self.assertNotIn(secret_token, str(metadata))
                self.assertNotIn("text", metadata)
                self.assertNotIn("translated_text", metadata)
                self.assertIn("provider_used", metadata)
                self.assertIn("latency_ms", metadata)
        finally:
            logger.removeHandler(capture)

    async def test_sse_stream_emits_expected_events(self) -> None:
        service, _, _ = _build_service()
        events: list[str] = []
        async for chunk in service.translate_stream(
            TranslateRequest(text="お疲れ様でした。", source_lang="auto")
        ):
            events.append(chunk)
        joined = "".join(events)
        self.assertIn("event: meta\n", joined)
        self.assertIn("event: delta\n", joined)
        self.assertIn("event: chunk_done\n", joined)
        self.assertIn("event: done\n", joined)

    async def test_sse_internal_blocks_public_fallback(self) -> None:
        service, providers, _ = _build_service(internal_fail=True)
        events: list[str] = []
        async for chunk in service.translate_stream(
            TranslateRequest(text="Secret merger plan", mode="internal")
        ):
            events.append(chunk)
        joined = "".join(events)
        self.assertIn("event: error\n", joined)
        self.assertEqual(len(providers["public_llm"].calls), 0)

    async def test_cjk_leakage_triggers_auto_retry_and_repairs(self) -> None:
        settings = Settings()
        flaky = _FlakyCJKLeakProvider()
        providers = {
            "internal_llm": flaky,
            "public_llm": FakeProvider(name="public_llm", kind="public_llm", is_internal=False),
        }
        service = TranslationService(
            settings=settings,
            router=TranslationRouter(
                providers=providers,
                routing_settings=settings.routing,
                circuit_settings=settings.circuit_breaker,
            ),
            cache=InMemoryTranslationCache(max_items=50, ttl_seconds=60),
            base_glossary=Glossary(),
            metrics=MetricsCollector(),
        )
        resp = await service.translate(
            TranslateRequest(
                text="我们在一棵大树下找到一个安静的地方，然后坐了下来。",
                source_lang="zh-CN",
                mode="internal",
            )
        )
        self.assertTrue(resp.cjk_leakage_repaired)
        self.assertNotIn("棵大树", resp.translated_text)
        self.assertIn("gốc cây lớn", resp.translated_text)
        self.assertEqual(len(flaky.calls), 2)
        self.assertIn("棵大树", flaky.calls[1].retry_note or "")
        # Privacy firewall preserved even on retry
        self.assertEqual(len(providers["public_llm"].calls), 0)

    async def test_cjk_leakage_repaired_in_sse_stream_done_event(self) -> None:
        settings = Settings()
        flaky = _FlakyCJKLeakProvider()
        providers = {
            "internal_llm": flaky,
            "public_llm": FakeProvider(name="public_llm", kind="public_llm", is_internal=False),
        }
        service = TranslationService(
            settings=settings,
            router=TranslationRouter(
                providers=providers,
                routing_settings=settings.routing,
                circuit_settings=settings.circuit_breaker,
            ),
            cache=InMemoryTranslationCache(max_items=50, ttl_seconds=60),
            base_glossary=Glossary(),
            metrics=MetricsCollector(),
        )
        events = [
            ev
            async for ev in service.translate_stream(
                TranslateRequest(
                    text="我们在一棵大树下找到一个安静的地方，然后坐了下来。",
                    source_lang="zh-CN",
                    mode="internal",
                )
            )
        ]
        joined = "".join(events)
        self.assertIn('"cjk_leakage_repaired": true', joined)
        self.assertIn("gốc cây lớn", joined)

    async def test_cjk_uses_smaller_chunk_limit_and_reports_mismatch(self) -> None:
        service, _, _ = _build_service()
        service.settings.chunking.max_chars = 500
        service.settings.chunking.max_chars_cjk = 60

        cjk_long = (
            "今天天气非常好。我们去公园散步。我们在一棵大树下找到一个安静的地方，然后坐了下来。"
            "大家一起聊了很久，分享了最近的工作和生活。夕阳西下时我们才慢慢走回家。"
        )
        resp_cjk = await service.translate(
            TranslateRequest(text=cjk_long, source_lang="auto", mode="public")
        )
        self.assertGreater(resp_cjk.chunk_count, 1)

        resp_mismatch = await service.translate(
            TranslateRequest(
                text="お疲れ様でした。明日の会議よろしくお願いします。",
                source_lang="zh-CN",
                mode="public",
            )
        )
        self.assertTrue(resp_mismatch.lang_mismatch)
        self.assertEqual(resp_mismatch.actual_detected_lang, "ja")
        self.assertEqual(resp_mismatch.source_lang_requested, "zh-CN")


if __name__ == "__main__":
    unittest.main()
