"""Test nơi duy nhất thử lần lượt các nhà cung cấp."""

from __future__ import annotations

import unittest

from app.providers.base import AllProvidersFailedError, ProviderError, ProviderRequest
from app.routing.fallback import ProviderAttempts
from tests.test_pipeline import _build_service

REQUEST = ProviderRequest(text="hello", source_lang="en")


class TestProviderAttempts(unittest.IsolatedAsyncioTestCase):
    def _attempts(self, *, mode: str = "public", **failing: bool):
        service, self.providers, _ = _build_service(**failing)
        self.router = service.router
        return ProviderAttempts(self.router, self.router.route(text="hello", mode=mode))

    async def test_first_choice_answers(self) -> None:
        answer = await self._attempts().call(lambda p: p.translate(REQUEST))
        self.assertEqual((answer.provider.name, answer.fallback_triggered), ("public_llm", False))
        self.assertEqual(self.providers["internal_llm"].calls, [])

    async def test_next_provider_answers(self) -> None:
        answer = await self._attempts(public_fail=True).call(lambda p: p.translate(REQUEST))
        self.assertEqual((answer.provider.name, answer.fallback_from), ("internal_llm", "public_llm"))
        self.assertEqual(self.router.get_breaker("public_llm").failure_count, 1)

    async def test_private_request_never_reaches_a_public_provider(self) -> None:
        attempts = self._attempts(mode="internal", internal_fail=True)
        # Dù danh sách nhà cung cấp bị sai cũng không được vượt qua lần kiểm tra cuối
        attempts.candidates = list(self.providers.values())
        with self.assertRaises(AllProvidersFailedError) as ctx:
            await attempts.call(lambda p: p.translate(REQUEST))
        self.assertTrue(ctx.exception.is_private)
        self.assertEqual(self.providers["public_llm"].calls, [])

    async def test_error_keeps_reasons_but_not_unknown_messages(self) -> None:
        async def send(provider):
            if provider.is_internal:
                raise ValueError("secret document text")
            raise ProviderError("slow", provider_name=provider.name, reason="timeout")

        with self.assertRaises(AllProvidersFailedError) as ctx:
            await self._attempts().call(send)
        self.assertEqual(
            ctx.exception.causes, [("public_llm", "timeout"), ("internal_llm", "unknown")]
        )
        self.assertNotIn("secret", str(ctx.exception.errors))

    async def test_no_provider_left(self) -> None:
        service, providers, _ = _build_service()
        for provider in providers.values():
            provider.enabled = False
        with self.assertRaises(AllProvidersFailedError) as ctx:
            ProviderAttempts(service.router, service.router.route(text="hello"))
        self.assertEqual(ctx.exception.errors, ["no_healthy_candidates"])


class TestDocumentOptions(unittest.TestCase):
    def test_form_fields_become_options(self) -> None:
        from app.api.routes import _document_options

        options = _document_options(
            source_lang="ko", target_lang="vi", mode="internal", internal_model=" qwen3:14b ",
            tone="", is_confidential=False, glossary_json='{"a": "b"}', do_not_translate="x, y",
        )
        self.assertEqual((options.source_lang, options.internal_model, options.tone), ("ko", "qwen3:14b", None))
        self.assertTrue(options.is_confidential and options.is_private)
        self.assertEqual((options.glossary, options.do_not_translate), ({"a": "b"}, ["x", "y"]))


if __name__ == "__main__":
    unittest.main()
