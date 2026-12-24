"""Tests for TranslateGemma 12B native prompting, glossary locking, and Qwen3-14B comparison."""

from __future__ import annotations

import json
import unittest
from typing import Any

import httpx

from app.core.config import InternalLLMSettings, Settings
from app.core.observability import MetricsCollector
from app.models.schemas import TranslateRequest
from app.pipeline.cache import InMemoryTranslationCache
from app.pipeline.glossary import Glossary, protect_terms_for_mt, restore_protected_terms
from app.pipeline.service import TranslationService
from app.prompts.translation_prompt import (
    build_translategemma_prompt,
    is_translategemma_model,
)
from app.providers.base import ProviderRequest
from app.providers.internal_llm import InternalLLMProvider
from app.routing.router import TranslationRouter
from tests.fakes import FakeProvider


class TestTranslateGemmaAndComparison(unittest.IsolatedAsyncioTestCase):
    def test_translategemma_prompt_matches_google_single_turn_spec(self) -> None:
        self.assertTrue(is_translategemma_model("translategemma:12b"))
        self.assertTrue(is_translategemma_model("translategemma:4b"))
        self.assertFalse(is_translategemma_model("qwen3:14b"))

        prompt = build_translategemma_prompt(
            "我们在一棵大树下休息。",
            source_lang="zh-CN",
            target_lang="vi",
        )
        self.assertIn(
            "You are a professional Chinese (Simplified) (zh-Hans) to Vietnamese (vi) translator.",
            prompt,
        )
        self.assertIn("Produce only the Vietnamese translation", prompt)
        # Google TranslateGemma requires two blank lines (\n\n\n) before payload and NO XML wrapper
        self.assertIn("into Vietnamese:\n\n\n我们在一棵大树下休息。", prompt)
        self.assertNotIn("<source_text>", prompt)

    def test_glossary_and_dnt_placeholder_roundtrip(self) -> None:
        src = "Please check the deployment pipeline on `main` for ProjectX at https://projectx.io/pipeline."
        masked, token_map = protect_terms_for_mt(
            src,
            terms={"deployment pipeline": "luồng triển khai"},
            do_not_translate=["ProjectX"],
        )
        self.assertEqual(len(token_map), 2)
        # Code span `main` and URL path `/pipeline` must remain untouched
        self.assertIn("`main`", masked)
        self.assertIn("https://projectx.io/pipeline", masked)
        self.assertNotIn("deployment pipeline", masked)
        self.assertNotIn("ProjectX", masked)

        simulated_mt = masked.replace("Please check the", "Vui lòng kiểm tra").replace(
            "on `main` for", "trên `main` cho"
        )
        restored = restore_protected_terms(simulated_mt, token_map)
        self.assertIn("luồng triển khai", restored)
        self.assertIn("ProjectX", restored)
        self.assertNotIn("ZXK", restored)

    async def test_translategemma_sends_single_user_turn_and_restores_split_stream_tokens(
        self,
    ) -> None:
        captured_payloads: list[dict[str, Any]] = []

        def handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            captured_payloads.append(body)
            user_msg = body["messages"][0]["content"]
            # Extract masked payload after the two blank lines
            payload_text = user_msg.split("\n\n\n", 1)[1]
            if body.get("stream"):
                # Deliberately split `ZXK00Q` and `ZXK01Q` across SSE chunk boundaries!
                sse_lines = [
                    'data: {"choices":[{"delta":{"content":"Vui lòng kiểm tra ZXK"}}]}\n\n',
                    'data: {"choices":[{"delta":{"content":"00Q của Z"}}]}\n\n',
                    'data: {"choices":[{"delta":{"content":"XK01Q ngay."}}],"usage":{"prompt_tokens":20,"completion_tokens":10}}\n\n',
                    "data: [DONE]\n\n",
                ]
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content="".join(sse_lines).encode("utf-8"),
                )
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": f"Đã dịch sát: {payload_text}"}}],
                    "usage": {"prompt_tokens": 22, "completion_tokens": 11},
                },
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            cfg = InternalLLMSettings(
                enabled=True,
                backend="openai_compat",
                base_url="http://ollama.local:11434/v1",
                model="translategemma:12b",
                secondary_model="qwen3:14b",
            )
            provider = InternalLLMProvider(cfg, client)

            req = ProviderRequest(
                text="Check deployment pipeline for ProjectX.",
                source_lang="en",
                target_lang="vi",
                strict_terms={"deployment pipeline": "luồng triển khai"},
                strict_dnt=["ProjectX"],
            )
            res = await provider.translate(req)
            self.assertEqual(res.model_name, "translategemma:12b")
            self.assertIn("luồng triển khai", res.translated_text)
            self.assertIn("ProjectX", res.translated_text)
            # Single `user` role ONLY (no `system` role and no `reasoning_effort`)
            self.assertEqual(len(captured_payloads[0]["messages"]), 1)
            self.assertEqual(captured_payloads[0]["messages"][0]["role"], "user")
            self.assertNotIn("reasoning_effort", captured_payloads[0])

            # Test streaming token restoration without leaking partial `ZXK...`
            deltas: list[str] = []
            async for d in provider.translate_stream(req):
                if d.text:
                    deltas.append(d.text)
            joined_stream = "".join(deltas)
            self.assertEqual(joined_stream, "Vui lòng kiểm tra luồng triển khai của ProjectX ngay.")
        finally:
            await client.aclose()

    async def test_side_by_side_model_comparison_and_404_fallback_to_qwen3(self) -> None:
        translategemma_installed = False
        called_models: list[str] = []

        def handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            model = body["model"]
            called_models.append(model)
            if model == "translategemma:12b" and not translategemma_installed:
                return httpx.Response(
                    404,
                    json={"error": {"message": "model 'translategemma:12b' not found"}},
                )
            if model == "translategemma:12b":
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": "Bản dịch sát nghĩa từ TranslateGemma 12B."}}],
                        "usage": {"prompt_tokens": 18, "completion_tokens": 10},
                    },
                )
            # Qwen3-14B verifies system+user roles & reasoning_effort="none"
            assert len(body["messages"]) == 2
            assert body.get("reasoning_effort") == "none"
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Bản dịch mượt văn phong từ Qwen3 14B."}}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 12},
                },
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            settings = Settings()
            settings.internal_llm = InternalLLMSettings(
                enabled=True,
                backend="openai_compat",
                base_url="http://ollama.local:11434/v1",
                model="translategemma:12b",
                secondary_model="qwen3:14b",
            )
            public_fake = FakeProvider(name="public_llm", kind="public_llm", is_internal=False)
            internal_prov = InternalLLMProvider(settings.internal_llm, client)
            router = TranslationRouter(
                providers={"public_llm": public_fake, "internal_llm": internal_prov},
                routing_settings=settings.routing,
                circuit_settings=settings.circuit_breaker,
            )
            service = TranslationService(
                settings=settings,
                router=router,
                cache=InMemoryTranslationCache(max_items=100, ttl_seconds=60),
                base_glossary=Glossary(),
                metrics=MetricsCollector(),
            )

            # 1. Before `ollama pull translategemma:12b`: automatically falls back to `qwen3:14b` internally!
            r_fallback = await service.translate(
                TranslateRequest(
                    text="The contract takes effect immediately upon signature.",
                    source_lang="en",
                    target_lang="vi",
                    mode="internal",
                    internal_model="translategemma:12b",
                    skip_cache=True,
                )
            )
            self.assertEqual(r_fallback.model_used, "qwen3:14b")
            self.assertIn("Qwen3 14B", r_fallback.translated_text)
            # Zero leakage to public_llm!
            self.assertEqual(len(public_fake.calls), 0)

            # 2. Once `translategemma:12b` is pulled: comparing both models on the EXACT same text works without cache collision!
            translategemma_installed = True
            same_sentence = "Party A shall indemnify Party B against all direct damages."

            r_tg = await service.translate(
                TranslateRequest(
                    text=same_sentence,
                    source_lang="en",
                    target_lang="vi",
                    mode="internal",
                    internal_model="translategemma:12b",
                )
            )
            r_qwen = await service.translate(
                TranslateRequest(
                    text=same_sentence,
                    source_lang="en",
                    target_lang="vi",
                    mode="internal",
                    internal_model="qwen3:14b",
                )
            )
            self.assertEqual(r_tg.model_used, "translategemma:12b")
            self.assertEqual(r_qwen.model_used, "qwen3:14b")
            self.assertNotEqual(r_tg.translated_text, r_qwen.translated_text)
            self.assertFalse(r_qwen.cache_hit)
        finally:
            await client.aclose()


if __name__ == "__main__":
    unittest.main()
