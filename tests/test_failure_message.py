"""Test các thông báo tiếng Việt khi không nhà cung cấp nào dịch được."""

from __future__ import annotations

import io
import json
import unittest

import httpx
from docx import Document

from app.documents.options import TranslationOptions
from app.documents.service import DocumentTranslationService
from app.models.schemas import TranslateRequest
from app.providers.base import AllProvidersFailedError, ProviderError
from app.providers.openai_compat import openai_compat_complete, openai_compat_stream
from tests.test_pipeline import _build_service


def _docx(*paragraphs: str) -> bytes:
    doc = Document()
    for text in paragraphs:
        doc.add_paragraph(text)
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def _fail_with(provider, reason: str) -> None:
    async def translate(request):
        raise ProviderError("boom http://10.0.0.1", provider_name=provider.name, reason=reason)

    async def translate_stream(request):
        await translate(request)
        yield

    provider.translate = translate
    provider.translate_stream = translate_stream


class TestReasonOfHttpErrors(unittest.IsolatedAsyncioTestCase):
    async def _reasons(self, handler) -> set[str]:
        options = {
            "provider_name": "public_llm", "base_url": "http://x/v1", "api_key": "k",
            "model": "m", "system_prompt": None, "user_prompt": "hi",
            "temperature": 0.1, "max_tokens": 5,
        }
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with self.assertRaises(ProviderError) as complete:
                await openai_compat_complete(client=client, **options)
            with self.assertRaises(ProviderError) as stream:
                async for _ in openai_compat_stream(client=client, **options):
                    pass
        return {complete.exception.reason, stream.exception.reason}

    async def test_network_errors(self) -> None:
        for error, reason in (
            (httpx.ConnectTimeout, "connect"),
            (httpx.ConnectError, "connect"),
            (httpx.ReadTimeout, "timeout"),
        ):
            def handler(request, error=error):
                raise error("x", request=request)

            self.assertEqual(await self._reasons(handler), {reason})

    async def test_http_statuses(self) -> None:
        for status, body, reason in (
            (401, "", "auth"),
            (400, "API key not valid", "auth"),
            (400, "bad field", "unknown"),
            (404, "", "not_found"),
            (429, "", "rate_limit"),
            (500, "", "server"),
        ):
            def handler(request, status=status, body=body):
                return httpx.Response(status, text=body)

            self.assertEqual(await self._reasons(handler), {reason})


class TestFailureMessages(unittest.IsolatedAsyncioTestCase):
    async def _document_error(self, reason: str, *paragraphs: str, mode: str = "public") -> str:
        service, providers, _ = _build_service()
        _fail_with(providers["internal_llm"], reason)
        docs = DocumentTranslationService(service)
        job = docs.start_job(
            _docx(*paragraphs),
            filename="a.docx",
            options=TranslationOptions(mode=mode),
        )
        await job.task
        self.assertEqual(job.status, "failed")
        self.assertEqual(providers["public_llm"].calls, [])
        return job.error

    async def test_document_with_email_and_unreachable_server(self) -> None:
        # Một đoạn đi theo đường dịch từng đoạn, hai đoạn đi theo đường dịch theo lô
        for paragraphs in (
            ["Please write to alice@example.com today."],
            ["Please write to alice@example.com today.", "The meeting starts at nine."],
        ):
            error = await self._document_error("connect", *paragraphs)
            self.assertIn("Nội dung có email nên chỉ được dịch bằng model nội bộ.", error)
            self.assertIn("Không kết nối được tới server model nội bộ", error)
            self.assertNotIn("alice", error)
            self.assertNotIn("10.0.0.1", error)

    async def test_internal_mode_timeout(self) -> None:
        error = await self._document_error("timeout", "The meeting starts at nine.", mode="internal")
        self.assertIn("đang ở chế độ nội bộ/bảo mật", error)
        self.assertIn("HTTP_TIMEOUT_SECONDS", error)

    async def test_public_failure_lists_both_providers(self) -> None:
        service, providers, _ = _build_service()
        _fail_with(providers["public_llm"], "rate_limit")
        _fail_with(providers["internal_llm"], "connect")
        with self.assertRaises(AllProvidersFailedError) as ctx:
            await service.translate(TranslateRequest(text="The meeting starts at nine."))
        message = ctx.exception.user_message
        self.assertIn("Dịch vụ Public đã hết hạn mức", message)
        self.assertIn("Không kết nối được tới server model nội bộ", message)
        self.assertNotIn("chỉ", message.split(".")[0])

    async def test_stream_error_and_paused_provider(self) -> None:
        service, providers, _ = _build_service(internal_fail=True)
        request = TranslateRequest(text="The meeting starts at nine.", mode="internal")

        async def error_message() -> str:
            events = [e async for e in service.translate_stream(request)]
            self.assertTrue(events[-1].startswith("event: error"))
            return json.loads(events[-1].split("data: ", 1)[1])["message"]

        self.assertIn("lỗi không xác định", await error_message())
        breaker = service.router.get_breaker("internal_llm")
        while breaker.allow_request():
            breaker.record_failure()
        self.assertIn("tạm ngưng", await error_message())


if __name__ == "__main__":
    unittest.main()
