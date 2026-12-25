"""Trang nào xong thì đến người xem trước, không đợi dịch hết tài liệu."""

from __future__ import annotations

import asyncio
import io
import json
import re
import unittest
from unittest import mock

import docx
import pymupdf

from app.documents.options import TranslationOptions
from app.documents.service import DocumentTranslationService
from app.providers.base import ProviderError, StreamDelta
from tests.test_pipeline import _build_service

PAGES = (
    "The first page explains how the experiment was prepared.",
    "The second page lists every result of the experiment.",
    "The third page discusses what the results mean.",
)


def _pdf(texts=PAGES) -> bytes:
    doc = pymupdf.open()
    for text in texts:
        doc.new_page().insert_text((72, 100), text, fontsize=11)
    return doc.tobytes()


def _word(paragraphs: int) -> bytes:
    document = docx.Document()
    for n in range(paragraphs):
        document.add_paragraph(f"Paragraph {n} describes one step of the experiment in detail. " * 5)
    out = io.BytesIO()
    document.save(out)
    return out.getvalue()


class TestDocumentStream(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        built = _build_service()
        self.service = built[0]
        self.service.settings.paddle_layout.enabled = False
        self.docs = DocumentTranslationService(self.service)

    async def _collect(self, job, after: int = 0):
        return [
            (name, data, job.status)
            async for _, name, data in self.docs.watch_job(job, after=after)
        ]

    async def test_pages_arrive_in_order_while_the_job_is_running(self) -> None:
        job = self.docs.start_job(_pdf(), filename="a.pdf")
        events = await asyncio.wait_for(self._collect(job), 30)
        parts = [(n, d, s) for n, d, s in events if n in {"layout", "page"}]
        self.assertEqual([n for n, _, _ in parts], ["layout", "page", "page", "page"])
        self.assertEqual([d["page_number"] for _, d, _ in parts[1:]], [1, 2, 3])
        self.assertNotEqual(parts[1][2], "completed")
        self.assertEqual(job.status, "completed")
        self.assertEqual(events[-1][0], "status")
        # Những gì đã stream phải giống với tài liệu hoàn chỉnh
        self.assertEqual([d for _, d, _ in parts[1:]], job.pdf_pages)

    async def test_first_page_can_be_viewed_before_the_second_is_translated(self) -> None:
        gate = asyncio.Event()
        translate = self.docs.batch_translator.translate_segments

        async def slow(segments, **kwargs):
            if "second" in " ".join(segments):
                await gate.wait()
            return await translate(segments, **kwargs)

        with mock.patch.object(self.docs.batch_translator, "translate_segments", slow):
            job = self.docs.start_job(_pdf(), filename="a.pdf")
            async for _, name, _data in self.docs.watch_job(job):
                if name == "page":
                    break
            self.assertEqual((job.pages_done, job.status), (1, "translating"))
            png = self.docs.render_job_pdf_page(job.job_id, "translated", 1)
            self.assertTrue(png.startswith(b"\x89PNG"))
            with self.assertRaises(ValueError):
                self.docs.render_job_pdf_page(job.job_id, "translated", 2)
            gate.set()
            await asyncio.wait_for(job.task, 30)
        self.assertEqual(job.page_pdfs, {})
        self.assertTrue(self.docs.render_job_pdf_page(job.job_id, "translated", 2))

    async def test_private_data_on_the_last_page_locks_the_first_page(self) -> None:
        texts = (*PAGES[:2], "Contact the author at someone@example.com for the raw data.")
        job = self.docs.start_job(_pdf(texts), filename="a.pdf")
        await asyncio.wait_for(job.task, 30)
        self.assertEqual((job.status, job.privacy_level), ("completed", "private"))
        providers = self.service.router.providers.values()
        self.assertEqual([p.calls for p in providers if not p.is_internal], [[]])
        self.assertTrue(any(p.calls for p in providers if p.is_internal))

    async def test_reconnecting_viewer_gets_only_what_is_missing(self) -> None:
        job = self.docs.start_job(_pdf(), filename="a.pdf")
        await asyncio.wait_for(job.task, 30)
        first_page = [name for name, _ in job.events].index("page") + 1
        events = await self._collect(job, after=first_page)
        self.assertEqual([d["page_number"] for n, d, _ in events if n == "page"], [2, 3])

    async def test_finished_pages_stay_viewable_after_a_failure(self) -> None:
        translate = self.docs.batch_translator.translate_segments

        async def broken(segments, **kwargs):
            if "second" in " ".join(segments):
                raise RuntimeError("model offline")
            return await translate(segments, **kwargs)

        with mock.patch.object(self.docs.batch_translator, "translate_segments", broken):
            job = self.docs.start_job(_pdf(), filename="a.pdf")
            events = await asyncio.wait_for(self._collect(job), 30)
        self.assertEqual((events[-1][0], job.status, job.pages_done), ("status", "failed", 1))
        self.assertTrue(self.docs.render_job_pdf_page(job.job_id, "original", 1))
        self.assertTrue(self.docs.render_job_pdf_page(job.job_id, "translated", 1))

    async def test_cancel_ends_the_stream_and_drops_the_content(self) -> None:
        job = self.docs.start_job(_pdf(), filename="a.pdf")
        async for _, name, _data in self.docs.watch_job(job):
            if name == "layout":
                self.docs.cancel_job(job.job_id)
        self.assertEqual((job.status, job.events, job.page_pdfs), ("cancelled", [], {}))

    async def test_word_file_arrives_in_parts(self) -> None:
        job = self.docs.start_job(_word(20), filename="a.docx")
        events = await asyncio.wait_for(self._collect(job), 30)
        parts = [d["items"] for n, d, _ in events if n == "segments"]
        self.assertGreater(len(parts), 2)
        self.assertEqual([i["index"] for part in parts for i in part], list(range(1, 21)))
        layout = next(d for n, d, _ in events if n == "layout")["docx_layout"]
        self.assertEqual(layout[0]["source_html"], layout[0]["translated_html"])
        self.assertEqual(parts[0][0]["html"], job.docx_layout[0]["translated_html"])


class TestSegmentsAppearInGroupsOfFive(unittest.IsolatedAsyncioTestCase):
    """Model dừng lại trước câu trả lời thứ hai, nên chỉ năm đoạn đầu đã sẵn sàng."""

    def setUp(self) -> None:
        self.service, self.providers, _ = _build_service()
        self.service.settings.paddle_layout.enabled = False
        self.docs = DocumentTranslationService(self.service)
        self.gate = asyncio.Event()
        self.asked: list[list[str]] = []

    def _stream(self, provider, *, fail_after_first: bool = False, cut: bool = False) -> None:
        async def translate_stream(request):
            ids = re.findall(r'<seg id="(\d+)">', request.text)
            self.asked.append(ids)
            if len(self.asked) > 1 and not cut:
                await self.gate.wait()
                if fail_after_first:
                    raise ProviderError("offline", provider_name=provider.name)
            for seg in ids:
                for piece in (f'<seg id="{seg}">Đoạn văn', f" số {seg} đã được dịch xong.</s", "eg>"):
                    yield StreamDelta(text=piece)
                if cut:
                    raise ProviderError("cut off", provider_name=provider.name)
            yield StreamDelta(text="", input_tokens=7, output_tokens=9, done=True, model_name="m2")

        provider.translate_stream = translate_stream

    @staticmethod
    def _sentences(count: int) -> list[str]:
        return [f"Paragraph {'ABCDEFGHIJKL'[n]} explains the experiment." for n in range(count)]

    def _word_file(self, count: int) -> bytes:
        document = docx.Document()
        for text in self._sentences(count):
            document.add_paragraph(text)
        out = io.BytesIO()
        document.save(out)
        return out.getvalue()

    def _pdf_file(self, count: int) -> bytes:
        doc = pymupdf.open()
        page = doc.new_page()
        for n, text in enumerate(self._sentences(count)):
            page.insert_text((72, 60 + 60 * n), text, fontsize=11)
        return doc.tobytes()

    @staticmethod
    def _shown(job, name: str) -> list[dict]:
        return [item for n, data in job.events if n == name for item in data["items"]]

    async def _until_second_request(self) -> None:
        async with asyncio.timeout(20):
            while len(self.asked) < 2:
                await asyncio.sleep(0.01)

    async def test_word(self) -> None:
        self._stream(self.providers["public_llm"])
        job = self.docs.start_job(self._word_file(12), filename="a.docx")
        await self._until_second_request()
        self.assertEqual([i["index"] for i in self._shown(job, "segments")], [1, 2, 3, 4, 5])
        self.gate.set()
        await asyncio.wait_for(job.task, 20)
        self.assertEqual([len(ids) for ids in self.asked], [5, 5, 2])
        self.assertEqual((job.status, job.model_used), ("completed", "m2"))
        shown = self._shown(job, "segments")
        self.assertEqual([i["index"] for i in shown], list(range(1, 13)))
        self.assertEqual([i["html"] for i in shown], [p["translated_html"] for p in job.docx_layout])

    async def test_pdf_goes_from_top_to_bottom(self) -> None:
        self._stream(self.providers["public_llm"])
        job = self.docs.start_job(self._pdf_file(12), filename="a.pdf")
        await self._until_second_request()
        self.assertEqual((job.pages_done, len(self._shown(job, "blocks"))), (0, 5))
        self.gate.set()
        await asyncio.wait_for(job.task, 20)
        tops = [b["rect"][1] for b in self._shown(job, "blocks")]
        self.assertEqual((len(tops), tops), (12, sorted(tops)))
        self.assertEqual(job.events[-1][0], "page")

    async def test_single_segment_model(self) -> None:
        provider = self.providers["internal_llm"]
        provider.model_name = "translategemma:4b"
        running, most = 0, 0
        translate = provider.translate

        async def slow(request):
            nonlocal running, most
            running, most = running + 1, max(most, running + 1)
            await asyncio.sleep(0.01)
            running -= 1
            if "Paragraph F" in request.text:
                self.at_sixth = len(self._shown(job, "segments"))
            return await translate(request)

        provider.translate = slow
        job = self.docs.start_job(
            self._word_file(7),
            filename="a.docx",
            options=TranslationOptions(mode="internal"),
        )
        await asyncio.wait_for(job.task, 20)
        self.assertEqual((job.status, self.at_sixth), ("completed", 5))
        self.assertGreater(most, 1)

    async def test_cut_answer_falls_back_without_showing_a_part_of_it(self) -> None:
        self._stream(self.providers["public_llm"], cut=True)
        job = self.docs.start_job(self._word_file(3), filename="a.docx")
        await asyncio.wait_for(job.task, 20)
        self.assertEqual((job.status, job.fallback_triggered), ("completed", True))
        shown = self._shown(job, "segments")
        self.assertEqual([i["index"] for i in shown], [1, 2, 3])
        self.assertNotIn("Đoạn văn", str(shown))

    async def test_shown_blocks_stay_viewable_after_a_failure(self) -> None:
        self.gate.set()
        self._stream(self.providers["public_llm"], fail_after_first=True)
        self._stream(self.providers["internal_llm"], fail_after_first=True)
        job = self.docs.start_job(self._pdf_file(7), filename="a.pdf")
        await asyncio.wait_for(job.task, 20)
        self.assertEqual((job.status, job.pages_done), ("failed", 0))
        self.assertEqual(len(self._shown(job, "blocks")), 5)
        self.assertTrue(self.docs.render_job_pdf_page(job.job_id, "original", 1))


class TestDocumentEventsRoute(unittest.TestCase):
    def test_event_stream_format(self) -> None:
        from fastapi.testclient import TestClient

        from app.core.config import Settings
        from app.main import create_app

        settings = Settings()
        settings.internal_llm.backend = settings.public_llm.backend = "mock"
        settings.cache.redis_url = ""
        settings.paddle_layout.enabled = False
        with TestClient(create_app(settings)) as client:
            job = client.post("/v1/translate/document", files={"file": ("a.pdf", _pdf())}).json()
            res = client.get(f"/v1/translate/document/{job['job_id']}/events")
            self.assertTrue(res.headers["content-type"].startswith("text/event-stream"))
            blocks = [b.split("\n") for b in res.text.strip().split("\n\n")]
            names = [b[1] for b in blocks if b[0].startswith("id:")]
            self.assertEqual(names.count("event: page"), 3)
            self.assertEqual(json.loads(blocks[-1][2][6:])["status"], "completed")
            missing = client.get("/v1/translate/document/nope/events")
            self.assertEqual(missing.status_code, 404)


if __name__ == "__main__":
    unittest.main()
