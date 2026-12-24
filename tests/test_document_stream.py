"""Finished pages reach the viewer one by one, before the whole document is translated."""

from __future__ import annotations

import asyncio
import io
import json
import unittest
from unittest import mock

import docx
import pymupdf

from app.documents.service import DocumentTranslationService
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
        # What was streamed is what the finished document contains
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
        events = await self._collect(job, after=2)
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
