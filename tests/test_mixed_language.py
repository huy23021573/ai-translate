"""Test văn bản nhiều thứ tiếng: mỗi phần phải được dịch từ đúng ngôn ngữ của nó."""

from __future__ import annotations

import unittest

from app.documents.batch_translator import BatchSegmentTranslator
from app.documents.options import TranslationOptions
from app.models.schemas import TranslateRequest
from app.pipeline.chunker import smart_chunk_text
from app.pipeline.lang_detect import resolve_segment_language, resolve_source_language
from app.pipeline.lang_runs import plan_chunks
from app.pipeline.postprocess import find_untranslated_lines, looks_truncated
from app.providers.base import ProviderResult
from tests.test_documents import _SEG_RE
from tests.test_pipeline import _build_service

MIXED = (
    "Hello team, please check the report.\n"
    "明日の会議は十時に始まります。\n"
    "오늘 회의 자료를 확인해 주세요.\n\n"
    "Xin chào cả nhóm, hôm nay chúng ta họp."
)


def _plan(text: str, dominant: str = "en", target: str = "vi"):
    return plan_chunks(
        text, dominant=dominant, target_lang=target,
        max_chars=2000, max_chars_cjk=250, context_sentences=3,
    )


class TestSegmentLanguage(unittest.TestCase):
    def test_stray_cjk_word_does_not_change_main_language(self) -> None:
        text = "This long English report mentions the Korean word 배포 only once in passing."
        self.assertEqual(resolve_source_language(text)[0], "en")

    def test_kanji_only_heading_follows_document(self) -> None:
        self.assertEqual(resolve_segment_language("部署", "ja"), "ja")
        self.assertEqual(resolve_segment_language("国会", "ja"), "ja")
        self.assertEqual(resolve_segment_language("部署", "zh-CN"), "zh-CN")
        self.assertEqual(resolve_segment_language("这个系统", "ja"), "zh-CN")

    def test_wrong_explicit_choice_is_only_a_hint(self) -> None:
        self.assertEqual(
            resolve_source_language("お疲れ様でした。明日もよろしく。", "zh-CN"), ("ja", "ja", True)
        )
        self.assertEqual(resolve_source_language("Kinh doanh", "vi"), ("vi", "vi", False))


class TestChunkPlan(unittest.TestCase):
    def test_runs_and_original_line_breaks(self) -> None:
        chunks = _plan(MIXED)
        self.assertEqual([c.lang for c in chunks], ["en", "ja", "ko", "vi"])
        self.assertEqual([c.is_passthrough for c in chunks], [False, False, False, True])
        self.assertEqual("".join(c.separator + c.text for c in chunks), MIXED)

    def test_sentences_on_one_line(self) -> None:
        chunks = _plan("Please check the report. 明日の会議は十時です。 Thank you for your help.")
        self.assertEqual([c.lang for c in chunks], ["en", "ja", "en"])

    def test_french_is_not_kept_as_vietnamese(self) -> None:
        chunks = _plan("Please read this note.\nChâteau et forêt.")
        self.assertFalse(any(c.is_passthrough for c in chunks))

    def test_long_text_split_keeps_single_line_breaks(self) -> None:
        text = "\n".join(f"Line number {i} of the report." for i in range(12))
        chunks = smart_chunk_text(text, max_chars=100)
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(c.separator + c.text for c in chunks), text)

    def test_prose_between_two_code_blocks_is_translated(self) -> None:
        chunk = smart_chunk_text("```\na\n```\nRead this text.\n```\nb\n```")[0]
        self.assertFalse(chunk.is_code_only)


class TestFidelityChecks(unittest.TestCase):
    def test_untranslated_lines(self) -> None:
        src = "Please send me the report.\nDocker, Redis, GitHub, FastAPI, Kubernetes"
        self.assertEqual(find_untranslated_lines(src, src), ["Please send me the report."])

    def test_title_case_sentence_is_not_mistaken_for_a_name(self) -> None:
        for title in ("Attention Is All You Need", "Learning to Rank with Neural Networks"):
            self.assertEqual(find_untranslated_lines(title, title), [title])
        for name in ("Bank of New York Mellon", "Center for Research on Language", "Ting Sun, Cheng Cui"):
            self.assertEqual(find_untranslated_lines(name, name), [])

    def test_truncated(self) -> None:
        self.assertTrue(looks_truncated("word " * 60, "từ", target_lang="vi"))
        self.assertFalse(looks_truncated("word " * 60, "từ " * 60, target_lang="vi"))


class TestMixedPipeline(unittest.IsolatedAsyncioTestCase):
    async def test_translate_and_stream_use_each_language(self) -> None:
        for streaming in (False, True):
            service, providers, _ = _build_service()
            req = TranslateRequest(text=MIXED, source_lang="auto", mode="public")
            if streaming:
                out = "".join([e async for e in service.translate_stream(req)])
            else:
                out = (await service.translate(req)).translated_text
            # Model giả lập lặp lại chữ gốc nên cũng kích hoạt bước sửa chữ sót; chỉ đếm các lần gọi chính
            calls = [c for c in providers["public_llm"].calls if "cjk_retry" not in c.metadata]
            self.assertEqual([c.source_lang for c in calls], ["en", "ja", "ko"])
            self.assertIn("Xin chào cả nhóm", out)

    async def test_untranslated_output_is_retried_and_not_cached(self) -> None:
        for fixed, expected_calls in ((True, 2), (False, 4)):
            service, providers, _ = _build_service()
            provider = providers["public_llm"]

            async def translate(request, provider=provider, fixed=fixed):
                provider.calls.append(request)
                good = fixed and request.retry_note
                return ProviderResult(
                    translated_text="Vui lòng gửi báo cáo cho tôi." if good else request.text,
                    provider_name=provider.name, model_name="fake",
                )

            provider.translate = translate
            req = TranslateRequest(text="Please send me the report today.", mode="public")
            first = await service.translate(req)
            second = await service.translate(req)
            self.assertEqual(second.cache_hit, fixed)
            self.assertEqual("untranslated_or_missing_text" in first.format_warnings, not fixed)
            self.assertEqual(len(provider.calls), expected_calls)

    async def test_document_segments_use_each_language(self) -> None:
        service, providers, _ = _build_service()
        provider = providers["public_llm"]

        async def translate(request):
            provider.calls.append(request)
            segs = _SEG_RE.findall(request.text)
            text = "\n".join(f'<seg id="{i}">bản dịch {i}</seg>' for i, _ in segs)
            return ProviderResult(
                translated_text=text or "bản dịch", provider_name=provider.name, model_name="fake"
            )

        provider.translate = translate
        segments = [
            "Please check the report.", "明日の会議は十時です。", "Thank you for your help.",
            "会議の資料を確認します。", "Cảm ơn bạn rất nhiều!",
        ]
        out, _ = await BatchSegmentTranslator(service).translate_segments(
            segments,
            options=TranslationOptions(mode="public"),
        )
        self.assertEqual([c.source_lang for c in provider.calls], ["en", "ja"])
        self.assertTrue(all(c.text.startswith("<seg") for c in provider.calls))
        self.assertEqual(out[4], segments[4])
        self.assertEqual(out[1], "bản dịch 1")


if __name__ == "__main__":
    unittest.main()


def test_retry_note_names_the_untranslated_title():
    from app.pipeline.postprocess import build_fidelity_retry_note

    note = build_fidelity_retry_note("vi", [], ["Attention Is All You Need"])
    assert '"Attention Is All You Need"' in note
    assert "tiêu đề" not in build_fidelity_retry_note("vi")
