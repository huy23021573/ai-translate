"""Test văn phong học thuật (bài báo khoa học sang tiếng Việt)."""

from __future__ import annotations

import unittest

import pymupdf

from app.documents.batch_translator import BatchSegmentTranslator
from app.documents.options import TranslationOptions
from app.documents.pdf_slots import _PdfTextSlot
from app.documents.pdf_translator import _plan_reading_order, _split_by_lengths
from app.models.schemas import TranslateRequest
from app.pipeline.academic import (
    capitalize_heading,
    find_cjk_reference_titles,
    gloss_first_grounding,
    is_english_label,
    missing_numbers,
    reference_flags,
    resolve_document_tone,
    split_reference_sections,
    vietnamese_number_style,
)
from app.pipeline.postprocess import find_leaked_cjk_segments
from app.prompts.translation_prompt import build_system_prompt
from app.providers.base import ProviderResult
from tests.test_documents import _SEG_RE
from tests.test_pipeline import _build_service

REFS = "[1] Takuto Asakura. MioGatto: A Tool. EMNLP, 2021.\n[2] 朝倉卓人, 宮尾祐介. 数式の自動解析. 言語処理学会, 2020."


def _slot(page, x0, y0, x1, y1, text, size=10.0, bold=False):
    r = pymupdf.Rect(x0, y0, x1, y1)
    return _PdfTextSlot(page, r, r, text, size, bold, False, "serif", "#000000", "left")


class TestAcademicRules(unittest.TestCase):
    def test_prompt_only_changes_for_academic_vietnamese(self) -> None:
        self.assertIn("[cần kiểm tra]", build_system_prompt(source_lang="ja", tone="academic"))
        self.assertNotIn("BÀI BÁO KHOA HỌC", build_system_prompt(source_lang="ja"))
        self.assertNotIn(
            "BÀI BÁO KHOA HỌC",
            build_system_prompt(source_lang="vi", target_lang="en", tone="academic"),
        )

    def test_numbers(self) -> None:
        self.assertEqual(missing_numbers("12,352件 89.5% 表2", "12.352 mục, 89,5%, Bảng 2"), [])
        self.assertEqual(missing_numbers("κ = 0.93, 3万, 2つ", "κ = 0,39, 30.000, hai"), ["0.93"])

    def test_vietnamese_number_style(self) -> None:
        self.assertEqual(
            vietnamese_number_style("Có 12,352 mục, đạt 89.5% và κ là 0.93 với GPT-3.5 ở mục 4.2."),
            "Có 12.352 mục, đạt 89,5% và κ là 0,93 với GPT-3.5 ở mục 4.2.",
        )
        self.assertEqual(vietnamese_number_style("Tỷ lệ 89.5%"), "Tỷ lệ 89.5%")

    def test_labels_and_headings(self) -> None:
        self.assertTrue(is_english_label("A Logic of Expertise"))
        self.assertTrue(is_english_label("Jian Guan et al."))
        self.assertFalse(is_english_label("This work is licensed by the author."))
        self.assertEqual(capitalize_heading("一致率", "độ đồng thuận"), "Độ đồng thuận")
        self.assertEqual(capitalize_heading("ンの中で起こっている。", "trong đó"), "trong đó")

    def test_paper_is_recognised_only_without_a_chosen_tone(self) -> None:
        paper = ["概要", "手法 [1] と [2] と [3] を比較した。", "参考文献", "[1] arXiv"]
        self.assertEqual(resolve_document_tone(None, "vi", paper), "academic")
        self.assertEqual(resolve_document_tone("Thân mật", "vi", paper), "Thân mật")
        self.assertIsNone(resolve_document_tone(None, "en", paper))
        self.assertIsNone(resolve_document_tone(None, "vi", ["Quarterly report", "References"]))

    def test_references(self) -> None:
        text = f"本文です。\n参考文献\n{REFS}\n付録 A\n補足です。"
        parts = split_reference_sections(text)
        self.assertEqual([flag for flag, _ in parts], [False, True, False])
        self.assertEqual("".join(p for _, p in parts), text)
        self.assertEqual(find_cjk_reference_titles(REFS), ["数式の自動解析"])
        self.assertEqual(
            reference_flags(["The references are listed.", "References", "[1] A."]),
            [False, False, True],
        )

    def test_grounding_glossed_once(self) -> None:
        out = gloss_first_grounding(["Math Grounding", "Tác vụ grounding là", "grounding được"])
        self.assertEqual(out, ["Math Grounding", "Tác vụ grounding (gắn nghĩa) là", "grounding được"])

    def test_kept_name_is_not_a_leak(self) -> None:
        self.assertEqual(find_leaked_cjk_segments("朝倉 卓人 [cần kiểm tra] và cộng sự"), [])
        self.assertEqual(find_leaked_cjk_segments("Từ 数式 còn sót"), ["数式"])


class TestReadingOrder(unittest.TestCase):
    def test_sentence_broken_across_columns_and_pages(self) -> None:
        long = "本研究では数式グラウンディングの自動化に向けたデータセットを構築し、その過程で得られた知見を報告するとともに"
        slots = [
            _slot(0, 50, 40, 550, 60, "論文タイトル", 16),
            _slot(0, 50, 100, 290, 400, long),
            _slot(0, 310, 100, 550, 400, "今後の課題について述べる。続いて次の段落では実験の設定と評価の手順を詳しく説明し、その結果"),
            _slot(0, 50, 420, 290, 440, "1) 脚注です", 7),
            _slot(1, 50, 50, 290, 200, "を示すことができた。"),
            _slot(1, 310, 50, 550, 200, "2 実験"),
        ]
        self.assertEqual(_plan_reading_order(slots, [600.0, 600.0]), [[0], [1, 2, 4], [3], [5]])

    def test_finished_sentence_is_not_joined(self) -> None:
        done = "本研究では数式グラウンディングの自動化に向けたデータセットを構築した。" * 2
        slots = [_slot(0, 50, 100, 290, 400, done), _slot(0, 310, 100, 550, 400, done)]
        self.assertEqual(_plan_reading_order(slots, [600.0]), [[0], [1]])

    def test_split_keeps_every_word(self) -> None:
        text = "một hai ba bốn năm sáu bảy tám"
        parts = _split_by_lengths(text, [30, 10, 10])
        self.assertEqual(len(parts), 3)
        self.assertEqual(" ".join(parts), text)


class TestAcademicPipeline(unittest.IsolatedAsyncioTestCase):
    def _service(self):
        service, providers, _ = _build_service()
        provider = providers["public_llm"]

        async def translate(request):
            provider.calls.append(request)
            segs = _SEG_RE.findall(request.text)
            text = "\n".join(f'<seg id="{i}">Đây là grounding số {i}</seg>' for i, _ in segs)
            return ProviderResult(
                translated_text=text or "Phân tích công thức được", provider_name="public_llm",
                model_name="fake",
            )

        provider.translate = translate
        return service, provider, providers

    async def test_document_keeps_references_and_glosses_once(self) -> None:
        service, provider, _ = self._service()
        segments = ["グラウンディングを行う。", "グラウンディングを評価する。", "参考文献", *REFS.split("\n")]
        out, _ = await BatchSegmentTranslator(service).translate_segments(
            segments,
            options=TranslationOptions(tone="academic"),
        )
        self.assertEqual("\n".join(out).count("(gắn nghĩa)"), 1)
        self.assertEqual(out[3], segments[3])
        self.assertIn("数式の自動解析 [Phân tích công thức được]", out[4])
        self.assertIn("朝倉卓人, 宮尾祐介", out[4])

    async def test_private_reference_titles_never_reach_public(self) -> None:
        service, provider, providers = self._service()
        await service.translate(
            TranslateRequest(text=f"本文です。\n参考文献\n{REFS}", tone="academic", mode="internal")
        )
        self.assertEqual(provider.calls, [])
        self.assertGreater(len(providers["internal_llm"].calls), 1)

    async def test_lost_number_is_reported(self) -> None:
        service, _, _ = self._service()
        resp = await service.translate(TranslateRequest(text="一致率は89.5%であった。", tone="academic"))
        self.assertIn("number_mismatch:89.5", resp.format_warnings)


if __name__ == "__main__":
    unittest.main()


def test_citation_cut_short_by_the_model_is_restored() -> None:
    from app.pipeline.academic import missing_numbers, restore_citations

    source = "この部分を定式化してきた [3, 4]．このタスクは"
    broken = "Chúng tôi đã hình thức hóa phần này [3, Nhiệm vụ này"
    assert missing_numbers(source, broken) == ["[3, 4]"]
    fixed = restore_citations(source, broken)
    assert fixed == "Chúng tôi đã hình thức hóa phần này [3, 4]. Nhiệm vụ này"
    assert missing_numbers(source, fixed) == []
    assert restore_citations(source, fixed) == fixed


def test_earlier_translations_sharing_terms_are_shown_to_the_model() -> None:
    from app.documents.batch_translator import similar_translations

    earlier = [
        ("対訳コーパスを用いて翻訳モデルを訓練する", "Huấn luyện mô hình dịch bằng ngữ liệu song ngữ"),
        ("本研究の貢献は以下の通りである。", "Đóng góp của nghiên cứu như sau."),
    ]
    shown = similar_translations("対訳コーパスの翻訳モデル", earlier)
    assert "ngữ liệu song ngữ" in shown and "Đóng góp" not in shown
    assert similar_translations("Completely different words", earlier) == ""


def test_long_paragraph_is_offered_sentence_by_sentence() -> None:
    from app.documents.batch_translator import similar_translations

    source = "The annotation guidelines were written by experts. " + "Weather conditions stayed mild throughout. " * 6
    translated = "Hướng dẫn chú thích do chuyên gia viết. " + "Thời tiết ôn hòa suốt thời gian đó. " * 6
    shown = similar_translations("annotation guidelines", [(source.strip(), translated.strip())])
    assert shown == "The annotation guidelines were written by experts.\n=> Hướng dẫn chú thích do chuyên gia viết."


def test_glossary_terms_are_repeated_next_to_the_batch(monkeypatch) -> None:
    import asyncio
    from types import SimpleNamespace

    from app.documents import batch_translator

    seen = []

    class Provider:
        supports_streaming = False

        async def translate(self, request):
            seen.append(request.retry_note)
            return SimpleNamespace(
                translated_text="", provider_name="p", model_name="m", input_tokens=1, output_tokens=1
            )

    class Attempts:
        def __init__(self, router, decision) -> None: ...

        async def call(self, send):
            return SimpleNamespace(result=await send(Provider()), fallback_triggered=False)

    monkeypatch.setattr(batch_translator, "ProviderAttempts", Attempts)
    translator = batch_translator.BatchSegmentTranslator(SimpleNamespace(router=None))
    asyncio.run(
        translator._call_batch_provider(
            batch=[(0, "特許")], decision=SimpleNamespace(is_private=True), source_lang="ja",
            target_lang="vi", tone="", glossary_section="", strict_terms={"特許": "bằng sáng chế"},
        )
    )
    assert '"特許" là "bằng sáng chế"' in seen[0]
