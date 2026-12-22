"""Tests for post-processing preamble removal and format integrity verification."""

from __future__ import annotations

import unittest

from app.pipeline.postprocess import (
    check_format_integrity,
    clean_translation_output,
    find_leaked_cjk_segments,
    find_leaked_source_segments,
)


class TestPostprocess(unittest.TestCase):
    def test_strips_vietnamese_ai_preambles(self) -> None:
        raw = "Dưới đây là bản dịch tiếng Việt: Chào cả nhóm!"
        self.assertEqual(clean_translation_output(raw, source_text="Hi team!"), "Chào cả nhóm!")

        raw2 = "Bản dịch: Xin chào thế giới"
        self.assertEqual(clean_translation_output(raw2, source_text="Hello world"), "Xin chào thế giới")

        raw3 = "Đây là bản dịch:\nChào bạn."
        self.assertEqual(clean_translation_output(raw3, source_text="Hi you."), "Chào bạn.")

    def test_strips_english_preamble_and_wrapper_tags(self) -> None:
        raw = "<translation>Translation: Xin chào</translation>"
        self.assertEqual(clean_translation_output(raw, source_text="Hello"), "Xin chào")

    def test_strips_accidental_outer_code_fence(self) -> None:
        raw = "```markdown\nChào bạn\n```"
        self.assertEqual(clean_translation_output(raw, source_text="Hello"), "Chào bạn")

    def test_keeps_legitimate_code_fence_when_source_has_one(self) -> None:
        src = "```python\nprint('hi')\n```"
        self.assertEqual(clean_translation_output(src, source_text=src), src)

    def test_strips_qwen3_think_block(self) -> None:
        raw = "<think>Let me translate this carefully...</think>\nXin chào thế giới!"
        self.assertEqual(
            clean_translation_output(raw, source_text="Hello world!"),
            "Xin chào thế giới!",
        )

    def test_detects_missing_preserved_fragments(self) -> None:
        src = "Hi {{user}}, check https://example.com and `main`."
        translated_bad = "Chào bạn, kiểm tra nhánh chính."
        warnings = check_format_integrity(src, translated_bad)
        self.assertTrue(any("{{user}}" in w for w in warnings))
        self.assertTrue(any("https://example.com" in w for w in warnings))
        self.assertTrue(any("`main`" in w for w in warnings))

        translated_good = "Chào {{user}}, kiểm tra https://example.com và `main`."
        self.assertEqual(check_format_integrity(src, translated_good), [])

    def test_detects_leaked_cjk_but_ignores_code_and_allowed_terms(self) -> None:
        leaked = "Chúng tôi tìm được một nơi yên tĩnh dưới một棵大树 và ngồi xuống."
        self.assertEqual(find_leaked_cjk_segments(leaked), ["棵大树"])

        clean = "Chúng tôi ngồi dưới một gốc cây lớn và chạy `echo 日本語`."
        self.assertEqual(find_leaked_cjk_segments(clean), [])

        allowed = "Tên thương hiệu 任天堂 được giữ nguyên."
        self.assertEqual(find_leaked_cjk_segments(allowed, allowed_terms=["任天堂"]), [])

    def test_target_aware_leakage_allows_cjk_target_and_catches_leaked_vietnamese(self) -> None:
        # Japanese output MUST NOT be flagged as CJK leakage
        ja_out = "お疲れ様でした。明日の会議よろしくお願いいたします。"
        self.assertEqual(
            find_leaked_source_segments(ja_out, source_lang="vi", target_lang="ja"),
            [],
        )

        # Leaked Vietnamese words in English/Japanese output ARE caught
        en_leaked = "Please check the triển khai pipeline before tomorrow."
        self.assertEqual(
            find_leaked_source_segments(en_leaked, source_lang="vi", target_lang="en"),
            ["triển"],
        )

        ja_leaked = "明日の cuộc họp よろしくお願いします。"
        self.assertEqual(
            find_leaked_source_segments(ja_leaked, source_lang="vi", target_lang="ja"),
            ["cuộc", "họp"],
        )


if __name__ == "__main__":
    unittest.main()
