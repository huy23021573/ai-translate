"""Tests for source language detection including zh-CN vs zh-TW."""

from __future__ import annotations

import unittest

from app.pipeline.lang_detect import detect_language, detect_language_with_mismatch


class TestLangDetect(unittest.TestCase):
    def test_english(self) -> None:
        self.assertEqual(detect_language("Please review this pull request."), "en")
        # Single French loanword accent inside English must NOT be misclassified as Vietnamese
        self.assertEqual(detect_language("Let's meet at the café tomorrow morning."), "en")

    def test_vietnamese(self) -> None:
        self.assertEqual(detect_language("Xin chào cả nhóm, hôm nay chúng ta họp lúc 10 giờ nhé."), "vi")
        self.assertEqual(detect_language("Cảm ơn bạn rất nhiều!"), "vi")

    def test_korean(self) -> None:
        self.assertEqual(detect_language("안녕하세요, 오늘 회의 자료입니다."), "ko")

    def test_japanese(self) -> None:
        self.assertEqual(detect_language("お疲れ様でした。明日の会議よろしくお願いします。"), "ja")

    def test_chinese_simplified(self) -> None:
        self.assertEqual(detect_language("这是一个用于测试系统部署的文档。"), "zh-CN")

    def test_chinese_traditional(self) -> None:
        self.assertEqual(detect_language("這是一個用於測試系統開發與資料庫優化的文件。"), "zh-TW")

    def test_explicit_source_lang_overrides(self) -> None:
        self.assertEqual(detect_language("Hello", source_lang="ja"), "ja")
        self.assertEqual(detect_language("你好", source_lang="zh-TW"), "zh-TW")

    def test_ignores_code_blocks_and_urls(self) -> None:
        text = "Check this:\n```python\nprint('hello world')\n```\nhttps://example.com\nお疲れ様でした"
        self.assertEqual(detect_language(text), "ja")

    def test_mismatch_detection_when_user_picks_wrong_language(self) -> None:
        effective, actual, mismatch = detect_language_with_mismatch(
            "お疲れ様でした。明日の会議よろしくお願いします。", source_lang="zh-CN"
        )
        self.assertEqual(effective, "zh-CN")
        self.assertEqual(actual, "ja")
        self.assertTrue(mismatch)

    def test_no_mismatch_in_auto_mode_or_neutral_chinese(self) -> None:
        _, actual_auto, mismatch_auto = detect_language_with_mismatch(
            "お疲れ様でした。", source_lang="auto"
        )
        self.assertEqual(actual_auto, "ja")
        self.assertFalse(mismatch_auto)

        # Neutral Chinese characters with no Simplified/Traditional exclusive chars
        effective_tw, actual_tw, mismatch_tw = detect_language_with_mismatch(
            "你好，我是小明。", source_lang="zh-TW"
        )
        self.assertEqual(effective_tw, "zh-TW")
        self.assertEqual(actual_tw, "zh-TW")
        self.assertFalse(mismatch_tw)


if __name__ == "__main__":
    unittest.main()
