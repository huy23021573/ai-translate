"""Tests for format preservation, smart chunking, and sliding context window."""

from __future__ import annotations

import unittest

from app.pipeline.chunker import (
    extract_tail_sentences,
    mask_protected_tokens,
    smart_chunk_text,
    unmask_protected_tokens,
)


class TestChunker(unittest.TestCase):
    def test_mask_and_unmask_roundtrip(self) -> None:
        source = (
            "Hello {{user_name}}, visit https://example.com/docs and check "
            "<b>`deployment.yaml`</b>.\n```python\nprint('ok')\n```"
        )
        masked = mask_protected_tokens(source)
        self.assertNotIn("{{user_name}}", masked.text)
        self.assertNotIn("https://example.com/docs", masked.text)
        self.assertNotIn("print('ok')", masked.text)
        restored = unmask_protected_tokens(masked.text, masked.placeholders)
        self.assertEqual(restored, source)

    def test_short_text_returns_single_chunk(self) -> None:
        chunks = smart_chunk_text("One short sentence.", max_chars=200)
        self.assertEqual(len(chunks), 1)
        self.assertIsNone(chunks[0].previous_context)

    def test_splits_long_text_with_sliding_context(self) -> None:
        text = (
            "First sentence introduces the system. Second sentence explains security. "
            "Third sentence notes performance goals.\n\n"
            "Fourth sentence begins the second paragraph. Fifth sentence concludes it."
        )
        chunks = smart_chunk_text(text, max_chars=120, context_sentences=2)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertIsNone(chunks[0].previous_context)
        self.assertIsNotNone(chunks[1].previous_context)
        self.assertIn("Third sentence notes performance goals.", chunks[1].previous_context or "")

    def test_preserves_fenced_code_block_intact(self) -> None:
        code_block = "```python\ndef deploy(env):\n    return env == 'prod'\n```"
        text = f"Intro paragraph explaining the script below.\n\n{code_block}\n\nClosing remarks here."
        chunks = smart_chunk_text(text, max_chars=60, context_sentences=2)
        code_chunks = [c for c in chunks if "def deploy(env):" in c.text]
        self.assertEqual(len(code_chunks), 1)
        self.assertIn("```python", code_chunks[0].text)
        self.assertIn("```", code_chunks[0].text[-3:])
        self.assertTrue(code_chunks[0].is_code_only)

    def test_cjk_sentence_tail_extraction(self) -> None:
        text = "第一句话。第二句话！第三句话？第四句话。"
        tail = extract_tail_sentences(text, count=2)
        self.assertEqual(tail, "第三句话？ 第四句话。")


if __name__ == "__main__":
    unittest.main()
