"""Tests for how long a finished document job stays downloadable."""

from __future__ import annotations

import time
import unittest

from app.documents.service import DocumentTranslationJob, DocumentTranslationService
from tests.test_pipeline import _build_service


class TestDocumentJobExpiry(unittest.TestCase):
    def _get(self, *, started_ago: float, finished_ago: float):
        docs = DocumentTranslationService(_build_service()[0], private_job_ttl_seconds=300)
        now = time.monotonic()
        docs._jobs["j"] = DocumentTranslationJob(
            job_id="j", original_filename="a.docx", source_lang_requested="auto",
            target_lang="vi", mode="internal", status="completed", privacy_level="private",
            created_at=now - started_ago, finished_at=now - finished_ago, result_bytes=b"x",
        )
        return docs.get_job("j")

    def test_slow_translation_is_still_downloadable(self) -> None:
        self.assertIsNotNone(self._get(started_ago=900, finished_ago=5))

    def test_private_file_still_expires_after_completion(self) -> None:
        self.assertIsNone(self._get(started_ago=900, finished_ago=301))


if __name__ == "__main__":
    unittest.main()
