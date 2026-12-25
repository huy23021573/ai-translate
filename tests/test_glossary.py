"""Test lọc thuật ngữ, ranh giới từ, khớp chữ CJK và phiên bản bảng thuật ngữ."""

from __future__ import annotations

import unittest

from app.pipeline.glossary import Glossary


class TestGlossary(unittest.TestCase):
    def setUp(self) -> None:
        self.base = Glossary(
            terms={
                "deployment pipeline": "luồng triển khai",
                "main": "nhánh chính",
                "資料庫": "cơ sở dữ liệu",
                "배포": "triển khai",
            },
            do_not_translate=["API", "FastAPI", "Redis"],
            version="base-v1",
        )

    def test_filters_only_present_terms(self) -> None:
        match = self.base.filter_for_text(
            "Please check the Deployment Pipeline and our FastAPI endpoint."
        )
        self.assertEqual(match.terms, {"deployment pipeline": "luồng triển khai"})
        self.assertEqual(match.do_not_translate, ["FastAPI"])
        section = match.format_prompt_section()
        self.assertIn("deployment pipeline", section)
        self.assertIn("FastAPI", section)
        self.assertNotIn("Redis", section)

    def test_word_boundary_prevents_partial_english_match(self) -> None:
        # "main" KHÔNG được khớp bên trong "domain" hay "maintain"
        match = self.base.filter_for_text("We maintain our primary domain name.")
        self.assertNotIn("main", match.terms)
        self.assertFalse(match.has_matches)

    def test_cjk_substring_match(self) -> None:
        match_zh = self.base.filter_for_text("請優化資料庫查詢效能。")
        self.assertEqual(match_zh.terms, {"資料庫": "cơ sở dữ liệu"})

        match_ko = self.base.filter_for_text("오늘배포가완료되었습니다.")
        self.assertEqual(match_ko.terms, {"배포": "triển khai"})

    def test_merge_updates_version_deterministically(self) -> None:
        m1 = self.base.merge(extra_terms={"rate limit": "giới hạn tần suất"})
        m2 = self.base.merge(extra_terms={"rate limit": "giới hạn tần suất"})
        m3 = self.base.merge(extra_terms={"rate limit": "tốc độ giới hạn"})
        self.assertEqual(m1.version, m2.version)
        self.assertNotEqual(m1.version, m3.version)

    def test_loads_default_glossary_yaml(self) -> None:
        g = Glossary.from_file("config/default_glossary.yaml")
        self.assertIn("deployment pipeline", g.terms)
        self.assertIn("main", g.do_not_translate)


if __name__ == "__main__":
    unittest.main()
