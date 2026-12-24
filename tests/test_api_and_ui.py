"""Integration tests for 2-mode FastAPI routes, Web UI assets, and think-tag filter."""

from __future__ import annotations

import unittest

from app.providers.openai_compat import _ThinkTagFilter

try:
    from fastapi.testclient import TestClient

    from app.core.config import Settings
    from app.main import create_app

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


class TestThinkTagFilter(unittest.TestCase):
    def test_filters_streaming_think_block_across_chunks(self) -> None:
        flt = _ThinkTagFilter()
        chunks = ["<thi", "nk>internal reasoning...", "</th", "ink>\nXin chào ", "bạn!"]
        out = "".join(flt.feed(c) for c in chunks) + flt.flush()
        self.assertEqual(out, "Xin chào bạn!")


@unittest.skipUnless(HAS_FASTAPI, "fastapi is not installed in this Python interpreter")
class TestAPIAndWebUI(unittest.TestCase):
    def setUp(self) -> None:
        settings = Settings()
        settings.internal_llm.backend = "mock"
        settings.public_llm.backend = "mock"
        settings.cache.redis_url = ""
        self.app = create_app(settings)

    def test_serves_web_ui_and_static_assets(self) -> None:
        with TestClient(self.app) as client:
            res_html = client.get("/")
            self.assertEqual(res_html.status_code, 200)
            self.assertIn("text/html", res_html.headers["content-type"])
            self.assertIn("internalModeCheck", res_html.text)
            self.assertIn("internalModelSelect", res_html.text)
            self.assertIn("translategemma:12b", res_html.text)
            self.assertIn("qwen3:14b", res_html.text)
            self.assertIn("targetLangSelect", res_html.text)
            self.assertIn("swapLangBtn", res_html.text)
            self.assertIn("tabDocBtn", res_html.text)
            self.assertIn("docDropzone", res_html.text)
            self.assertIn("docCompareView", res_html.text)
            self.assertIn("cmpVisualPanes", res_html.text)
            self.assertIn("docDownloadLink", res_html.text)
            self.assertNotIn("cmpSegmentView", res_html.text)
            self.assertNotIn("cmpModeSegBtn", res_html.text)
            self.assertNotIn("syncScrollCheck", res_html.text)
            self.assertNotIn("cmpRetranslateBtn", res_html.text)
            self.assertNotIn("API Docs", res_html.text)
            self.assertNotIn("providersModal", res_html.text)
            self.assertNotIn("samples-bar", res_html.text)

            res_css = client.get("/static/styles.css")
            self.assertEqual(res_css.status_code, 200)
            self.assertIn(".compare-panes", res_css.text)
            self.assertIn("table-layout: fixed", res_css.text)

            res_js = client.get("/static/app.js")
            self.assertEqual(res_js.status_code, 200)
            self.assertIn("/v1/translate/stream", res_js.text)
            self.assertIn("rowspan=", res_js.text)
            self.assertIn("<colgroup>", res_js.text)
            self.assertNotIn("syncScrollCheck", res_js.text)
            self.assertNotIn("cmpSegmentView", res_js.text)
            self.assertNotIn("cmpRetranslateBtn", res_js.text)
            self.assertNotIn("autoLink.click()", res_js.text)

    def test_health_providers_translate_and_stream_endpoints(self) -> None:
        with TestClient(self.app) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ok")
            self.assertEqual(health.json()["providers_available"], 2)

            providers = client.get("/v1/providers")
            self.assertEqual(providers.status_code, 200)
            prov_list = providers.json()
            names = {p["name"] for p in prov_list}
            self.assertEqual(names, {"internal_llm", "public_llm"})
            internal_entry = next(p for p in prov_list if p["name"] == "internal_llm")
            self.assertIn("translategemma:12b", internal_entry["available_models"])
            self.assertIn("qwen3:14b", internal_entry["available_models"])

            # Public mode -> public_llm
            tr_pub = client.post(
                "/v1/translate",
                json={"text": "Good morning team!", "source_lang": "auto", "mode": "public"},
            )
            self.assertEqual(tr_pub.status_code, 200)
            self.assertEqual(tr_pub.json()["provider_used"], "public_llm")

            # Internal mode -> internal_llm
            tr_int = client.post(
                "/v1/translate",
                json={"text": "Internal report", "source_lang": "auto", "mode": "internal"},
            )
            self.assertEqual(tr_int.status_code, 200)
            self.assertEqual(tr_int.json()["provider_used"], "internal_llm")
            self.assertEqual(tr_int.json()["privacy_level"], "private")

            # Reverse translation: Vietnamese -> Japanese / English / Korean / Chinese
            for target in ("en", "ja", "ko", "zh-CN", "zh-TW"):
                tr_rev = client.post(
                    "/v1/translate",
                    json={
                        "text": "Xin chào, hôm nay chúng ta triển khai hệ thống nhé.",
                        "source_lang": "auto",
                        "target_lang": target,
                        "mode": "public",
                    },
                )
                self.assertEqual(tr_rev.status_code, 200)
                body = tr_rev.json()
                self.assertEqual(body["detected_lang"], "vi")
                self.assertEqual(body["target_lang"], target)

            with client.stream(
                "POST",
                "/v1/translate/stream",
                json={"text": "お疲れ様でした。", "source_lang": "auto", "mode": "public"},
            ) as stream_res:
                self.assertEqual(stream_res.status_code, 200)
                text = "".join(stream_res.iter_text())
                self.assertIn("event: meta", text)
                self.assertIn("event: delta", text)
                self.assertIn("event: done", text)


if __name__ == "__main__":
    unittest.main()
