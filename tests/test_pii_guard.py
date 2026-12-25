"""Test PIIGuard phát hiện dữ liệu nhạy cảm và khóa bí mật."""

from __future__ import annotations

import unittest

from app.routing.pii_guard import PIIGuard


class TestPIIGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = PIIGuard(enabled=True)

    def test_clean_text_no_pii(self) -> None:
        res = self.guard.scan("Please check the deployment pipeline before tomorrow.")
        self.assertFalse(res.has_pii)
        self.assertEqual(res.pii_types, ())

    def test_detects_email(self) -> None:
        res = self.guard.scan("Contact alice@example.com for details.")
        self.assertTrue(res.has_pii)
        self.assertIn("email", res.pii_types)

    def test_detects_vietnamese_phone(self) -> None:
        res = self.guard.scan("Call me at 0912 345 678 or +84987654321.")
        self.assertTrue(res.has_pii)
        self.assertIn("phone", res.pii_types)

    def test_detects_cccd_with_context_and_standalone(self) -> None:
        res1 = self.guard.scan("Số CCCD: 079201001234 của khách hàng.")
        self.assertTrue(res1.has_pii)
        self.assertIn("national_id", res1.pii_types)

        res2 = self.guard.scan("ID number: 123456789")
        self.assertTrue(res2.has_pii)
        self.assertIn("national_id", res2.pii_types)

    def test_detects_api_keys_and_jwt(self) -> None:
        res_sk = self.guard.scan("Use sk-abcdefghijklmnopqrstuvwxyz123456 in env")
        self.assertIn("api_key_or_secret", res_sk.pii_types)

        res_google = self.guard.scan("AIzaSyD1234567890abcdefghijklmnopqrstuv")
        self.assertIn("api_key_or_secret", res_google.pii_types)

        res_gh = self.guard.scan("token ghp_1234567890abcdefghijklmnopqrstuvwx")
        self.assertIn("api_key_or_secret", res_gh.pii_types)

        res_jwt = self.guard.scan(
            "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcDEF1234567890"
        )
        self.assertIn("api_key_or_secret", res_jwt.pii_types)

    def test_detects_credit_card_with_luhn(self) -> None:
        # Số Visa thử nghiệm hợp lệ theo Luhn
        res_valid = self.guard.scan("Card: 4532-0151-1283-0366")
        self.assertTrue(res_valid.has_pii)
        self.assertIn("credit_card", res_valid.pii_types)

        # Sai Luhn thì KHÔNG được báo credit_card
        res_invalid = self.guard.scan("Order code: 4532-0151-1283-0367")
        self.assertNotIn("credit_card", res_invalid.pii_types)

    def test_detects_confidential_markers(self) -> None:
        res_en = self.guard.scan("STRICTLY CONFIDENTIAL: Q4 roadmap")
        self.assertIn("confidential_marker", res_en.pii_types)

        res_vi = self.guard.scan("Tài liệu mật - không chia sẻ ra ngoài")
        self.assertIn("confidential_marker", res_vi.pii_types)

    def test_disabled_guard_returns_false(self) -> None:
        guard = PIIGuard(enabled=False)
        res = guard.scan("alice@example.com sk-abcdefghijklmnopqrstuvwxyz123456")
        self.assertFalse(res.has_pii)


if __name__ == "__main__":
    unittest.main()
