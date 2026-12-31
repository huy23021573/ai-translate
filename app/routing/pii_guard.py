"""Phát hiện dữ liệu cá nhân và khóa bí mật, phục vụ lớp chặn lộ dữ liệu.

LƯU Ý: không bao giờ trả về hay ghi nhật ký giá trị nhạy cảm tìm được. Chỉ trả về tên loại.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class PIIScanResult:
    has_pii: bool
    pii_types: tuple[str, ...] = field(default_factory=tuple)


# Các mẫu tìm kiếm đã biên dịch sẵn.
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

# Số điện thoại di động/cố định của Việt Nam và quốc tế
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+84|0)(?:[\s.\-]?[1-9])(?:[\s.\-]?\d){7,9}(?!\w)"
    r"|(?<!\w)\+(?:[1-9]\d{0,2})[\s.\-]?(?:\(?\d{2,4}\)?[\s.\-]?)\d{3,4}[\s.\-]?\d{3,4}(?!\w)"
)

# CCCD Việt Nam (12 số) hoặc CMND cũ (9 số) có từ gợi ý đi kèm, hoặc CCCD đứng riêng
_CCCD_CONTEXT_RE = re.compile(
    r"(?i)(?:cccd|cmnd|căn\s*cước|chứng\s*minh\s*nhân\s*dân|national\s*id|id\s*number)"
    r"[\s:#\-]*\d{9,12}\b"
)
_CCCD_STANDALONE_RE = re.compile(r"(?<!\d)0\d{11}(?!\d)")

# API key, khóa dịch vụ đám mây, JWT, khóa riêng
_API_KEY_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b"),  # Khóa kiểu OpenAI / Anthropic
    re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b"),  # Khóa API của Google
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),  # Token của GitHub
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),  # Mã AWS Access Key
    re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b"),  # Token của Slack
    re.compile(r"\bBearer\s+[A-Za-z0-9\-_=]+\.[A-Za-z0-9\-_=]+\.[A-Za-z0-9\-_.+/=]*\b"),
    re.compile(r"\beyJ[A-Za-z0-9\-_]{10,}\.eyJ[A-Za-z0-9\-_]{10,}\.[A-Za-z0-9\-_.+/=]{10,}\b"),  # Mã JWT
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    re.compile(r"(?i)\b(?:api[_\-]?key|secret[_\-]?key|access[_\-]?token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-./+=]{12,}"),
]

# Số có thể là thẻ tín dụng (kiểm tra bằng thuật toán Luhn)
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ \-]?){13,19}(?!\d)")

# Dấu phân loại mật bên trong tài liệu
_CONFIDENTIAL_MARKER_RE = re.compile(
    r"(?i)\b(?:strictly\s+confidential|top\s+secret|internal\s+only|do\s+not\s+distribute)\b"
    r"|tài\s*liệu\s*mật|tuyệt\s*mật|lưu\s*hành\s*nội\s*bộ"
    r"|\b(?:strictement\s+confidentiel(?:le)?s?|(?:à|pour)\s+usage\s+interne|ne\s+pas\s+diffuser"
    r"|streng\s+(?:vertraulich|geheim)|nur\s+für\s+den\s+(?:internen\s+gebrauch|dienstgebrauch)"
    r"|estrictamente\s+confidencial(?:es)?|(?:para|de)\s+uso\s+interno|no\s+distribuir"
    r"|estritamente\s+confidencia(?:l|is)|não\s+distribuir"
    r"|strettamente\s+(?:riservat|confidenzial)[oaei]|(?:per|ad)\s+uso\s+interno|non\s+divulgare"
    r"|строго\s+конфиденциально|совершенно\s+секретно|для\s+(?:служебного|внутреннего)\s+пользования"
    r"|sangat\s+rahasia|(?:hanya\s+)?untuk\s+(?:kalangan|penggunaan)\s+internal)\b"
    r"|ลับ(?:ที่สุด|มาก|เฉพาะ)|เอกสารลับ|ห้ามเผยแพร่|ใช้ภายในเท่านั้น|ລັບສຸດຍອດ|ເອກະສານລັບ"
    r"|សម្ងាត់បំផុត|ឯកសារសម្ងាត់|(?:अति|परम)\s+गोपनीय|केवल\s+आंतरिक\s+उपयोग"
    r"|سري\s+(?:للغاية|جد[اًا]+)|للاستخدام\s+الداخلي|סודי\s+ביותר|לשימוש\s+פנימי"
)


def _passes_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


class PIIGuard:
    """Quét văn bản tìm dữ liệu cá nhân, khóa bí mật và nhãn bảo mật."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def scan(self, text: str) -> PIIScanResult:
        if not self.enabled or not text:
            return PIIScanResult(has_pii=False)

        found: list[str] = []

        if _EMAIL_RE.search(text):
            found.append("email")

        if _PHONE_RE.search(text):
            found.append("phone")

        if _CCCD_CONTEXT_RE.search(text) or _CCCD_STANDALONE_RE.search(text):
            found.append("national_id")

        if any(pat.search(text) for pat in _API_KEY_PATTERNS):
            found.append("api_key_or_secret")

        for match in _CARD_CANDIDATE_RE.finditer(text):
            digits = re.sub(r"[\s\-]", "", match.group(0))
            if _passes_luhn(digits):
                found.append("credit_card")
                break

        if _CONFIDENTIAL_MARKER_RE.search(text):
            found.append("confidential_marker")

        if not found:
            return PIIScanResult(has_pii=False)
        return PIIScanResult(has_pii=True, pii_types=tuple(found))
