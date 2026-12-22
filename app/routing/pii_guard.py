"""PII & secret detector used by the privacy firewall.

NOTE: Never return or log the matched raw sensitive value. Only return type labels.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class PIIScanResult:
    has_pii: bool
    pii_types: tuple[str, ...] = field(default_factory=tuple)


# Pre-compiled detection patterns.
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

# International & Vietnamese mobile/landline phone numbers
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+84|0)(?:[\s.\-]?[1-9])(?:[\s.\-]?\d){7,9}(?!\w)"
    r"|(?<!\w)\+(?:[1-9]\d{0,2})[\s.\-]?(?:\(?\d{2,4}\)?[\s.\-]?)\d{3,4}[\s.\-]?\d{3,4}(?!\w)"
)

# Vietnamese Citizen ID (CCCD: 12 digits) or legacy CMND (9 digits) with contextual cue or standalone CCCD
_CCCD_CONTEXT_RE = re.compile(
    r"(?i)(?:cccd|cmnd|căn\s*cước|chứng\s*minh\s*nhân\s*dân|national\s*id|id\s*number)"
    r"[\s:#\-]*\d{9,12}\b"
)
_CCCD_STANDALONE_RE = re.compile(r"(?<!\d)0\d{11}(?!\d)")

# API keys, cloud secrets, JWTs, private keys
_API_KEY_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b"),  # OpenAI / Anthropic-style keys
    re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b"),  # Google API keys
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),  # GitHub tokens
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),  # AWS Access Key ID
    re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b"),  # Slack tokens
    re.compile(r"\bBearer\s+[A-Za-z0-9\-_=]+\.[A-Za-z0-9\-_=]+\.[A-Za-z0-9\-_.+/=]*\b"),
    re.compile(r"\beyJ[A-Za-z0-9\-_]{10,}\.eyJ[A-Za-z0-9\-_]{10,}\.[A-Za-z0-9\-_.+/=]{10,}\b"),  # JWT
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    re.compile(r"(?i)\b(?:api[_\-]?key|secret[_\-]?key|access[_\-]?token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-./+=]{12,}"),
]

# Potential credit card numbers (validated via Luhn checksum)
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ \-]?){13,19}(?!\d)")

# Confidentiality classification markers inside documents
_CONFIDENTIAL_MARKER_RE = re.compile(
    r"(?i)\b(?:strictly\s+confidential|top\s+secret|internal\s+only|do\s+not\s+distribute)\b"
    r"|tài\s*liệu\s*mật|tuyệt\s*mật|lưu\s*hành\s*nội\s*bộ"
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
    """Scans input text for sensitive personal data, secrets, and confidential labels."""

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
