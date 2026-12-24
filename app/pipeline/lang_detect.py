"""Lightweight source language detector supporting vi, en, ko, ja, zh-CN, zh-TW.

Works completely offline without external ML dependencies:
- Hangul -> `ko`
- Hiragana / Katakana -> `ja`
- Han characters without Kana -> compares Simplified vs Traditional character sets (`zh-CN` vs `zh-TW`)
- Vietnamese-exclusive diacritics -> `vi`
- Otherwise defaults to `en`.
"""

from __future__ import annotations

import re

from app.models.schemas import DetectedLang

_SUPPORTED_LANGS = {"vi", "en", "ko", "ja", "zh-CN", "zh-TW"}

# Unicode ranges
_HANGUL_RE = re.compile(r"[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]")
_JA_KANA_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u31F0-\u31FF]")
_CJK_HAN_RE = re.compile(r"[\u4E00-\u9FFF\u3400-\u4DBF]")

# Characters exclusively found in Vietnamese (not French/Spanish/German)
_VI_EXCLUSIVE_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯ\u1EA0-\u1EF9\u0128\u0129\u0168\u0169]"
)
# Broader Vietnamese diacritic vowels (overlap with French/Spanish, so need >=2 or word match)
_VI_ACCENT_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)
_VI_COMMON_WORDS_RE = re.compile(
    r"(?i)\b(?:của|không|được|những|người|trong|này|cho|với|là|và|các|một|tôi|bạn|chúng|xin|chào)\b"
)

# High-frequency characters unique to Simplified Chinese vs Traditional Chinese
_SIMPLIFIED_CHARS = frozenset(
    "这为国学发时经产进会面点开机动关长电门车书东马风鱼鸟龙"
    "体个们来对说还过种样现认实从问无应该让听见写读买卖钱银"
    "网库据端览构优译简繁语处务设请谢欢您谁什么哪怎么"
    "吗呢吧啊号线标图级环验错并层与专业义乐习仅执"
)
_TRADITIONAL_CHARS = frozenset(
    "這為國學發時經產進會面點開機動關長電門車書東馬風魚鳥龍"
    "體個們來對說還過種樣現認實從問無應該讓聽見寫讀買賣錢銀"
    "網庫據端覽構優譯簡繁語處務設請謝歡您誰什麼哪怎麼"
    "嗎呢吧啊號線標圖級環驗錯並層與專業義樂習僅執"
)


def _strip_code_and_urls(text: str) -> str:
    cleaned = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    cleaned = re.sub(r"`[^`]+`", " ", cleaned)
    cleaned = re.sub(r"https?://\S+", " ", cleaned)
    cleaned = re.sub(r"\{\{[^{}]+\}\}|\$\{[^{}]+\}", " ", cleaned)
    cleaned = re.sub(r"</?[a-zA-Z][^<>]*>", " ", cleaned)
    return cleaned


def detect_chinese_variant(text: str, *, default: DetectedLang = "zh-CN") -> DetectedLang:
    """Distinguish Simplified (`zh-CN`) vs Traditional (`zh-TW`) Chinese."""
    simp_score = sum(1 for ch in text if ch in _SIMPLIFIED_CHARS)
    trad_score = sum(1 for ch in text if ch in _TRADITIONAL_CHARS)
    if trad_score > simp_score:
        return "zh-TW"
    if simp_score > trad_score:
        return "zh-CN"
    return default


def _looks_vietnamese(sample: str) -> bool:
    exclusive_hits = len(_VI_EXCLUSIVE_RE.findall(sample))
    accent_hits = len(_VI_ACCENT_RE.findall(sample))
    word_hits = len(_VI_COMMON_WORDS_RE.findall(sample))
    if exclusive_hits >= 2:
        return True
    if exclusive_hits >= 1 and (accent_hits >= 2 or word_hits >= 1):
        return True
    if word_hits >= 2:
        return True
    # Short Vietnamese phrase with an exclusive char (e.g. "được", "tiếng Việt", "cảm ơn")
    if exclusive_hits == 1 and len(sample.split()) <= 5:
        return True
    return False


def detect_actual_language(text: str, *, chinese_default: DetectedLang = "zh-CN") -> DetectedLang:
    """Always inspect text content to identify its actual language (ignoring user override)."""
    sample = _strip_code_and_urls(text).strip()
    if not sample:
        return "en"

    hangul_count = len(_HANGUL_RE.findall(sample))
    kana_count = len(_JA_KANA_RE.findall(sample))
    han_count = len(_CJK_HAN_RE.findall(sample))
    latin_count = sum(1 for ch in sample if ch.isalpha() and ord(ch) < 0x2000)

    # One CJK character carries roughly as much text as three Latin letters, so the
    # main language wins instead of any stray CJK word inside a Latin-script text.
    cjk_count = hangul_count + kana_count + han_count
    if cjk_count > 0 and cjk_count * 3 >= latin_count:
        if hangul_count >= kana_count + han_count:
            return "ko"
        # Chinese text may quote a little kana; real Japanese always has plenty of it.
        if kana_count * 10 >= kana_count + han_count:
            return "ja"
        if han_count > 0:
            return detect_chinese_variant(sample, default=chinese_default)

    if _looks_vietnamese(sample):
        return "vi"

    return "en"


# Characters in `_SIMPLIFIED_CHARS` that are also ordinary Japanese kanji
_JA_SHARED_CHARS = frozenset("国学会点来体号写与断当")
_EN_COMMON_WORDS_RE = re.compile(
    r"(?i)\b(?:the|is|are|was|were|be|to|of|and|for|with|this|that|please|you|your|we|our|"
    r"it|in|on|at|by|from|not|can|will|should|have|has|hello|thank|thanks)\b"
)


def is_language_neutral(text: str) -> bool:
    """True for text that gives no language evidence (numbers, code, a lone Latin word)."""
    sample = _strip_code_and_urls(text)
    if not any(ch.isalpha() for ch in sample):
        return True
    if (
        _HANGUL_RE.search(sample)
        or _JA_KANA_RE.search(sample)
        or _CJK_HAN_RE.search(sample)
        or _looks_vietnamese(sample)
    ):
        return False
    return len(re.findall(r"[^\W\d_]+", sample)) <= 1


def resolve_segment_language(text: str, dominant: DetectedLang) -> DetectedLang:
    """Detect one segment's language, using the surrounding text's language for unclear cases."""
    sample = _strip_code_and_urls(text)
    if not any(ch.isalpha() for ch in sample):
        return dominant
    actual = detect_actual_language(
        text, chinese_default=dominant if dominant in {"zh-CN", "zh-TW"} else "zh-CN"
    )
    if dominant == "ja" and actual in {"zh-CN", "zh-TW"}:
        # Kanji-only headings such as `部署` or `国会` are Japanese inside a Japanese text.
        if any(ch in _SIMPLIFIED_CHARS - _TRADITIONAL_CHARS - _JA_SHARED_CHARS for ch in sample):
            return "zh-CN"
        if actual == "zh-TW" and len(_CJK_HAN_RE.findall(sample)) >= 10:
            return "zh-TW"
        return "ja"
    if dominant == "vi" and actual == "en" and not _EN_COMMON_WORDS_RE.search(sample):
        return "vi"  # names or Vietnamese typed without diacritics
    return actual


def is_already_in_target(text: str, target_lang: str) -> bool:
    """True only when `text` is clearly written in `target_lang`, so it can be kept verbatim."""
    sample = _strip_code_and_urls(text)
    has_cjk = bool(
        _HANGUL_RE.search(sample) or _JA_KANA_RE.search(sample) or _CJK_HAN_RE.search(sample)
    )
    if target_lang == "vi":
        # Accents such as `ô` or `ê` also occur in French, so require stronger evidence.
        strong = re.search(r"[ăđơưĂĐƠƯ\u1EA0-\u1EF9]", sample)
        return not has_cjk and bool(strong or len(_VI_COMMON_WORDS_RE.findall(sample)) >= 2)
    if target_lang == "en":
        return False  # `en` is only the default guess for Latin text
    return detect_actual_language(sample) == target_lang and not _looks_vietnamese(sample)


def resolve_source_language(
    text: str, source_lang: str = "auto"
) -> tuple[DetectedLang, DetectedLang, bool]:
    """Return `(effective, actual, is_mismatch)`, treating an explicit choice as a hint only."""
    if source_lang not in _SUPPORTED_LANGS:
        actual = detect_actual_language(text)
        return actual, actual, False
    effective = resolve_segment_language(text, source_lang)  # type: ignore[arg-type]
    return effective, effective, effective != source_lang


def detect_language(text: str, source_lang: str = "auto") -> DetectedLang:
    """Return effective source language, respecting explicit non-'auto' codes."""
    if source_lang != "auto" and source_lang in _SUPPORTED_LANGS:
        return source_lang  # type: ignore[return-value]
    return detect_actual_language(text)


def detect_language_with_mismatch(
    text: str, source_lang: str = "auto"
) -> tuple[DetectedLang, DetectedLang, bool]:
    """Return `(effective_lang, actual_detected_lang, is_mismatch)`."""
    chinese_hint: DetectedLang = "zh-TW" if source_lang == "zh-TW" else "zh-CN"
    actual = detect_actual_language(text, chinese_default=chinese_hint)
    if source_lang == "auto":
        return actual, actual, False
    effective = detect_language(text, source_lang)
    return effective, actual, actual != effective
