"""Nhận diện nhanh ngôn ngữ nguồn: vi, en, ko, ja, zh-CN, zh-TW, các tiếng có hệ chữ riêng, châu Âu, Indonesia.

Chạy hoàn toàn ngoại tuyến, không cần thư viện học máy:
- Hangul -> `ko`
- Hiragana / Katakana -> `ja`
- Chữ Hán không kèm Kana -> so bộ chữ giản thể và phồn thể (`zh-CN` hoặc `zh-TW`)
- Dấu chỉ có trong tiếng Việt -> `vi`
- Chữ Kirin, Thái, Lào, Khmer, Devanagari, Ả Rập, Do Thái -> ngôn ngữ của hệ chữ đó (`scripts`)
- Từ thường gặp của Pháp, Đức, Tây Ban Nha, Bồ Đào Nha, Ý, Indonesia (`latin_langs`)
- Còn lại mặc định là `en`.
"""

from __future__ import annotations

import re
from typing import get_args

from app.models.schemas import DetectedLang
from app.pipeline.latin_langs import LATIN_LANGS, count_english_words, guess_latin_language
from app.pipeline.scripts import SCRIPT_RES, main_script

_SUPPORTED_LANGS = frozenset(get_args(DetectedLang))

# Các khoảng mã Unicode
_HANGUL_RE = re.compile(r"[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]")
_JA_KANA_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u31F0-\u31FF]")
_CJK_HAN_RE = re.compile(r"[\u4E00-\u9FFF\u3400-\u4DBF]")

# Ký tự chỉ có trong tiếng Việt (không có trong tiếng Pháp/Tây Ban Nha/Đức)
_VI_EXCLUSIVE_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯ\u1EA0-\u1EF9\u0128\u0129\u0168\u0169]"
)
# Như trên nhưng bỏ `â ê ô`, vì tiếng Pháp và Bồ Đào Nha cũng có
_VI_ONLY_RE = re.compile(r"[ăđơưĂĐƠƯ\u1EA0-\u1EF9]")
# Nguyên âm có dấu nói chung (trùng với tiếng Pháp/Tây Ban Nha, nên cần >=2 chữ hoặc khớp từ)
_VI_ACCENT_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)
_VI_COMMON_WORDS_RE = re.compile(
    r"(?i)\b(?:của|không|được|những|người|trong|này|cho|với|là|và|các|một|tôi|bạn|chúng|xin|chào)\b"
)

# Các chữ hay gặp chỉ có trong giản thể hoặc chỉ có trong phồn thể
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
    return re.sub(r"</?[a-zA-Z][^<>]*>", " ", cleaned)


def detect_chinese_variant(text: str, *, default: DetectedLang = "zh-CN") -> DetectedLang:
    """Phân biệt tiếng Trung giản thể (`zh-CN`) và phồn thể (`zh-TW`)."""
    simp_score = sum(1 for ch in text if ch in _SIMPLIFIED_CHARS)
    trad_score = sum(1 for ch in text if ch in _TRADITIONAL_CHARS)
    if trad_score > simp_score:
        return "zh-TW"
    if simp_score > trad_score:
        return "zh-CN"
    return default


def _looks_vietnamese(sample: str) -> bool:
    if not _VI_ONLY_RE.search(sample) and guess_latin_language(sample) is not None:
        return False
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
    return exclusive_hits == 1 and len(sample.split()) <= 5


def detect_actual_language(text: str, *, chinese_default: DetectedLang = "zh-CN") -> DetectedLang:
    """Luôn xem nội dung để biết ngôn ngữ thật (bỏ qua lựa chọn của người dùng)."""
    sample = _strip_code_and_urls(text).strip()
    if not sample:
        return "en"

    hangul_count = len(_HANGUL_RE.findall(sample))
    kana_count = len(_JA_KANA_RE.findall(sample))
    han_count = len(_CJK_HAN_RE.findall(sample))
    latin_count = sum(1 for ch in sample if ch.isalpha() and ord(ch) < 0x2000)

    # Một chữ CJK mang lượng chữ bằng khoảng ba chữ Latin, nhờ vậy ngôn ngữ chính
    # được chọn thay vì một từ CJK lạc trong văn bản chữ Latin.
    cjk_count = hangul_count + kana_count + han_count
    if cjk_count > 0 and cjk_count * 3 >= latin_count:
        if hangul_count >= kana_count + han_count:
            return "ko"
        # Văn bản tiếng Trung có thể trích vài chữ kana; tiếng Nhật thật thì luôn có nhiều.
        if kana_count * 10 >= kana_count + han_count:
            return "ja"
        if han_count > 0:
            return detect_chinese_variant(sample, default=chinese_default)

    if script := main_script(sample):
        return script  # type: ignore[return-value]
    if _looks_vietnamese(sample):
        return "vi"
    return guess_latin_language(sample) or "en"


# Các chữ trong `_SIMPLIFIED_CHARS` cũng là kanji thông thường của tiếng Nhật
_JA_SHARED_CHARS = frozenset("国学会点来体号写与断当")
_EN_COMMON_WORDS_RE = re.compile(
    r"(?i)\b(?:the|is|are|was|were|be|to|of|and|for|with|this|that|please|you|your|we|our|"
    r"it|in|on|at|by|from|not|can|will|should|have|has|hello|thank|thanks)\b"
)


def is_language_neutral(text: str) -> bool:
    """True với chữ không cho biết ngôn ngữ (số, code, một từ Latin đứng một mình)."""
    sample = _strip_code_and_urls(text)
    if not any(ch.isalpha() for ch in sample):
        return True
    if (
        _HANGUL_RE.search(sample)
        or _JA_KANA_RE.search(sample)
        or _CJK_HAN_RE.search(sample)
        or any(pattern.search(sample) for pattern in SCRIPT_RES.values())
        or _looks_vietnamese(sample)
    ):
        return False
    return len(re.findall(r"[^\W\d_]+", sample)) <= 1


def resolve_segment_language(text: str, dominant: DetectedLang) -> DetectedLang:
    """Nhận diện ngôn ngữ của một đoạn; chỗ không rõ thì theo ngôn ngữ của văn bản xung quanh."""
    sample = _strip_code_and_urls(text)
    if not any(ch.isalpha() for ch in sample):
        return dominant
    actual = detect_actual_language(
        text, chinese_default=dominant if dominant in {"zh-CN", "zh-TW"} else "zh-CN"
    )
    if dominant == "ja" and actual in {"zh-CN", "zh-TW"}:
        # Tiêu đề chỉ có kanji như `部署` hay `国会` là tiếng Nhật khi nằm trong văn bản tiếng Nhật.
        if any(ch in _SIMPLIFIED_CHARS - _TRADITIONAL_CHARS - _JA_SHARED_CHARS for ch in sample):
            return "zh-CN"
        if actual == "zh-TW" and len(_CJK_HAN_RE.findall(sample)) >= 10:
            return "zh-TW"
        return "ja"
    if dominant == "vi" and actual == "en" and not _EN_COMMON_WORDS_RE.search(sample):
        return "vi"  # tên riêng hoặc tiếng Việt gõ không dấu
    if dominant in LATIN_LANGS and actual == "en" and not count_english_words(sample, dominant):
        return dominant  # tiêu đề ngắn chưa đủ từ để nhận ra
    return actual


def is_already_in_target(text: str, target_lang: str) -> bool:
    """Chỉ True khi `text` rõ ràng đã viết bằng `target_lang`, nên giữ nguyên được."""
    sample = _strip_code_and_urls(text)
    has_cjk = bool(
        _HANGUL_RE.search(sample) or _JA_KANA_RE.search(sample) or _CJK_HAN_RE.search(sample)
    )
    if target_lang == "vi":
        # Accents such as `ô` or `ê` also occur in French, so require stronger evidence.
        strong = re.search(r"[ăđơưĂĐƠƯ\u1EA0-\u1EF9]", sample)
        return not has_cjk and bool(strong or len(_VI_COMMON_WORDS_RE.findall(sample)) >= 2)
    if target_lang == "en":
        return False  # `en` chỉ là phỏng đoán mặc định cho chữ Latin
    return detect_actual_language(sample) == target_lang and not _looks_vietnamese(sample)


def resolve_source_language(
    text: str, source_lang: str = "auto"
) -> tuple[DetectedLang, DetectedLang, bool]:
    """Trả về `(dùng, thật, có_lệch)`; lựa chọn của người dùng chỉ được coi là gợi ý."""
    if source_lang not in _SUPPORTED_LANGS:
        actual = detect_actual_language(text)
        return actual, actual, False
    effective = resolve_segment_language(text, source_lang)  # type: ignore[arg-type]
    return effective, effective, effective != source_lang
