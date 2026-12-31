"""Các hệ chữ có cách viết riêng: Thái, Lào, Khmer, Hindi, Ả Rập, Do Thái."""

from __future__ import annotations

import re
import unicodedata

RTL_LANGS = frozenset({"ar", "he"})
# Viết liền không có dấu cách giữa các từ
UNSPACED_LANGS = frozenset({"th", "lo", "km"})
SCRIPT_RES: dict[str, re.Pattern[str]] = {
    "ru": re.compile(r"[\u0400-\u04FF]"),
    "th": re.compile(r"[\u0E00-\u0E7F]"),
    "lo": re.compile(r"[\u0E80-\u0EFF]"),
    "km": re.compile(r"[\u1780-\u17FF]"),
    "hi": re.compile(r"[\u0900-\u097F]"),
    "ar": re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFC]"),
    "he": re.compile(r"[\u0590-\u05FF\uFB1D-\uFB4F]"),
}
COMPLEX_LANGS = frozenset(SCRIPT_RES) - {"ru"}
UNSPACED_CHAR_RE = re.compile(r"[\u0E00-\u0EFF\u1780-\u17FF]")
RTL_CHAR_RE = re.compile(r"[\u0590-\u08FF\uFB1D-\uFDFF\uFE70-\uFEFC]")
_ARABIC_SHAPES_RE = re.compile(r"[\uFB50-\uFDFB\uFE70-\uFEFC]+")


def main_script(text: str) -> str | None:
    """Ngôn ngữ có hệ chữ riêng chiếm phần lớn `text`, `None` nếu không có."""
    letters = sum(ch.isalpha() for ch in text)
    counts = {lang: len(pattern.findall(text)) for lang, pattern in SCRIPT_RES.items()}
    best = max(counts, key=lambda lang: counts[lang])
    return best if counts[best] * 2 > letters else None


def plain_arabic(text: str) -> str:
    """PDF thường lưu từng dạng nối của chữ Ả Rập; đổi về chữ gốc để model đọc được."""
    return _ARABIC_SHAPES_RE.sub(lambda m: unicodedata.normalize("NFKC", m.group()), text)


# Bảng mã chữ Lào xếp song song với chữ Thái, trừ những phụ âm tiếng Lào không dùng
_THAI_TO_LAO = {
    **{code: code + 0x80 for code in range(0x0E01, 0x0E5A)},
    **str.maketrans("ฃฅฆฉฌฎฏฐฑฒณธภศษฬฯ", "ຂຄຄສຊດຕຖທທນທພສສລຯ"),
    **dict.fromkeys(map(ord, "ฺ็๎๏"), ""),
    ord("ฤ"): "ລຶ", ord("ฦ"): "ລຶ", ord("฿"): "฿",
}


def lao_letters(text: str) -> str:
    """Viết lại chữ Thái bằng chữ Lào: hai tiếng gần nhau nên model hay viết lẫn."""
    text = re.sub(r"(?<=[\u0E01-\u0E4E])ย", "ຍ", text)
    return re.sub(r"[\u0E01-\u0E5B]+", lambda m: m.group().translate(_THAI_TO_LAO), text)


def western_digits(text: str) -> str:
    """Đổi chữ số riêng của từng hệ chữ (`٢٥`, `២៥`) thành `25`."""
    return "".join(
        str(unicodedata.decimal(ch)) if not ch.isascii() and unicodedata.decimal(ch, None) is not None else ch
        for ch in text
    )
