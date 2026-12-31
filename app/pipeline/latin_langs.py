"""Phân biệt các tiếng dùng chữ Latin bằng những từ hay gặp nhất của mỗi tiếng."""

from __future__ import annotations

import re
from typing import Literal

LatinLang = Literal["fr", "de", "es", "pt", "it", "id"]

_ENGLISH_WORDS = frozenset(
    "the is are was were be been to of and for with this that these please you your we our it its in on at by "
    "from not can will would should must have has had do does an a as or if but which who when all any no they "
    "their he she his her i my me there here hello thank thanks".split()
)
_WORDS: dict[LatinLang, frozenset[str]] = {
    "fr": frozenset(
        "le la les un une des du de et est sont dans pour par sur avec que qui ne pas plus ce cette ces il elle "
        "nous vous ils elles je tu au aux en être avoir a ont été sera ou où mais donc comme tout tous toute "
        "leur leurs votre vos notre nos son sa ses se si sans sous entre après avant bonjour merci très "
        "peut doit doivent chaque l d c qu n s j".split()
    ),
    "de": frozenset(
        "der die das den dem des ein eine einen einem einer eines und ist sind war waren wird werden wurde nicht "
        "mit für von vom zu zum zur im in am an auf aus bei nach über unter vor durch als auch oder aber wenn "
        "dass sich sie er es wir ihr ich ihre ihren unser unsere kann können muss müssen soll haben hat noch nur "
        "sehr alle jeder bitte danke guten hallo wie was".split()
    ),
    "es": frozenset(
        "el la los las un una unos unas de del y es son en para por con que no se su sus al lo como más pero "
        "este esta estos estas ese esa fue ser está están ha han hay o si sin sobre entre cuando también muy "
        "todo todos toda nuestro nuestra usted ustedes nosotros yo mi debe deben puede cada hasta desde hola "
        "gracias favor antes después".split()
    ),
    "pt": frozenset(
        "o a os as um uma uns umas de do da dos das e é são em no na nos nas para por pelo pela com que não se "
        "seu sua seus suas ao à aos mais mas este esta estes esse essa foi ser está estão tem têm há ou sem "
        "sobre entre quando também muito todo todos toda nosso nossa você vocês nós eu deve devem pode cada até "
        "desde olá obrigado obrigada como antes depois".split()
    ),
    "it": frozenset(
        "il lo la i gli le un uno una di del dello della dei degli delle e è sono in nel nella nei nelle per con "
        "che non si suo sua suoi al allo alla agli alle da dal dalla su sul sulla come più ma questo questa "
        "questi queste fu essere ha hanno o se senza tra fra quando anche molto ogni tutto tutti nostro nostra "
        "noi voi io deve devono può prima dopo ciao grazie l dell all nell".split()
    ),
    "id": frozenset(
        "yang dan di ke dari untuk dengan ini itu tidak pada adalah akan oleh atau dalam kami kita anda saya "
        "dia mereka bisa dapat telah sudah belum harus juga karena jika sebagai lebih agar setelah sebelum "
        "setiap semua antara tersebut bahwa ada para hanya jangan terima kasih selamat silakan "
        "secara selama satu tahun bulan hari pihak kecuali orang menjadi maka masih sangat banyak lain yaitu serta "
        "hingga sampai tanpa saat ketika baru paling sedang seperti semakin".split()
    ),
}  # fmt: skip
LATIN_LANGS = frozenset(_WORDS)

# Chữ cái chỉ một tiếng trong nhóm này dùng
_LETTERS: dict[LatinLang, re.Pattern[str]] = {
    "fr": re.compile(r"[œëîïûÿŒËÎÏÛŸ]"),
    "de": re.compile(r"[ßäöÄÖ]"),
    "es": re.compile(r"[ñÑ¿¡]"),
    "pt": re.compile(r"[ãõÃÕ]"),
    "it": re.compile(r"[ìòÌÒ]"),
}
_WORD_RE = re.compile(r"[^\W\d_]+")
# Từ chỉ một tiếng có thì chắc chắn hơn từ nhiều tiếng dùng chung, như `de`, `la`, `in`
_SHARED = {
    word: count
    for words in _WORDS.values()
    for word in words
    if (count := sum(word in other for other in (*_WORDS.values(), _ENGLISH_WORDS))) > 1
}


def guess_latin_language(text: str) -> LatinLang | None:
    """Tiếng Latin khớp nhất, hoặc `None` khi chưa đủ căn cứ (thường là tiếng Anh)."""
    words = [word.lower() for word in _WORD_RE.findall(text)]
    if len(words) < 2:
        return None
    scores: dict[LatinLang, float] = {}
    hits: dict[LatinLang, int] = {}
    for lang, known in _WORDS.items():
        found = [word for word in words if word in known]
        hits[lang] = len(found)
        letters = _LETTERS[lang].findall(text) if lang in _LETTERS else []
        scores[lang] = sum(1 / _SHARED.get(word, 1) for word in found) + min(1.5, len(letters) * 0.75)
    ranked = sorted(scores, key=lambda lang: scores[lang], reverse=True)
    best, second = ranked[0], ranked[1]
    english = [word for word in words if word in _ENGLISH_WORDS]
    english_score = sum(1 / _SHARED.get(word, 1) for word in english)
    # Câu dài mà chỉ vài từ khớp thì đó là tên riêng nằm trong một thứ tiếng khác
    if (
        scores[best] < 1.0
        or scores[best] <= english_score
        or scores[best] - scores[second] < 0.25
        or hits[best] < max(1, len(words) * 0.12)
    ):
        return None
    return best


def count_english_words(text: str, dominant: str) -> int:
    """Số từ tiếng Anh thường gặp mà tiếng `dominant` không có."""
    own = _WORDS.get(dominant, frozenset())  # type: ignore[call-overload]
    return sum(
        word in _ENGLISH_WORDS and word not in own for word in map(str.lower, _WORD_RE.findall(text))
    )
