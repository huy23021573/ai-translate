"""Ép TranslateGemma chỉ viết đúng bộ chữ của tiếng Lào, Khmer.

Model nhỏ hay lẫn chữ Thái, Telugu, Hàn... vào hai tiếng này, có khi còn đổi cả con số. Ollama và
vLLM nhận một mẫu (`response_format`) để giới hạn những gì được viết ra: chữ của tiếng đích, và các
con số, mã, tên riêng có sẵn trong bản gốc.
"""

from __future__ import annotations

import json
import re
from typing import Any

# Không gồm chữ số riêng của hai tiếng này
_RANGES = {"lo": "\u0e80-\u0ecf\u0eda-\u0eff", "km": "\u1780-\u17df"}
GUARDED_LANGS = frozenset(_RANGES)
_LINE_START_RE = re.compile(r"^\s*(?:[-•●▪◦○■□►✓–—]\s+|\d{1,2}[.)]\s+)?")
_WORD_RE = re.compile(r"\{\{\w+\}\}|https?://\S*\w|[A-Za-z0-9][\w@.+/-]*\w|[A-Z]", re.ASCII)
_SENTENCE_START_RE = re.compile(r"(?:^|[.!?:\n*“\"(]\s*)$")


_MONTHS_EN = "January February March April May June July August September October November December".split()
_ANY_MONTH = "|".join(_MONTHS_EN)
_DATES = (
    (re.compile(r"\b(?:ngày )?(?P<d>\d{1,2}) tháng (?P<m>1[0-2]|0?[1-9])(?: năm |/)(?P<y>\d{4})\b", re.I), "{d}/{m}/{y}"),
    (re.compile(r"\bngày (?P<d>\d{1,2}) tháng (?P<m>1[0-2]|0?[1-9])\b", re.I), "{d}/{m}"),
    (re.compile(r"\btháng (?P<m>1[0-2]|0?[1-9]) năm (?P<y>\d{4})\b", re.I), "tháng {m}/{y}"),
    (re.compile(rf"\b(?P<d>\d{{1,2}}) (?P<m>{_ANY_MONTH}),? (?P<y>\d{{4}})\b"), "{d}/{m}/{y}"),
    (re.compile(rf"\b(?P<m>{_ANY_MONTH}) (?P<d>\d{{1,2}}),? (?P<y>\d{{4}})\b"), "{d}/{m}/{y}"),
    (re.compile(rf"\b(?P<m>{_ANY_MONTH}),? (?P<y>\d{{4}})\b"), "{m}/{y}"),
    (re.compile(rf"\b(?P<d>\d{{1,2}}) (?P<m>{_ANY_MONTH})\b"), "{d}/{m}"),
    (re.compile(rf"\b(?P<m>{_ANY_MONTH}) (?P<d>\d{{1,2}})\b"), "{d}/{m}"),
)


def numeric_dates(text: str) -> str:
    """Viết ngày tháng bằng số (`20/11/2026`) vì model hay dịch nhầm tên tháng sang tiếng Lào, Khmer."""

    def _write(match: re.Match[str], form: str) -> str:
        parts = match.groupdict()
        month = parts["m"]
        parts["m"] = str(_MONTHS_EN.index(month) + 1) if month in _MONTHS_EN else month.lstrip("0")
        return form.format(**parts)

    for pattern, form in _DATES:
        text = pattern.sub(lambda m, form=form: _write(m, form), text)
    return text


def _kept_words(text: str) -> list[str]:
    """Mã số, email, đơn vị và tên riêng của bản gốc: những chữ Latin được phép giữ lại."""
    words = []
    for match in _WORD_RE.finditer(text):
        word = match.group()
        if text[match.end() : match.end() + 1].isalpha():
            # `VND/tháng` bị cắt giữa chữ có dấu: chỉ giữ phần trước dấu ngăn cách
            word = re.sub(r"(?:^|[@./+-])\w*$", "", word)
            if not word:
                continue
        starts = _SENTENCE_START_RE.search(text[: match.start()]) is not None
        if re.search(r"[0-9@{:]|[a-z][A-Z]", word) or re.fullmatch(r"[A-Z]{1,}", word) or (word[0].isupper() and not starts):
            words.append(word)
    words += re.findall(r"\d+(?:[.,:/]\d+)*", text)
    # `7,5` và `7.5`, `1.250.000` và `1,250,000` là hai cách viết của cùng một số
    words += [w.translate(str.maketrans(".,", ",.")) for w in words if re.fullmatch(r"\d+(?:[.,]\d+)+", w)]
    return sorted(dict.fromkeys(words), key=len, reverse=True)[:60]


def _escape(word: str) -> str:
    # Thoát thừa (dấu `/`, `-`) là Ollama lặng lẽ bỏ qua cả mẫu, nên chỉ thoát ký tự bắt buộc
    return re.sub(r"([.+(){}|\[\]*?^$\\])", r"\\\1", word)


def response_format(text: str, target_lang: str) -> dict[str, Any]:
    script = _RANGES[target_lang]
    words = "".join(f"|{_escape(word)}" for word in _kept_words(text))
    pattern = f"^([{script}(“*]{words})([{script} .,;:()%/+*!?=&°²³“”–$€-]{words})*$"
    return {"type": "json_schema", "json_schema": {"name": "translation", "schema": {"type": "string", "pattern": pattern}}}


def split_lines(text: str) -> list[tuple[str, str]]:
    """`(phần giữ nguyên ở đầu, nội dung)` của từng dòng; model chỉ viết ổn khi dịch từng dòng một."""
    result = []
    for line in text.split("\n"):
        match = _LINE_START_RE.match(line)
        end = match.end() if match else 0
        result.append((line[:end], line[end:].strip()))
    return result


def read_answer(answer: str) -> str:
    """Nội dung của câu trả lời, chuỗi rỗng nếu bị cắt dở (model lặp vô tận)."""
    try:
        value = json.loads(answer.strip())
    except json.JSONDecodeError:
        return ""
    return value.strip() if isinstance(value, str) else ""
