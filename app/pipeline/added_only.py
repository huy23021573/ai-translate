"""Phát hiện ý "chỉ có" mà model tự thêm: "12 người không đến được" thành "chỉ có 12 người đến"."""

from __future__ import annotations

import re

_ONLY_IN_SOURCE = {
    "en": r"\b(?:only|just|merely|solely|no more than|at most|as few as)\b",
    "vi": r"\b(?:chỉ|mỗi|vỏn vẹn|duy nhất|không quá|tối đa)\b",
    "zh": r"[只仅僅]|不过|不過|最多",
    "ja": r"だけ|のみ|しか|わずか|たった",
    "ko": r"만(?!\s*원|\d)|밖에|뿐|불과",
    "fr": r"\b(?:seul\w*|uniquement|que)\b",
    "de": r"\b(?:nur|lediglich|bloß|höchstens)\b",
    "es": r"\b(?:s[oó]lo|solamente|únicamente|apenas)\b",
    "pt": r"\b(?:só|apenas|somente|unicamente)\b",
    "it": r"\b(?:solo|soltanto|solamente|appena)\b",
    "ru": r"только|лишь|всего",
    "id": r"\b(?:hanya|cuma|sekadar)\b",
}
# Chỉ xét khi đi liền với một con số, vì đó là lúc nghĩa thay đổi hẳn
_ONLY_WITH_NUMBER = {
    "en": r"\bonly\s+(?:about\s+)?\d",
    "vi": r"\bchỉ (?:có |còn |khoảng )?\d",
    "zh": r"[只仅僅](?:有|剩|能)?\s*\d",
    "ja": r"\d+\s*(?:人|名|個|件|台|社|日|回)?\s*(?:しか|だけ)|わずか\s*\d",
    "ko": r"\d+\s*\S{0,2}\s*(?:밖에|뿐)|\d+\s*명\S*\s*부족|단\s*\d",
}


def has_added_only(source: str, translated: str, *, source_lang: str, target_lang: str) -> bool:
    before = _ONLY_IN_SOURCE.get(source_lang.split("-")[0])
    after = _ONLY_WITH_NUMBER.get(target_lang.split("-")[0])
    if before is None or after is None:
        return False
    return re.search(after, translated, re.I) is not None and re.search(before, source, re.I) is None
