"""Đánh dấu chỗ được xuống dòng cho tiếng Thái, Lào, Khmer, vốn viết liền không có dấu cách.

Tách từ dùng từ điển của thư viện ICU có sẵn trong Windows, macOS và hầu hết bản Linux.
Máy không có ICU thì ngắt ở đầu âm tiết.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import re
import sys
from functools import lru_cache
from typing import Any

BREAK = "\u200b"
_RUN_RES = {
    "th": re.compile(r"[\u0E00-\u0E7F]{2,}"),
    "lo": re.compile(r"[\u0E80-\u0EFF]{2,}"),
    "km": re.compile(r"[\u1780-\u17D3\u17D7\u17DC\u17DD]{2,}"),
}
# Đầu âm tiết: nguyên âm đứng trước phụ âm (Thái, Lào), hoặc phụ âm không nằm dưới chữ khác (Khmer)
_SYLLABLE_RES = {
    "th": re.compile(r"(?<=[^\u0E40-\u0E44])(?=[\u0E40-\u0E44])"),
    "lo": re.compile(r"(?<=[^\u0EC0-\u0EC4])(?=[\u0EC0-\u0EC4])"),
    "km": re.compile(r"(?<=[^\u17D2])(?=[\u1780-\u17B3])"),
}
_LINE_BREAKS = 2  # UBRK_LINE


@lru_cache(maxsize=1)
def _icu() -> tuple[Any, Any, Any] | None:
    """`(ubrk_open, ubrk_next, ubrk_close)` của ICU trên máy này."""
    try:
        if sys.platform == "win32":
            library, suffix = ctypes.CDLL("icu.dll"), ""
        elif sys.platform == "darwin":
            library, suffix = ctypes.CDLL("/usr/lib/libicucore.dylib"), ""
        else:
            name = ctypes.util.find_library("icuuc") or ""
            version = re.search(r"\.so\.(\d+)", name)
            library, suffix = ctypes.CDLL(name), f"_{version.group(1)}" if version else ""
        start, following, close = (
            getattr(library, f"ubrk_{what}{suffix}") for what in ("open", "next", "close")
        )
    except (OSError, AttributeError, TypeError):
        return None
    start.restype = ctypes.c_void_p
    start.argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_int)
    ]
    following.restype = ctypes.c_int32
    following.argtypes = close.argtypes = [ctypes.c_void_p]
    close.restype = None
    return start, following, close


def _split_words(run: str, lang: str) -> list[str]:
    icu = _icu()
    if icu is None:
        return [part for part in _SYLLABLE_RES[lang].split(run) if part]
    start, following, close = icu
    # Mọi chữ trong `run` đều nằm gọn trong một đơn vị UTF-16
    buffer = ctypes.create_string_buffer(run.encode("utf-16-le"))
    error = ctypes.c_int(0)
    iterator = start(_LINE_BREAKS, lang.encode(), buffer, len(run), ctypes.byref(error))
    if not iterator or error.value > 0:
        return [part for part in _SYLLABLE_RES[lang].split(run) if part]
    words, position = [], 0
    while (end := following(iterator)) != -1:
        words.append(run[position:end])
        position = end
    close(iterator)
    return words


def mark_breaks(text: str, lang: str) -> str:
    """Chèn dấu tách không nhìn thấy vào giữa các từ của `text`."""
    pattern = _RUN_RES.get(lang)
    if pattern is None:
        return text
    return pattern.sub(lambda m: BREAK.join(_split_words(m.group(), lang)), text)
