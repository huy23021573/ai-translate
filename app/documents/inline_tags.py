"""Thẻ đánh dấu các từ có định dạng khác nhau trong câu gửi đi dịch.

`<r0>…</r0>` bọc các từ cùng một kiểu. Số từ `BOLD_TAG_BASE` trở lên là từ in đậm, nhờ đó đường
dịch của TranslateGemma, vốn chỉ hiểu `**đậm**`, biết phải đánh dấu từ nào.
"""

from __future__ import annotations

import re

BOLD_TAG_BASE = 100
_ANY_TAG_RE = re.compile(r"</?r\d+>")
_TAGGED_RE = re.compile(r"<r(\d+)>([\s\S]*?)</r\1>")
_MARKED_RE = re.compile(r"\*\*(?=\S)([^*]+?)\*\*")
_LABEL_RE = re.compile(r"\s*[^:：\n]{1,80}[:：]")


def strip_tags(text: str) -> str:
    return _ANY_TAG_RE.sub("", text)


def has_bold(text: str) -> bool:
    return any(int(m.group(1)) >= BOLD_TAG_BASE for m in _TAGGED_RE.finditer(text))


def tag_ranges(text: str, ranges: list[tuple[int, int]]) -> str:
    """Bọc thẻ in đậm quanh các khoảng `(đầu, cuối)` của `text`."""
    for start, end in sorted(ranges, reverse=True):
        inside = text[start:end]
        text = f"{text[:start]}<r{BOLD_TAG_BASE}>{inside}</r{BOLD_TAG_BASE}>{text[end:]}"
    return text


def bold_pieces(text: str) -> list[tuple[str, bool]]:
    """Tách bản dịch thành `(chữ thuần, có đậm không)`; thẻ hỏng bị bỏ đi."""
    pieces: list[tuple[str, bool]] = []
    position = 0
    for match in _TAGGED_RE.finditer(text):
        pieces.append((strip_tags(text[position : match.start()]), False))
        pieces.append((strip_tags(match.group(2)), int(match.group(1)) >= BOLD_TAG_BASE))
        position = match.end()
    pieces.append((strip_tags(text[position:]), False))
    return [piece for piece in pieces if piece[0]]


def close_tags(parts: list[str]) -> list[str]:
    """Sửa lại thẻ khi đoạn chữ bị cắt ngay giữa một thẻ."""
    result: list[str] = []
    open_tag = ""
    for part in parts:
        part = open_tag + part
        tags = _ANY_TAG_RE.findall(part)
        open_tag = tags[-1] if tags and not tags[-1].startswith("</") else ""
        result.append(part + open_tag.replace("<", "</") if open_tag else part)
    return result


def to_markdown(text: str) -> tuple[str, list[int]]:
    """Thay thẻ in đậm bằng `**` và bỏ các thẻ khác. Trả về thêm số thẻ của từng dấu."""
    if "**" in text or not has_bold(text):
        return strip_tags(text), []
    numbers: list[int] = []

    def _mark(match: re.Match[str]) -> str:
        number, inside = int(match.group(1)), strip_tags(match.group(2))
        words = inside.strip()
        if number < BOLD_TAG_BASE or not words:
            return inside
        numbers.append(number)
        start = inside.index(words)
        return f"{inside[:start]}**{words}**{inside[start + len(words):]}"

    marked = _TAGGED_RE.sub(_mark, text)
    if not strip_tags(_TAGGED_RE.sub(lambda m: "" if int(m.group(1)) >= BOLD_TAG_BASE else m.group(2), text)).strip():
        return strip_tags(text), []  # Tất cả đều đậm: không cần phân biệt
    return strip_tags(marked), numbers


def from_markdown(translated: str, numbers: list[int], source: str) -> str:
    """Đổi `**` trong bản dịch về lại thẻ tương ứng trong `source` (chữ đã đánh dấu)."""
    if not numbers:
        return translated
    found = 0

    def _tag(match: re.Match[str]) -> str:
        nonlocal found
        number = numbers[min(found, len(numbers) - 1)]
        found += 1
        return f"<r{number}>{match.group(1)}</r{number}>"

    text = _MARKED_RE.sub(_tag, translated).replace("**", "")
    if not found and re.match(r"\s*\*\*[^*]+[:：]\s*\*\*|\s*\*\*[^*]+\*\*\s*[:：]", source):
        # Model làm mất dấu, nhưng nhãn đứng trước dấu hai chấm vẫn dễ tìm lại
        if label := _LABEL_RE.match(text):
            text = f"<r{numbers[0]}>{label.group(0)}</r{numbers[0]}>{text[label.end():]}"
    elif not found:
        # `* chữ` là phần còn lại khi model biến tiêu đề đậm thành gạch đầu dòng
        if not source.lstrip().startswith("* "):
            text = re.sub(r"^\s*\*\s+", "", text)
        if len(source) <= 40 and source.startswith("**"):  # Là tiêu đề: in đậm cả dòng
            text = f"<r{numbers[0]}>{text}</r{numbers[0]}>"
    return text
