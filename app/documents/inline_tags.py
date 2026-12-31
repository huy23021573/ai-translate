"""Thẻ đánh dấu các từ có định dạng khác nhau trong câu gửi đi dịch.

`<r0>…</r0>` bọc các từ cùng một kiểu. Số từ `BOLD_TAG_BASE` trở lên là từ in đậm, nhờ đó đường
dịch của TranslateGemma, vốn chỉ hiểu `**đậm**`, biết phải đánh dấu từ nào.
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

BOLD_TAG_BASE = 100
_ANY_TAG_RE = re.compile(r"</?r\d+>")
_TAGGED_RE = re.compile(r"<r(\d+)>([\s\S]*?)</r\1>")
_MARKED_RE = re.compile(r"\*\*(?=\S)([^*]+?)\*\*")
_QUOTE_RE = re.compile("[\"“”„‟«»「」『』]")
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


def bold_phrases(source: str) -> list[str]:
    """Các cụm đậm của `source` (chữ đã đánh dấu `**`)."""
    return [match.group(1).strip() for match in _MARKED_RE.finditer(source)]


def count_bold(text: str) -> int:
    return sum(int(m.group(1)) >= BOLD_TAG_BASE for m in _TAGGED_RE.finditer(text))


def to_quotes(source: str) -> str | None:
    """Đổi `**đậm**` thành `“đậm”`: model giữ dấu ngoặc kép tốt hơn. `None` nếu câu đã có sẵn ngoặc kép."""
    return None if _QUOTE_RE.search(source) else _MARKED_RE.sub(r"“\1”", source)


def from_quotes(translated: str, numbers: list[int], phrases: list[str]) -> str:
    """Đổi các cụm trong ngoặc kép về lại thẻ đậm; không đủ cụm thì trả về chuỗi rỗng."""
    marks = [match.start() for match in _QUOTE_RE.finditer(translated)]
    if len(marks) != 2 * len(numbers):
        return ""
    spans = list(zip(marks[::2], marks[1::2]))
    # Bản dịch có thể đảo thứ tự các cụm; con số trong cụm cho biết cụm nào là cụm nào
    left = list(range(len(numbers)))
    owners: dict[int, int] = {}
    for n, (start, end) in enumerate(spans):
        digits = re.findall(r"\d+", translated[start:end])
        same = [i for i in left if digits and re.findall(r"\d+", phrases[i]) == digits]
        if len(same) == 1:
            owners[n] = same[0]
            left.remove(same[0])
    for n, (start, end) in reversed(list(enumerate(spans))):
        inside = translated[start + 1 : end].strip()
        if not inside:
            return ""
        owners.setdefault(n, left.pop() if left else 0)
        stop = inside[-1] if inside[-1] in ".,។。" else ""
        inside = inside[: len(inside) - len(stop)].rstrip()
        number = numbers[owners[n]]
        translated = f"{translated[:start]}<r{number}>{inside}</r{number}>{stop}{translated[end + 1:]}"
    return translated


def _in_word(char: str) -> bool:
    return unicodedata.category(char)[0] in "LNM"


def _similar_words(text: str, phrase: str) -> tuple[int, int] | None:
    """Dãy từ trong `text` giống `phrase` nhất: cùng cụm từ nhưng chia cách, thêm mạo từ khác đi."""
    words = [match.span() for match in re.finditer(r"[^\s.,;:!?،؛؟।()]+", text)]
    size = len(phrase.split())
    best, place = 0.72, None
    for count in {max(1, size - 1), size, size + 1}:
        for i in range(len(words) - count + 1):
            start, end = words[i][0], words[i + count - 1][1]
            ratio = SequenceMatcher(None, text[start:end].casefold(), phrase.casefold(), autojunk=False).ratio()
            if ratio > best:
                best, place = ratio, (start, end)
    return place


def _find_phrase(text: str, phrase: str) -> tuple[int, int] | None:
    """Vị trí của `phrase` trong `text`; cho phép khác vài chữ ở đuôi từ do chia cách, chia giống."""
    at = text.casefold().find(phrase.casefold())
    if at >= 0 and len(text) == len(text.casefold()):
        return at, at + len(phrase)
    if place := _similar_words(text, phrase):
        return place
    match = SequenceMatcher(None, text.casefold(), phrase.casefold(), autojunk=False).find_longest_match()
    if match.size < max(4, len(phrase) * 0.6) or len(text) != len(text.casefold()):
        return None
    start, end = match.a, match.a + match.size
    # Chỉ lấy trọn từ
    while start > 0 and _in_word(text[start - 1]) and _in_word(text[start]):
        start -= 1
    while end < len(text) and _in_word(text[end - 1]) and _in_word(text[end]):
        end += 1
    while start < end and not _in_word(text[start]):
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if end - start <= len(phrase) * 1.5 else None


def mark_phrases(text: str, phrases: list[str], numbers: list[int]) -> str:
    """Bọc lại thẻ đậm quanh từng cụm đã dịch riêng, nếu tìm thấy cụm đó trong bản dịch."""
    if "<r" in text:
        return text
    found: list[tuple[int, int, int]] = []
    for phrase, number in zip(phrases, numbers):
        place = _find_phrase(text, phrase.strip().rstrip(".。।។")) if phrase.strip() else None
        if place and not any(place[0] < end and start < place[1] for start, end, _ in found):
            found.append((*place, number))
    for start, end, number in sorted(found, reverse=True):
        text = f"{text[:start]}<r{number}>{text[start:end]}</r{number}>{text[end:]}"
    return text
