"""Giữ định dạng và chia văn bản thành từng phần, có kèm ngữ cảnh của phần trước.

Những gì được bảo vệ:
- Khối code (` ```...``` `)
- Code trong câu (`` `...` ``)
- Biến mẫu (`{{var}}`, `${var}`)
- Thẻ HTML (`<b>`, `</a>`, `<br/>`, ...)
- URL (`https://...`, `http://...`)

Văn bản dài được chia theo đoạn -> dòng -> câu (nhận cả dấu câu Latin `.`/`!`/`?`
và CJK `。`/`！`/`？`), không bao giờ cắt giữa khối code, cũng không cắt giữa câu
khi câu còn vừa `max_chars`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Khớp các phần được bảo vệ theo thứ tự ưu tiên (khối code trước).
_PROTECTED_RE = re.compile(
    r"(?P<fenced>```[\s\S]*?```)"
    r"|(?P<inline>`[^`\n]+`)"
    r"|(?P<template>\{\{[^{}]+\}\}|\$\{[^{}]+\})"
    r"|(?P<url>https?://[^\s<>)\]]+)"
    r"|(?P<html></?[a-zA-Z][a-zA-Z0-9\-]*(?:\s+[^<>]*)?/?>)"
)

# Tìm ranh giới câu theo dấu câu tiếng Anh và CJK.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？।។؟۔])\s+|(?<=[。！？])(?=\S)")
# Dấu phẩy trong số như `1,250` không phải chỗ ngắt
_CLAUSE_END_RE = re.compile(r"[,;:،؛](?=\s)|[，、；：]")
_MAX_WHOLE_SENTENCE = 900


@dataclass(slots=True)
class TextChunk:
    index: int
    text: str
    previous_context: str | None = None
    is_code_only: bool = False
    # Khoảng trắng giữa phần trước và phần này trong văn bản gốc
    separator: str = ""
    lang: str = ""
    is_passthrough: bool = False
    is_reference: bool = False


def extract_protected_fragments(text: str) -> list[str]:
    """Trả về mọi phần được bảo vệ (khối code, `{{var}}`, URL, thẻ HTML)."""
    return [match.group(0) for match in _PROTECTED_RE.finditer(text)]


def split_sentences(text: str) -> list[str]:
    """Tách văn bản thành câu cho tiếng Anh và CJK, giữ dấu câu đi kèm."""
    stripped = text.strip()
    if not stripped:
        return []
    return [p.strip() for p in _SENTENCE_SPLIT_RE.split(stripped) if p.strip()]


def extract_tail_sentences(text: str, count: int = 3) -> str:
    """Lấy `count` câu cuối của một phần để làm ngữ cảnh cho phần sau."""
    if count <= 0 or not text.strip():
        return ""
    # Bỏ khối code khỏi ngữ cảnh để prompt gọn.
    without_code = re.sub(r"```[\s\S]*?```", " ", text).strip()
    sentences = split_sentences(without_code)
    if not sentences:
        return ""
    return " ".join(sentences[-count:])


def _split_into_atomic_blocks(text: str) -> list[str]:
    """Tách văn bản theo đoạn, giữ nguyên vẹn từng khối code."""
    segments: list[str] = []
    fenced_re = re.compile(r"(```[\s\S]*?```)")
    pos = 0
    for match in fenced_re.finditer(text):
        before = text[pos : match.start()]
        if before.strip():
            for para in re.split(r"\n{2,}", before):
                if para.strip():
                    segments.append(para.strip())
        segments.append(match.group(0))
        pos = match.end()
    after = text[pos:]
    if after.strip():
        for para in re.split(r"\n{2,}", after):
            if para.strip():
                segments.append(para.strip())
    return segments


def _split_oversized_paragraph(para: str, max_chars: int) -> list[str]:
    """Chia đoạn quá dài theo dòng, rồi theo câu; chỉ cắt giữa câu khi không còn cách nào khác."""
    if len(para) <= max_chars:
        return [para]

    lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
    if len(lines) > 1:
        grouped: list[str] = []
        current = ""
        for line in lines:
            if len(line) > max_chars:
                if current:
                    grouped.append(current)
                    current = ""
                grouped.extend(_split_by_sentences(line, max_chars))
            elif not current:
                current = line
            elif len(current) + 1 + len(line) <= max_chars:
                current = f"{current}\n{line}"
            else:
                grouped.append(current)
                current = line
        if current:
            grouped.append(current)
        return grouped

    return _split_by_sentences(para, max_chars)


def _split_at_clauses(text: str, max_chars: int) -> list[str]:
    """Cách cuối cùng: cắt câu quá dài ở dấu phẩy, chấm phẩy; không có thì ở khoảng trắng."""
    pieces: list[str] = []
    rest = text.strip()
    while len(rest) > max_chars:
        window = rest[: max_chars + 1]
        cuts = [m.end() for m in _CLAUSE_END_RE.finditer(window) if m.end() > max_chars * 0.4]
        at = cuts[-1] if cuts else window.rfind(" ")
        if not 0 < at <= max_chars:
            at = max_chars
        pieces.append(rest[:at].strip())
        rest = rest[at:].strip()
    return [*pieces, rest] if rest else pieces


def _split_by_sentences(text: str, max_chars: int) -> list[str]:
    sentences = split_sentences(text)
    if len(sentences) <= 1:
        # Một câu bị cắt đôi thì phần đuôi được dịch rời rồi dán vào cuối, nên cho phép dài hơn giới hạn
        if len(text) <= max(max_chars, min(max_chars * 3, _MAX_WHOLE_SENTENCE)):
            return [text]
        return _split_at_clauses(text, max_chars)

    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if not current:
            current = sent
        elif len(current) + 1 + len(sent) <= max_chars:
            current = f"{current} {sent}"
        else:
            chunks.append(current)
            current = sent
    if current:
        chunks.append(current)
    return chunks


def _is_single_fence(text: str) -> bool:
    return text.startswith("```") and text.endswith("```") and text.count("```") == 2


def _restore_source_spans(source: str, pieces: list[str]) -> list[tuple[str, str]]:
    """Khớp các mảnh về `(khoảng cách, chữ gốc chính xác)` để không làm đổi chỗ xuống dòng."""
    spans: list[tuple[str, str]] = []
    pos = 0
    for piece in pieces:
        remaining = sum(1 for ch in piece if not ch.isspace())
        gap_start = pos
        while pos < len(source) and source[pos].isspace():
            pos += 1
        start = pos
        while pos < len(source) and remaining:
            if not source[pos].isspace():
                remaining -= 1
            pos += 1
        spans.append((source[gap_start:start], source[start:pos]))
    return spans


def smart_chunk_text(
    text: str,
    *,
    max_chars: int = 2000,
    context_sentences: int = 3,
) -> list[TextChunk]:
    """Chia văn bản, kèm `previous_context` của phần trước và giữ nguyên code."""
    stripped = text.strip()
    if not stripped:
        return []

    if len(stripped) <= max_chars:
        is_code = _is_single_fence(stripped)
        return [TextChunk(index=0, text=stripped, previous_context=None, is_code_only=is_code)]

    blocks = _split_into_atomic_blocks(stripped)
    raw_chunks: list[str] = []
    current = ""

    for block in blocks:
        is_fenced = block.startswith("```") and block.endswith("```")
        if is_fenced:
            # Ghi phần văn đang chờ, rồi gắn khối code nếu nhỏ hoặc để riêng nếu quá lớn.
            if current and len(current) + 2 + len(block) <= max_chars:
                current = f"{current}\n\n{block}"
            else:
                if current:
                    raw_chunks.append(current)
                    current = ""
                raw_chunks.append(block)
            continue

        pieces = _split_oversized_paragraph(block, max_chars)
        for piece in pieces:
            if not current:
                current = piece
            elif len(current) + 2 + len(piece) <= max_chars:
                current = f"{current}\n\n{piece}"
            else:
                raw_chunks.append(current)
                current = piece

    if current:
        raw_chunks.append(current)

    chunks: list[TextChunk] = []
    prev_prose = ""
    for idx, (separator, content) in enumerate(_restore_source_spans(stripped, raw_chunks)):
        is_code_only = _is_single_fence(content)
        prev_context = (
            extract_tail_sentences(prev_prose, context_sentences)
            if (idx > 0 and prev_prose and not is_code_only)
            else None
        )
        chunks.append(
            TextChunk(
                index=idx,
                text=content,
                previous_context=prev_context or None,
                is_code_only=is_code_only,
                separator=separator,
            )
        )
        if not is_code_only:
            prev_prose = content

    return chunks
