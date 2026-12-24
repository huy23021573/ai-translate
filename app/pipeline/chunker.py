"""Format preservation (mask/unmask) and smart chunking with sliding context window.

Protects:
- Fenced code blocks (` ```...``` `)
- Inline code (`` `...` ``)
- Template variables (`{{var}}`, `${var}`)
- HTML tags (`<b>`, `</a>`, `<br/>`, ...)
- URLs (`https://...`, `http://...`)

Splits long texts cleanly by paragraph -> line -> sentence (supporting both Latin
`.`/`!`/`?` and CJK `。`/`！`/`？`), never splitting inside fenced code blocks or
mid-sentence when a sentence fits within `max_chars`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Matches protected segments in priority order (fenced code blocks first).
_PROTECTED_RE = re.compile(
    r"(?P<fenced>```[\s\S]*?```)"
    r"|(?P<inline>`[^`\n]+`)"
    r"|(?P<template>\{\{[^{}]+\}\}|\$\{[^{}]+\})"
    r"|(?P<url>https?://[^\s<>)\]]+)"
    r"|(?P<html></?[a-zA-Z][a-zA-Z0-9\-]*(?:\s+[^<>]*)?/?>)"
)

# Sentence boundary matcher supporting English and CJK punctuation.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+|(?<=[。！？])(?=\S)")


@dataclass(slots=True)
class MaskedDocument:
    text: str
    placeholders: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class TextChunk:
    index: int
    text: str
    previous_context: str | None = None
    is_code_only: bool = False
    # Whitespace between the previous chunk and this one in the source text
    separator: str = ""
    lang: str = ""
    is_passthrough: bool = False
    is_reference: bool = False


def mask_protected_tokens(text: str) -> MaskedDocument:
    """Replace code blocks, inline code, template vars, URLs, and HTML tags with placeholders.

    Useful for NMT engines that might otherwise translate variable names or break markup.
    """
    placeholders: dict[str, str] = {}
    counter = 0

    def _repl(match: re.Match[str]) -> str:
        nonlocal counter
        token = f"__FMT_{counter}__"
        counter += 1
        placeholders[token] = match.group(0)
        return token

    masked = _PROTECTED_RE.sub(_repl, text)
    return MaskedDocument(text=masked, placeholders=placeholders)


def unmask_protected_tokens(text: str, placeholders: dict[str, str]) -> str:
    """Restore placeholders back to their original formatted content."""
    restored = text
    for token, original in placeholders.items():
        restored = restored.replace(token, original)
    return restored


def extract_protected_fragments(text: str) -> list[str]:
    """Return list of all protected fragments (code blocks, `{{var}}`, URLs, HTML tags)."""
    return [match.group(0) for match in _PROTECTED_RE.finditer(text)]


def split_sentences(text: str) -> list[str]:
    """Split text into sentences for EN and CJK while keeping delimiters attached."""
    stripped = text.strip()
    if not stripped:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(stripped) if p.strip()]
    return parts


def extract_tail_sentences(text: str, count: int = 3) -> str:
    """Extract the last `count` sentences from a chunk for sliding window context."""
    if count <= 0 or not text.strip():
        return ""
    # Exclude fenced code blocks from context tail to keep prompt compact.
    without_code = re.sub(r"```[\s\S]*?```", " ", text).strip()
    sentences = split_sentences(without_code)
    if not sentences:
        return ""
    return " ".join(sentences[-count:])


def _split_into_atomic_blocks(text: str) -> list[str]:
    """Split text by paragraphs while keeping every fenced code block intact."""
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
    """Break an oversized paragraph by lines, then by sentence, never mid-sentence unless unavoidable."""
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


def _split_by_sentences(text: str, max_chars: int) -> list[str]:
    sentences = split_sentences(text)
    if len(sentences) <= 1:
        if len(text) <= max_chars:
            return [text]
        # Hard fallback: split on whitespace if a single sentence exceeds max_chars.
        words = text.split(" ")
        if len(words) <= 1:
            return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]
        pieces: list[str] = []
        buf = ""
        for word in words:
            if not buf:
                buf = word
            elif len(buf) + 1 + len(word) <= max_chars:
                buf = f"{buf} {word}"
            else:
                pieces.append(buf)
                buf = word
        if buf:
            pieces.append(buf)
        return pieces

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
    """Map pieces back to `(separator, exact source text)` so line breaks are never altered."""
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
    """Chunk text intelligently with sliding `previous_context` and code preservation."""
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
            # Flush prose buffer, then attach code block if small or keep standalone if huge.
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
