"""Split mixed-language text into same-language runs so each part is translated from its real language."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.models.schemas import DetectedLang
from app.pipeline.chunker import TextChunk, extract_tail_sentences, smart_chunk_text
from app.pipeline.lang_detect import (
    is_already_in_target,
    is_language_neutral,
    resolve_segment_language,
)

CJK_LANGS = frozenset({"ja", "ko", "zh-CN", "zh-TW"})

_FENCE_OR_LINE_RE = re.compile(r"```[\s\S]*?```|[^\n]*\n|[^\n]+")
_SENTENCE_GAP_RE = re.compile(r"(?<=[.!?。！？])\s+|(?<=[。！？])(?=\S)")


@dataclass(slots=True)
class LanguageRun:
    lang: DetectedLang
    start: int
    end: int


def split_language_runs(text: str, dominant: DetectedLang) -> list[LanguageRun]:
    """Return contiguous runs covering `text`; neutral parts join the neighbouring run."""
    runs: list[LanguageRun] = []
    leading_neutral = False

    def _add(start: int, end: int) -> None:
        nonlocal leading_neutral
        unit = text[start:end]
        neutral = is_language_neutral(unit)
        lang = dominant if neutral else resolve_segment_language(unit, dominant)
        if not runs:
            runs.append(LanguageRun(lang, start, end))
            leading_neutral = neutral
            return
        last = runs[-1]
        if neutral or lang == last.lang or leading_neutral:
            if leading_neutral and not neutral:
                last.lang = lang
                leading_neutral = False
            last.end = end
        else:
            runs.append(LanguageRun(lang, start, end))

    for match in _FENCE_OR_LINE_RE.finditer(text):
        start, end = match.span()
        if match.group(0).startswith("```"):
            _add(start, end)
            continue
        cursor = start
        for gap in _SENTENCE_GAP_RE.finditer(match.group(0)):
            cut = start + gap.end()
            if cursor < cut < end:
                _add(cursor, cut)
                cursor = cut
        if cursor < end:
            _add(cursor, end)
    return runs


def _join_separator(gap: str, target_lang: str) -> str:
    if "\n" in gap:
        return gap
    return "" if target_lang in {"ja", "zh-CN", "zh-TW"} else " "


def plan_chunks(
    text: str,
    *,
    dominant: DetectedLang,
    target_lang: str,
    max_chars: int,
    max_chars_cjk: int,
    context_sentences: int,
) -> list[TextChunk]:
    """Chunk `text` per language run, recording each chunk's language and original separator."""
    stripped = text.strip()
    runs = split_language_runs(stripped, dominant)
    has_foreign_run = any(run.lang != target_lang for run in runs)
    planned: list[TextChunk] = []
    previous_run_text = ""
    pending_gap = ""

    for run in runs:
        run_text = stripped[run.start : run.end]
        uses_cjk = run.lang in CJK_LANGS or target_lang in CJK_LANGS
        lang = run.lang
        passthrough = False
        if lang == target_lang and has_foreign_run:
            passthrough = is_already_in_target(run_text, target_lang)
            if not passthrough:
                lang = dominant

        for chunk in smart_chunk_text(
            run_text,
            max_chars=max_chars_cjk if uses_cjk else max_chars,
            context_sentences=context_sentences,
        ):
            gap = pending_gap + chunk.separator
            pending_gap = ""
            chunk.separator = _join_separator(gap, target_lang) if planned else ""
            if not chunk.previous_context and previous_run_text and not chunk.is_code_only:
                chunk.previous_context = (
                    extract_tail_sentences(previous_run_text, context_sentences) or None
                )
            chunk.index = len(planned)
            chunk.lang = lang
            chunk.is_passthrough = passthrough or chunk.is_code_only
            planned.append(chunk)
        pending_gap += run_text[len(run_text.rstrip()) :]
        previous_run_text = run_text
    return planned
