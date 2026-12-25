"""Batched segment translator for layout-preserving PDF & DOCX translation.

Key guarantees:
1. Whole-document privacy scan upfront: if ANY page/paragraph triggers `PIIGuard`
   or `mode == "internal"`, the ENTIRE file is locked to internal providers only.
2. Deduplicates repeated headers/footers/labels across pages and checks Translation Memory.
3. Groups segments into `<seg id="N">...</seg>` batches for high throughput & consistent context,
   with automatic per-segment fallback via `TranslationService` if any tag is missing or leaks script.
"""

from __future__ import annotations

import asyncio
import functools
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from app.documents.inline_math import MATH_TOKEN_RE
from app.models.schemas import (
    DetectedLang,
    PrivacyLevel,
    SourceLang,
    TargetLang,
    TranslateRequest,
    TranslationMode,
)
from app.pipeline.academic import (
    capitalize_heading,
    gloss_first_grounding,
    is_academic,
    is_english_label,
    missing_numbers,
    reference_flags,
    vietnamese_number_style,
    with_academic_terms,
)
from app.pipeline.cache import CachedTranslation, build_cache_key
from app.pipeline.glossary import Glossary
from app.pipeline.lang_detect import (
    is_already_in_target,
    resolve_segment_language,
    resolve_source_language,
)
from app.pipeline.lang_runs import CJK_LANGS, split_language_runs
from app.pipeline.postprocess import (
    clean_translation_output,
    find_leaked_source_segments,
    find_untranslated_lines,
    has_broken_formulas,
    looks_truncated,
)
from app.pipeline.service import TranslationService
from app.prompts.translation_prompt import LANG_LABELS, is_translategemma_model
from app.providers.base import AllProvidersFailedError, ProviderRequest
from app.routing.router import RoutingDecision

_SEG_TAG_RE = re.compile(r'<seg\s+id=["\']?(\d+)["\']?\s*>([\s\S]*?)</seg>', re.IGNORECASE)
# Inline run tags `<r0>...</r0>` used by DOCX inline style preservation
_INLINE_TAG_STRIP_RE = re.compile(r"</?r\d+>")
# Strings with no letters at all (numbers, dates, symbols, currencies) or pure URLs
_PURE_URL_OR_EMAIL_RE = re.compile(
    r"^(?:https?://\S+|[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})$"
)

ProgressCallback = Callable[[int, int, str], Awaitable[None] | None]


def is_translatable_segment(text: str) -> bool:
    """Return True if segment contains actual human language letters worth translating."""
    stripped = MATH_TOKEN_RE.sub("", _INLINE_TAG_STRIP_RE.sub("", text)).strip()
    if not stripped:
        return False
    if _PURE_URL_OR_EMAIL_RE.match(stripped):
        return False
    if len(stripped) == 1 and stripped.isascii():
        return False  # Labels such as `A`, `B` in tables
    return any(ch.isalpha() for ch in stripped)


@dataclass(slots=True)
class BatchTranslationStats:
    detected_lang: DetectedLang
    actual_detected_lang: DetectedLang
    lang_mismatch: bool
    target_lang: TargetLang
    privacy_level: PrivacyLevel
    pii_detected: bool
    pii_types: list[str] = field(default_factory=list)
    provider_used: str = ""
    model_used: str = ""
    total_segments: int = 0
    unique_segments: int = 0
    cache_hits: int = 0
    fallback_triggered: bool = False
    academic: bool = False
    input_tokens: int = 0
    output_tokens: int = 0


def merge_stats(
    total: BatchTranslationStats | None, part: BatchTranslationStats
) -> BatchTranslationStats:
    """Add the figures of one translated part to those of the parts before it."""
    if total is None:
        return part
    total.provider_used = part.provider_used or total.provider_used
    total.model_used = part.model_used or total.model_used
    if part.privacy_level == "private":
        total.privacy_level = "private"
    total.pii_detected = total.pii_detected or part.pii_detected
    total.pii_types = list(dict.fromkeys([*total.pii_types, *part.pii_types]))
    total.fallback_triggered = total.fallback_triggered or part.fallback_triggered
    for name in ("total_segments", "unique_segments", "cache_hits", "input_tokens", "output_tokens"):
        setattr(total, name, getattr(total, name) + getattr(part, name))
    return total


@dataclass(slots=True)
class DocumentContext:
    """What the parts of one document share when they are translated one after another.

    `text` is the text of the WHOLE document: the privacy scan and the language detection use it
    before the first part is sent, so a later page can still lock the whole file to internal models.
    """

    text: str
    private: bool = False
    pii_types: list[str] = field(default_factory=list)
    language: tuple[DetectedLang, DetectedLang, bool] | None = None
    history: list[str] = field(default_factory=list)
    translations: dict[str, str] = field(default_factory=dict)
    grounding_glossed: bool = False


def _explain_document_lock(translate):
    """Add the PII types found in the whole document to a failure.

    Single segments are sent as already confidential, so their own errors do not know why.
    """

    @functools.wraps(translate)
    async def wrapper(self, segments, **options):
        try:
            return await translate(self, segments, **options)
        except AllProvidersFailedError as exc:
            context = options.get("context")
            if context is not None:
                exc.pii_types = list(context.pii_types)
            raise

    return wrapper


class BatchSegmentTranslator:
    """Translates a list of document text segments while preserving structure tags."""

    def __init__(self, service: TranslationService) -> None:
        self.service = service

    async def _notify(
        self,
        cb: ProgressCallback | None,
        done: int,
        total: int,
        stage: str,
    ) -> None:
        if cb is None:
            return
        res = cb(done, total, stage)
        if asyncio.iscoroutine(res):
            await res

    def _build_batches(
        self, items: list[tuple[int, str]], *, is_cjk: bool
    ) -> list[list[tuple[int, str]]]:
        max_items = 8 if is_cjk else 14
        max_chars = 550 if is_cjk else 1600
        batches: list[list[tuple[int, str]]] = []
        current: list[tuple[int, str]] = []
        current_chars = 0

        for idx, text in items:
            t_len = len(text)
            if current and (
                len(current) >= max_items or current_chars + t_len > max_chars
            ):
                batches.append(current)
                current = []
                current_chars = 0
            current.append((idx, text))
            current_chars += t_len

        if current:
            batches.append(current)
        return batches

    async def _call_batch_provider(
        self,
        *,
        batch: list[tuple[int, str]],
        decision: RoutingDecision,
        source_lang: str,
        target_lang: str,
        tone: str,
        glossary_section: str,
        preferred_model: str | None = None,
        previous_context: str | None = None,
        strict_terms: dict[str, str] | None = None,
        strict_dnt: list[str] | None = None,
    ) -> tuple[dict[int, str], str, str, bool, int, int]:
        """Translate one batch of `(idx, text)` using `<seg id="idx">...</seg>` XML protocol."""
        target_label = LANG_LABELS.get(target_lang, target_lang)
        batch_instruction = (
            "ĐỊNH DẠNG ĐẦU RA BẮT BUỘC CHO DỊCH TÀI LIỆU:\n"
            f"- Mỗi đoạn nguồn nằm trong thẻ `<seg id=\"N\">...</seg>`. Hãy dịch từng đoạn sang {target_label} "
            "và trả về ĐÚNG các thẻ `<seg id=\"N\">bản dịch</seg>` tương ứng theo đúng thứ tự `id`.\n"
            "- KHÔNG gộp thẻ, KHÔNG bỏ sót thẻ nào, KHÔNG thêm bất kỳ lời dẫn hay giải thích nào ngoài các thẻ `<seg>`.\n"
            "- Nếu bên trong đoạn có thẻ định dạng inline như `<r0>...</r0>`, `<r1>...</r1>`, hãy giữ nguyên cặp thẻ đó bao quanh từ tương ứng sau khi dịch."
        )
        # The instruction goes in the system prompt only: `text` must hold nothing but source content.
        full_user = "\n".join(f'<seg id="{idx}">{txt}</seg>' for idx, txt in batch)

        # Reuse service's privacy-enforced fallback executor via a thin wrapper prompt
        candidates = self.service.router.assert_safe_candidates(decision)
        if not candidates:
            scope = "internal" if decision.is_private else "available"
            raise AllProvidersFailedError(
                f"No {scope} providers available.",
                is_private=decision.is_private,
                errors=["no_healthy_candidates"],
            )

        provider_req = ProviderRequest(
            text=full_user,
            source_lang=source_lang,
            target_lang=target_lang,
            tone=tone,
            glossary_section=glossary_section,
            previous_context=previous_context,
            retry_note=batch_instruction,
            preferred_model=preferred_model if decision.is_private else None,
            # Used when the provider falls back to TranslateGemma, which ignores the glossary prompt
            strict_terms=strict_terms or {},
            strict_dnt=strict_dnt or [],
        )

        errors: list[str] = []
        causes: list[tuple[str, str]] = []
        for p_idx, provider in enumerate(candidates):
            if decision.is_private and not provider.is_internal:
                continue
            breaker = self.service.router.get_breaker(provider.name)
            try:
                res = await provider.translate(provider_req)
                breaker.record_success()
                parsed: dict[int, str] = {}
                for match in _SEG_TAG_RE.finditer(res.translated_text):
                    seg_id = int(match.group(1))
                    seg_val = match.group(2).strip()
                    parsed[seg_id] = seg_val
                return (
                    parsed,
                    res.provider_name,
                    res.model_name,
                    p_idx > 0,
                    res.input_tokens,
                    res.output_tokens,
                )
            except Exception as exc:
                breaker.record_failure()
                errors.append(f"{provider.name}:{exc}")
                causes.append((provider.name, getattr(exc, "reason", "unknown")))
                continue

        raise AllProvidersFailedError(
            "All permitted translation providers failed during document batch.",
            is_private=decision.is_private,
            errors=errors,
            causes=causes,
        )

    @_explain_document_lock
    async def translate_segments(
        self,
        segments: list[str],
        *,
        source_lang: SourceLang = "auto",
        target_lang: TargetLang = "vi",
        mode: TranslationMode = "public",
        internal_model: str | None = None,
        tone: str | None = None,
        is_confidential: bool = False,
        glossary: dict[str, str] | None = None,
        do_not_translate: list[str] | None = None,
        progress_cb: ProgressCallback | None = None,
        context: DocumentContext | None = None,
    ) -> tuple[list[str], BatchTranslationStats]:
        """Translate `segments` preserving 1-to-1 index correspondence.

        Pass the same `context` for every part of a document that is translated part by part.
        """
        plain_joined = "\n".join(
            _INLINE_TAG_STRIP_RE.sub("", s) for s in segments if s and s.strip()
        )
        language = context.language if context else None
        if language is None:
            document_text = context.text if context else plain_joined
            language = resolve_source_language(document_text or plain_joined or "Hello", source_lang)
            if context:
                context.language = language
        detected_lang, actual_lang, lang_mismatch = language
        effective_tone = (tone or "").strip() or self.service.settings.default_tone
        effective_base = (
            self.service.base_glossary
            if target_lang == "vi"
            else Glossary(
                terms={},
                do_not_translate=self.service.base_glossary.do_not_translate,
            )
        )
        academic = is_academic(tone, target_lang)
        effective_base = with_academic_terms(effective_base, tone, target_lang)
        merged_glossary = effective_base.merge(
            extra_terms=glossary or {},
            extra_dnt=do_not_translate or [],
        )
        allowed_terms = list(merged_glossary.do_not_translate) + list(
            merged_glossary.terms.values()
        )

        # Whole-document privacy firewall check upfront!
        if context and not context.history:
            whole = self.service.router.route(
                text=context.text, mode=mode, is_confidential=is_confidential
            )
            context.private = whole.is_private
            context.pii_types = list(whole.pii_scan.pii_types)
        decision = self.service.router.route(
            text=plain_joined,
            mode=mode,
            is_confidential=is_confidential or bool(context and context.private),
        )
        pii_types = list(decision.pii_scan.pii_types)
        if context:
            context.private = decision.is_private
            pii_types = list(dict.fromkeys([*context.pii_types, *pii_types]))
            context.pii_types = pii_types
        effective_mode: TranslationMode = "internal" if decision.is_private else "public"
        effective_internal_model = (
            self.service.resolve_internal_model(internal_model, tone)
            if decision.is_private
            else None
        )
        model_hint = effective_internal_model or ""

        # Deduplicate translatable segments while remembering original positions
        unique_list: list[str] = []
        unique_index_of: dict[str, int] = {}
        segment_to_unique: list[int | None] = []

        for seg in segments:
            if not is_translatable_segment(seg):
                segment_to_unique.append(None)
                continue
            key = seg.strip()
            u_idx = unique_index_of.get(key)
            if u_idx is None:
                u_idx = len(unique_list)
                unique_index_of[key] = u_idx
                unique_list.append(key)
            segment_to_unique.append(u_idx)

        stats = BatchTranslationStats(
            detected_lang=detected_lang,
            actual_detected_lang=actual_lang,
            lang_mismatch=lang_mismatch,
            target_lang=target_lang,
            privacy_level=decision.privacy_level,
            pii_detected=bool(pii_types),
            pii_types=pii_types,
            total_segments=len(segments),
            unique_segments=len(unique_list),
            academic=academic,
        )

        plain_segments = [_INLINE_TAG_STRIP_RE.sub("", s) for s in segments]
        history = context.history if context else []
        if context:
            context.history = [*history, *plain_segments]
        if not unique_list:
            return list(segments), stats

        translated_unique: dict[int, str] = {}
        pending: list[tuple[int, str]] = []

        def _segment_request(text: str, lang: DetectedLang, context: str = "") -> TranslateRequest:
            return TranslateRequest(
                text=text,
                source_lang=lang,
                target_lang=target_lang,
                mode=effective_mode,
                internal_model=effective_internal_model,
                tone=effective_tone,
                is_confidential=decision.is_private,
                glossary=glossary or {},
                do_not_translate=do_not_translate or [],
                document_context=context,
            )

        # The start of a paper (title, authors, abstract) tells the model what every batch is about
        paper_start = ""
        reference_unique: set[int] = set()
        earlier = [h.strip() for h in history if is_translatable_segment(h)]
        running_text = earlier + [_INLINE_TAG_STRIP_RE.sub("", t) for t in unique_list]
        if academic:
            paper_start = "\n".join(running_text[:12])[:800]
            flags = reference_flags([*history, *plain_segments])[len(history) :]
            body_unique = {u for u, f in zip(segment_to_unique, flags) if u is not None and not f}
            reference_unique = {
                u for u, f in zip(segment_to_unique, flags) if u is not None and f
            } - body_unique
            for u_idx in sorted(reference_unique):
                translated_unique[u_idx] = await self.service.translate_reference_titles(
                    unique_list[u_idx],
                    _segment_request(unique_list[u_idx], detected_lang),
                    is_private=decision.is_private,
                )

            if detected_lang in CJK_LANGS:
                for u_idx, u_text in enumerate(unique_list):
                    if is_english_label(_INLINE_TAG_STRIP_RE.sub("", u_text)):
                        translated_unique.setdefault(u_idx, u_text)

        def _context_for(u_idx: int) -> str:
            position = len(earlier) + u_idx
            recent = "\n".join(running_text[max(0, position - 2) : position])[-600:]
            if paper_start and position > 2:
                return f"[Phần đầu bài]\n{paper_start}\n[Đoạn ngay trước]\n{recent}"
            return recent

        if context:
            # Running headers and repeated labels read the same on every page
            for u_idx, u_text in enumerate(unique_list):
                if u_idx not in reference_unique and u_text in context.translations:
                    translated_unique.setdefault(u_idx, context.translations[u_text])

        # Each segment keeps its own source language; the document language only settles unclear ones
        segment_langs: list[DetectedLang] = []
        mixed_segments: set[int] = set()
        for u_idx, u_text in enumerate(unique_list):
            plain = _INLINE_TAG_STRIP_RE.sub("", u_text)
            segment_langs.append(resolve_segment_language(plain, detected_lang))
            if len({r.lang for r in split_language_runs(plain, detected_lang)}) > 1:
                mixed_segments.add(u_idx)
        if mixed_segments or any(lang != target_lang for lang in segment_langs):
            for u_idx, u_text in enumerate(unique_list):
                if u_idx in translated_unique:
                    continue
                if segment_langs[u_idx] != target_lang or u_idx in mixed_segments:
                    continue
                if is_already_in_target(_INLINE_TAG_STRIP_RE.sub("", u_text), target_lang):
                    translated_unique[u_idx] = u_text
                else:
                    segment_langs[u_idx] = detected_lang

        # Step 1: Check Translation Memory cache for each unique segment
        for u_idx, u_text in enumerate(unique_list):
            if u_idx in translated_unique:
                continue
            c_key = build_cache_key(
                text=u_text,
                source_lang=segment_langs[u_idx],
                target_lang=target_lang,
                tone=effective_tone,
                glossary_version=merged_glossary.version,
                privacy_level=decision.privacy_level,
                model_hint=model_hint,
            )
            cached = await self.service.cache.get(c_key)
            if cached is not None:
                translated_unique[u_idx] = cached.translated_text
                stats.cache_hits += 1
                stats.provider_used = stats.provider_used or cached.provider_used
                stats.model_used = stats.model_used or cached.model_used
            else:
                pending.append((u_idx, u_text))

        total_unique = len(unique_list)
        done_count = len(translated_unique)
        await self._notify(progress_cb, done_count, total_unique, "translating")

        # Determine if primary candidate is a dedicated TranslateGemma model
        candidates = self.service.router.assert_safe_candidates(decision)
        primary_resolved_model = ""
        if candidates:
            resolver = getattr(candidates[0], "resolve_model", None)
            primary_resolved_model = (
                str(resolver(effective_internal_model))
                if callable(resolver)
                else candidates[0].model_name
            )
        use_native_single_segment = (
            candidates
            and candidates[0].backend != "mock"
            and is_translategemma_model(primary_resolved_model)
        )

        if use_native_single_segment and pending:
            # Dedicated TranslateGemma path: skip `<seg>` XML batching and `<rN>` tags so
            # TranslateGemma receives 100% pure single-turn text payloads concurrently.
            sem = asyncio.Semaphore(4)

            async def _translate_one_tg(u_idx: int, raw_seg: str) -> None:
                nonlocal done_count
                clean_src = _INLINE_TAG_STRIP_RE.sub("", raw_seg).strip()
                async with sem:
                    single_resp = await self.service.translate(
                        _segment_request(clean_src or raw_seg, segment_langs[u_idx])
                    )
                translated_unique[u_idx] = single_resp.translated_text
                stats.provider_used = single_resp.provider_used
                stats.model_used = single_resp.model_used
                stats.fallback_triggered = (
                    stats.fallback_triggered or single_resp.fallback_triggered
                )
                stats.input_tokens += single_resp.input_tokens
                stats.output_tokens += single_resp.output_tokens
                done_count += 1
                await self._notify(progress_cb, done_count, total_unique, "translating")

            await asyncio.gather(*(_translate_one_tg(i, s) for i, s in pending))
            pending = []

        # Step 2: Batch translate remaining segments (for Qwen3 / Gemini / mock)
        by_lang: dict[DetectedLang, list[tuple[int, str]]] = {}
        for item in pending:
            by_lang.setdefault(segment_langs[item[0]], []).append(item)
        batches = [
            (lang, batch)
            for lang, items in by_lang.items()
            for batch in self._build_batches(
                items,
                # Hosted models handle whole paragraphs of a paper in one batch
                is_cjk=(lang in CJK_LANGS or target_lang in CJK_LANGS)
                and not (academic and not decision.is_private),
            )
        ]

        for batch_lang, batch in batches:
            batch_context = _context_for(batch[0][0])
            batch_plain = "\n".join(_INLINE_TAG_STRIP_RE.sub("", t) for _, t in batch)
            glossary_match = merged_glossary.filter_for_text(batch_plain)

            strict_terms, strict_dnt = self.service._build_strict_glossary_payload(
                glossary_match, do_not_translate or []
            )

            parsed_map: dict[int, str] = {}
            if len(batch) > 1:
                parsed_map, prov_name, mod_name, fb, in_tok, out_tok = (
                    await self._call_batch_provider(
                        batch=batch,
                        decision=decision,
                        source_lang=batch_lang,
                        target_lang=target_lang,
                        tone=effective_tone,
                        previous_context=batch_context or None,
                        strict_terms=strict_terms,
                        strict_dnt=strict_dnt,
                        glossary_section=glossary_match.format_prompt_section(),
                        preferred_model=effective_internal_model,
                    )
                )
                stats.provider_used = prov_name
                stats.model_used = mod_name
                stats.fallback_triggered = stats.fallback_triggered or fb
                stats.input_tokens += in_tok
                stats.output_tokens += out_tok

            # Validate every item in batch; fallback individually if missing or leaked script
            for u_idx, src_seg in batch:
                candidate = parsed_map.get(u_idx, "")
                cleaned = (
                    clean_translation_output(candidate, source_text=src_seg)
                    if candidate
                    else ""
                )
                plain_cleaned = _INLINE_TAG_STRIP_RE.sub("", cleaned)
                leaks = (
                    find_leaked_source_segments(
                        plain_cleaned,
                        source_lang=batch_lang,
                        target_lang=target_lang,
                        allowed_terms=allowed_terms,
                    )
                    if cleaned
                    else []
                )

                plain_src = _INLINE_TAG_STRIP_RE.sub("", src_seg)
                unfaithful = batch_lang != target_lang and bool(
                    find_untranslated_lines(
                        plain_src, plain_cleaned, allowed_terms=allowed_terms
                    )
                    or looks_truncated(plain_src, plain_cleaned, target_lang=target_lang)
                    or has_broken_formulas(plain_src, plain_cleaned)
                    or (academic and missing_numbers(plain_src, plain_cleaned))
                )

                if cleaned and not leaks and not unfaithful and u_idx not in mixed_segments:
                    translated_unique[u_idx] = cleaned
                    c_key = build_cache_key(
                        text=src_seg,
                        source_lang=batch_lang,
                        target_lang=target_lang,
                        tone=effective_tone,
                        glossary_version=merged_glossary.version,
                        privacy_level=decision.privacy_level,
                        model_hint=model_hint,
                    )
                    await self.service.cache.set(
                        c_key,
                        CachedTranslation(
                            translated_text=cleaned,
                            provider_used=stats.provider_used or "llm",
                            model_used=stats.model_used or "llm",
                            detected_lang=batch_lang,
                        ),
                    )
                else:
                    # Per-segment fallback using full TranslationService (includes 2-stage leak repair)
                    single_resp = await self.service.translate(
                        _segment_request(src_seg, batch_lang, _context_for(u_idx))
                    )
                    translated_unique[u_idx] = single_resp.translated_text
                    stats.provider_used = single_resp.provider_used
                    stats.model_used = single_resp.model_used
                    stats.fallback_triggered = (
                        stats.fallback_triggered or single_resp.fallback_triggered
                    )
                    stats.input_tokens += single_resp.input_tokens
                    stats.output_tokens += single_resp.output_tokens

                done_count += 1
                await self._notify(progress_cb, done_count, total_unique, "translating")

        if context:
            context.translations.update(
                (unique_list[u], text)
                for u, text in translated_unique.items()
                if u not in reference_unique
            )

        # Step 3: Reconstruct 1-to-1 translated list preserving leading/trailing whitespace
        final_segments: list[str] = []
        for idx, orig in enumerate(segments):
            u_idx = segment_to_unique[idx]
            if u_idx is None:
                final_segments.append(orig)
                continue
            translated_core = translated_unique.get(u_idx, orig.strip())
            leading_ws = orig[: len(orig) - len(orig.lstrip())]
            trailing_ws = orig[len(orig.rstrip()) :]
            final_segments.append(f"{leading_ws}{translated_core}{trailing_ws}")

        if academic:
            body_ids = [
                i for i, u in enumerate(segment_to_unique) if u is not None and u not in reference_unique
            ]
            glossed = [
                capitalize_heading(segments[i], vietnamese_number_style(final_segments[i]))
                for i in body_ids
            ]
            if not (context and context.grounding_glossed):
                glossed = gloss_first_grounding(glossed)
                if context:
                    context.grounding_glossed = any("grounding (gắn nghĩa)" in t for t in glossed)
            for i, text in zip(body_ids, glossed):
                final_segments[i] = text
        return final_segments, stats
