"""6-step Hybrid Translation Pipeline orchestrator (sync JSON & SSE streaming).

Steps:
1. Language Detection + Mismatch Detection (`auto` -> `en`, `ko`, `ja`, `zh-CN`, `zh-TW`)
2. Routing & Privacy Firewall (PII scan, confidential flag, Public vs Internal mode)
3. Translation Memory Cache lookup (keyed by text + lang + tone + glossary_version + privacy_level)
4. Format Preservation, Smart Chunking (smaller chunks for CJK + sliding `previous_context`) & Glossary Filtering
5. Provider Execution with Safe Fallback, Circuit Breaker, SSE Streaming & CJK-Leakage Auto-Retry
6. Post-processing (preamble & `<think>` cleanup, format integrity & CJK leak checks) + Cache write + Observability
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any

from app.core.config import Settings
from app.core.observability import MetricsCollector, log_translation_event
from app.models.schemas import DetectedLang, TranslateRequest, TranslateResponse
from app.pipeline.academic import (
    ACADEMIC_CJK_CHUNK_CHARS,
    find_cjk_reference_titles,
    gloss_first_grounding,
    is_academic,
    missing_numbers,
    split_reference_sections,
    vietnamese_number_style,
    with_academic_terms,
)
from app.pipeline.cache import CachedTranslation, TranslationCache, build_cache_key
from app.pipeline.chunker import TextChunk
from app.pipeline.glossary import Glossary, GlossaryMatch, filter_safe_default_dnt
from app.pipeline.lang_detect import resolve_segment_language, resolve_source_language
from app.pipeline.lang_runs import plan_chunks
from app.prompts.translation_prompt import is_translategemma_model
from app.pipeline.postprocess import (
    build_fidelity_retry_note,
    build_leak_retry_note,
    check_format_integrity,
    clean_translation_output,
    find_leaked_source_segments,
    find_sentences_with_leaks,
    find_untranslated_lines,
    has_broken_formulas,
    looks_truncated,
    replace_leaked_segment_cleanly,
)
from app.providers.base import (
    AllProvidersFailedError,
    ProviderError,
    ProviderRequest,
    ProviderResult,
    TranslationProvider,
)
from app.providers.failure_message import describe_failure
from app.routing.router import RoutingDecision, TranslationRouter


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


class TranslationService:
    """Orchestrates the full 2-mode hybrid translation pipeline."""

    def __init__(
        self,
        *,
        settings: Settings,
        router: TranslationRouter,
        cache: TranslationCache,
        base_glossary: Glossary,
        metrics: MetricsCollector,
    ) -> None:
        self.settings = settings
        self.router = router
        self.cache = cache
        self.base_glossary = base_glossary
        self.metrics = metrics

    def _prepare_context(
        self, request: TranslateRequest
    ) -> tuple[DetectedLang, DetectedLang, bool, str, Glossary, Any, RoutingDecision]:
        detected_lang, actual_lang, lang_mismatch = resolve_source_language(
            request.text, request.source_lang
        )
        effective_tone = (request.tone or "").strip() or self.settings.default_tone
        # Base default glossary has Vietnamese target terms; only merge its `terms` when translating into `vi`
        effective_base = (
            self.base_glossary
            if request.target_lang == "vi"
            else Glossary(terms={}, do_not_translate=self.base_glossary.do_not_translate)
        )
        effective_base = with_academic_terms(
            effective_base, request.tone, request.target_lang
        )
        merged_glossary = effective_base.merge(
            extra_terms=request.glossary,
            extra_dnt=request.do_not_translate,
        )
        glossary_match = merged_glossary.filter_for_text(request.text)
        decision = self.router.route(
            text=request.text,
            mode=request.mode,
            is_confidential=request.is_confidential,
        )
        return (
            detected_lang,
            actual_lang,
            lang_mismatch,
            effective_tone,
            merged_glossary,
            glossary_match,
            decision,
        )

    def resolve_internal_model(self, requested: str | None, tone: str | None) -> str | None:
        """Academic rules need an instruction-following model; TranslateGemma takes no rules."""
        cleaned = (requested or "").strip()
        if cleaned or not is_academic(tone):
            return cleaned or None
        provider = self.router.providers.get("internal_llm")
        models = getattr(provider, "available_models", None) or []
        return next((m for m in models if not is_translategemma_model(m)), None)

    async def translate_reference_titles(
        self, text: str, request: TranslateRequest, *, is_private: bool
    ) -> str:
        """Keep a reference list verbatim, adding `[translation]` after each CJK title."""
        titles = list(dict.fromkeys(find_cjk_reference_titles(text)))
        limit = asyncio.Semaphore(4)

        async def _one(title: str) -> str:
            async with limit:
                try:
                    response = await self.translate(
                        request.model_copy(
                            update={
                                "text": title,
                                "source_lang": "auto",
                                "mode": "internal" if is_private else "public",
                                "is_confidential": is_private,
                                "document_context": "",
                            }
                        )
                    )
                except AllProvidersFailedError:
                    return ""
                return " ".join(response.translated_text.split())

        for title, translated in zip(titles, await asyncio.gather(*map(_one, titles))):
            if translated:
                text = text.replace(title, f"{title} [{translated}]", 1)
        return text

    @staticmethod
    def _finalize_text(text: str, request: TranslateRequest) -> str:
        # Document segments are glossed once per document by the batch translator
        if request.document_context is None and is_academic(request.tone, request.target_lang):
            parts = [
                part if is_ref else vietnamese_number_style(part)
                for is_ref, part in split_reference_sections(text)
            ]
            return "".join(gloss_first_grounding(parts))
        return text

    def _plan_chunks(
        self, request: TranslateRequest, detected_lang: DetectedLang, *, is_private: bool
    ) -> tuple[list[TextChunk], str]:
        """Return language-aware chunks and the source language to use for leak checks."""
        chunking = self.settings.chunking
        academic = is_academic(request.tone, request.target_lang)
        max_chars_cjk = chunking.max_chars_cjk
        if academic and not is_private:
            max_chars_cjk = max(max_chars_cjk, ACADEMIC_CJK_CHUNK_CHARS)

        chunks: list[TextChunk] = []
        gap = ""
        sections = (
            split_reference_sections(request.text) if academic else [(False, request.text)]
        )
        for is_reference, section in sections:
            body = section.strip()
            if not body:
                gap += section
                continue
            if is_reference:
                planned = [
                    TextChunk(
                        index=0, text=body, lang=detected_lang,
                        is_passthrough=True, is_reference=True,
                    )
                ]
            else:
                planned = plan_chunks(
                    body,
                    dominant=detected_lang,
                    target_lang=request.target_lang,
                    max_chars=chunking.max_chars,
                    max_chars_cjk=max_chars_cjk,
                    context_sentences=chunking.context_sentences,
                )
            if chunks:
                planned[0].separator = gap + section[: len(section) - len(section.lstrip())]
            gap = section[len(section.rstrip()) :]
            chunks.extend(planned)
        for index, chunk in enumerate(chunks):
            chunk.index = index
        if chunks and request.document_context and not chunks[0].previous_context:
            chunks[0].previous_context = request.document_context
        leak_lang = detected_lang
        if leak_lang == request.target_lang:
            leak_lang = next(
                (c.lang for c in chunks if c.lang != request.target_lang), leak_lang
            )
        return chunks, leak_lang

    async def _maybe_retry_unfaithful(
        self,
        *,
        cleaned_translation: str,
        base_request: ProviderRequest,
        decision: RoutingDecision,
        provider: TranslationProvider,
        allowed_terms: list[str],
    ) -> tuple[str, int, int]:
        """Retry once when prose was left untranslated or a large part is missing."""
        if base_request.source_lang == base_request.target_lang or (
            decision.is_private and not provider.is_internal
        ):
            return cleaned_translation, 0, 0

        academic = is_academic(base_request.tone, base_request.target_lang)

        def _lost_numbers(candidate: str) -> list[str]:
            return missing_numbers(base_request.text, candidate) if academic else []

        def _problems(candidate: str) -> int:
            return int(has_broken_formulas(base_request.text, candidate)) + len(
                _lost_numbers(candidate)
            ) + len(
                find_untranslated_lines(
                    base_request.text, candidate, allowed_terms=allowed_terms
                )
            ) + int(
                looks_truncated(
                    base_request.text, candidate, target_lang=base_request.target_lang
                )
            )

        before = _problems(cleaned_translation)
        if not before:
            return cleaned_translation, 0, 0
        try:
            result = await provider.translate(
                replace(
                    base_request,
                    retry_note=build_fidelity_retry_note(
                        base_request.target_lang, _lost_numbers(cleaned_translation)
                    ),
                    temperature_override=0.3,
                )
            )
        except Exception:
            return cleaned_translation, 0, 0
        retried = clean_translation_output(
            result.translated_text, source_text=base_request.text
        )
        better = bool(retried) and _problems(retried) < before
        return (
            retried if better else cleaned_translation,
            result.input_tokens,
            result.output_tokens,
        )

    @staticmethod
    def _resolve_active_model_name(
        provider: TranslationProvider, preferred_model: str | None
    ) -> str:
        resolver = getattr(provider, "resolve_model", None)
        if callable(resolver):
            return str(resolver(preferred_model))
        return provider.model_name

    @staticmethod
    def _build_strict_glossary_payload(
        chunk_glossary: GlossaryMatch, explicit_user_dnt: list[str]
    ) -> tuple[dict[str, str], list[str]]:
        return (
            dict(chunk_glossary.terms),
            filter_safe_default_dnt(chunk_glossary.do_not_translate, explicit_user_dnt),
        )

    async def _execute_with_fallback(
        self,
        *,
        decision: RoutingDecision,
        provider_request: ProviderRequest,
    ) -> tuple[ProviderResult, TranslationProvider, bool, str | None]:
        candidates = self.router.assert_safe_candidates(decision)
        if not candidates:
            scope = "internal" if decision.is_private else "available"
            raise AllProvidersFailedError(
                f"No {scope} translation providers available for request.",
                is_private=decision.is_private,
                errors=["no_healthy_candidates"],
                pii_types=decision.pii_scan.pii_types,
            )

        errors: list[str] = []
        causes: list[tuple[str, str]] = []
        primary_name = candidates[0].name
        for idx, provider in enumerate(candidates):
            # Defense-in-depth check before every single outbound call.
            if decision.is_private and not provider.is_internal:
                errors.append(f"{provider.name}:blocked_by_privacy_firewall")
                continue
            breaker = self.router.get_breaker(provider.name)
            try:
                result = await provider.translate(provider_request)
                breaker.record_success()
                fallback_triggered = idx > 0
                return (
                    result,
                    provider,
                    fallback_triggered,
                    primary_name if fallback_triggered else None,
                )
            except ProviderError as exc:
                breaker.record_failure()
                errors.append(f"{provider.name}:{exc}")
                causes.append((provider.name, exc.reason))
            except Exception as exc:
                breaker.record_failure()
                errors.append(f"{provider.name}:{type(exc).__name__}")
                causes.append((provider.name, "unknown"))

        raise AllProvidersFailedError(
            "All permitted translation providers failed.",
            is_private=decision.is_private,
            errors=errors,
            causes=causes,
            pii_types=decision.pii_scan.pii_types,
        )

    async def _maybe_repair_cjk_leakage(
        self,
        *,
        chunk_text: str,
        cleaned_translation: str,
        base_request: ProviderRequest,
        decision: RoutingDecision,
        provider: TranslationProvider,
        allowed_cjk_terms: list[str],
    ) -> tuple[str, bool, int, int]:
        """Repair leaked CJK fragments via targeted sentence-level post-editing.

        Repairs ONLY the affected sentence(s) in Vietnamese context (fast & avoids
        re-triggering CJK token attraction from long source passages).
        Returns `(final_chunk_text, repaired_flag, extra_in_tokens, extra_out_tokens)`.
        """
        if decision.is_private and not provider.is_internal:
            return cleaned_translation, False, 0, 0

        broken_sentences = find_sentences_with_leaks(
            cleaned_translation,
            source_lang=base_request.source_lang,
            target_lang=base_request.target_lang,
            allowed_terms=allowed_cjk_terms,
        )
        if not broken_sentences:
            return cleaned_translation, False, 0, 0

        updated = cleaned_translation
        repaired_any = False
        extra_in = 0
        extra_out = 0

        active_model = self._resolve_active_model_name(
            provider, base_request.preferred_model
        )
        use_tg_mode = is_translategemma_model(active_model)

        for broken_sent, leaks in broken_sentences:
            current_sent = broken_sent
            remaining_leaks = leaks

            # Stage 1: Targeted sentence-level post-edit (for instruction LLMs like Qwen/Gemini;
            # skipped for TranslateGemma which translates pure source phrases directly in Stage 2).
            if not use_tg_mode:
                retry_req = ProviderRequest(
                    text=broken_sent,
                    source_lang=base_request.source_lang,
                    target_lang=base_request.target_lang,
                    tone=base_request.tone,
                    glossary_section=base_request.glossary_section,
                    previous_context=None,
                    retry_note=build_leak_retry_note(
                        leaks, target_lang=base_request.target_lang
                    ),
                    temperature_override=0.4,
                    preferred_model=base_request.preferred_model,
                    strict_terms=base_request.strict_terms,
                    strict_dnt=base_request.strict_dnt,
                    metadata={**base_request.metadata, "cjk_retry": "1"},
                )
                try:
                    retry_res = await provider.translate(retry_req)
                    extra_in += retry_res.input_tokens
                    extra_out += retry_res.output_tokens
                    fixed_sent = clean_translation_output(
                        retry_res.translated_text, source_text=broken_sent
                    )
                    if fixed_sent:
                        new_leaks = find_leaked_source_segments(
                            fixed_sent,
                            source_lang=base_request.source_lang,
                            target_lang=base_request.target_lang,
                            allowed_terms=allowed_cjk_terms,
                        )
                        if len(new_leaks) < len(remaining_leaks):
                            current_sent = fixed_sent
                            remaining_leaks = new_leaks
                            repaired_any = True
                except Exception:
                    pass

            # Stage 2: Micro-phrase translation fallback for stubborn leaked fragments.
            for seg in remaining_leaks:
                phrase_req = ProviderRequest(
                    text=seg,
                    source_lang=resolve_segment_language(seg, base_request.source_lang),
                    target_lang=base_request.target_lang,
                    tone=base_request.tone,
                    glossary_section=base_request.glossary_section,
                    retry_note=(
                        f'Chỉ dịch đúng cụm từ "{seg}" sang ngôn ngữ đích thật ngắn gọn, tự nhiên. '
                        "Không viết thành câu dài, không giải thích, không còn từ ngôn ngữ nguồn."
                    ),
                    temperature_override=0.2 if use_tg_mode else 0.3,
                    preferred_model=base_request.preferred_model,
                    metadata={**base_request.metadata, "cjk_retry": "2"},
                )
                try:
                    phrase_res = await provider.translate(phrase_req)
                    extra_in += phrase_res.input_tokens
                    extra_out += phrase_res.output_tokens
                    repaired_phrase = clean_translation_output(
                        phrase_res.translated_text, source_text=seg
                    )
                    if repaired_phrase and not find_leaked_source_segments(
                        repaired_phrase,
                        source_lang=base_request.source_lang,
                        target_lang=base_request.target_lang,
                        allowed_terms=allowed_cjk_terms,
                    ):
                        current_sent = replace_leaked_segment_cleanly(
                            current_sent,
                            seg,
                            repaired_phrase,
                            target_lang=base_request.target_lang,
                        )
                        repaired_any = True
                except Exception:
                    continue

            if current_sent != broken_sent:
                updated = updated.replace(broken_sent, current_sent, 1)

        return updated, repaired_any, extra_in, extra_out

    @staticmethod
    def _is_incomplete(
        chunks: list[TextChunk],
        final_text: str,
        request: TranslateRequest,
        allowed_terms: list[str],
    ) -> bool:
        translated_sources = [
            c.text for c in chunks if not c.is_passthrough and c.lang != request.target_lang
        ]
        return any(
            find_untranslated_lines(src, final_text, allowed_terms=allowed_terms)
            for src in translated_sources
        ) or looks_truncated(request.text, final_text, target_lang=request.target_lang)

    @staticmethod
    def _allowed_cjk_terms(glossary: Glossary) -> list[str]:
        return list(glossary.do_not_translate) + list(glossary.terms.values())

    async def translate(self, request: TranslateRequest) -> TranslateResponse:
        request_id = f"req_{uuid.uuid4().hex[:12]}"
        start = time.perf_counter()

        (
            detected_lang,
            actual_lang,
            lang_mismatch,
            effective_tone,
            merged_glossary,
            glossary_match,
            decision,
        ) = self._prepare_context(request)
        if decision.is_private:
            request = request.model_copy(
                update={
                    "internal_model": self.resolve_internal_model(
                        request.internal_model, request.tone
                    )
                }
            )

        model_hint = (request.internal_model or "").strip() if decision.is_private else ""
        cache_key = build_cache_key(
            text=request.text,
            source_lang=detected_lang,
            target_lang=request.target_lang,
            tone=effective_tone,
            glossary_version=merged_glossary.version,
            privacy_level=decision.privacy_level,
            model_hint=model_hint,
        )

        # Step 2: Translation Memory lookup
        if not request.skip_cache:
            cached = await self.cache.get(cache_key)
            if cached is not None:
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                self.metrics.record_success(
                    provider_used=cached.provider_used,
                    detected_lang=detected_lang,
                    cache_hit=True,
                    fallback_triggered=False,
                    is_private=decision.is_private,
                    pii_detected=decision.pii_scan.has_pii,
                    input_tokens=0,
                    output_tokens=0,
                )
                log_translation_event(
                    "translation_completed",
                    request_id=request_id,
                    provider_used=cached.provider_used,
                    detected_lang=detected_lang,
                    actual_detected_lang=actual_lang,
                    lang_mismatch=lang_mismatch,
                    routing_reason=decision.reason,
                    privacy_level=decision.privacy_level,
                    pii_types_detected=list(decision.pii_scan.pii_types),
                    cache_hit=True,
                    latency_ms=latency_ms,
                    input_tokens=0,
                    output_tokens=0,
                    fallback_triggered=False,
                    cjk_leakage_repaired=False,
                    chunk_count=1,
                    format_warnings_count=len(cached.format_warnings or []),
                )
                return TranslateResponse(
                    request_id=request_id,
                    translated_text=self._finalize_text(cached.translated_text, request),
                    source_lang_requested=request.source_lang,
                    detected_lang=detected_lang,
                    actual_detected_lang=actual_lang,
                    lang_mismatch=lang_mismatch,
                    target_lang=request.target_lang,
                    provider_used=cached.provider_used,
                    model_used=cached.model_used,
                    routing_reason=decision.reason,
                    privacy_level=decision.privacy_level,
                    pii_detected=decision.pii_scan.has_pii,
                    pii_types=list(decision.pii_scan.pii_types),
                    cache_hit=True,
                    fallback_triggered=False,
                    chunk_count=1,
                    cjk_leakage_repaired=False,
                    glossary_terms_applied=glossary_match.matched_keys,
                    format_warnings=list(cached.format_warnings or []),
                    latency_ms=latency_ms,
                    input_tokens=0,
                    output_tokens=0,
                )

        # Step 3: Smart Chunking & Format Preservation (smaller chunk size for CJK)
        chunks, leak_lang = self._plan_chunks(
            request, detected_lang, is_private=decision.is_private
        )
        allowed_cjk_terms = self._allowed_cjk_terms(merged_glossary)

        translated_chunks: list[str] = []
        total_input_tokens = 0
        total_output_tokens = 0
        fallback_triggered_any = False
        fallback_from: str | None = None
        cjk_repaired_any = False
        last_provider_used = "passthrough"
        last_model_used = ""

        try:
            for chunk in chunks:
                translated_chunks.append(chunk.separator)
                if chunk.is_passthrough:
                    translated_chunks.append(
                        await self.translate_reference_titles(
                            chunk.text, request, is_private=decision.is_private
                        )
                        if chunk.is_reference
                        else chunk.text
                    )
                    continue

                chunk_glossary = merged_glossary.filter_for_text(chunk.text)
                strict_terms, strict_dnt = self._build_strict_glossary_payload(
                    chunk_glossary, request.do_not_translate
                )
                provider_req = ProviderRequest(
                    text=chunk.text,
                    source_lang=chunk.lang,
                    target_lang=request.target_lang,
                    tone=effective_tone,
                    glossary_section=chunk_glossary.format_prompt_section(),
                    previous_context=chunk.previous_context,
                    preferred_model=request.internal_model if decision.is_private else None,
                    strict_terms=strict_terms,
                    strict_dnt=strict_dnt,
                    metadata={"request_id": request_id, "chunk_index": str(chunk.index)},
                )
                result, used_provider, chunk_fallback, chunk_from = (
                    await self._execute_with_fallback(
                        decision=decision,
                        provider_request=provider_req,
                    )
                )
                cleaned_chunk = clean_translation_output(
                    result.translated_text, source_text=chunk.text
                )
                total_input_tokens += result.input_tokens
                total_output_tokens += result.output_tokens

                cleaned_chunk, extra_in, extra_out = await self._maybe_retry_unfaithful(
                    cleaned_translation=cleaned_chunk,
                    base_request=provider_req,
                    decision=decision,
                    provider=used_provider,
                    allowed_terms=allowed_cjk_terms,
                )
                total_input_tokens += extra_in
                total_output_tokens += extra_out

                # Auto-detect & auto-retry if CJK characters leaked into Vietnamese output
                cleaned_chunk, repaired, extra_in, extra_out = (
                    await self._maybe_repair_cjk_leakage(
                        chunk_text=chunk.text,
                        cleaned_translation=cleaned_chunk,
                        base_request=provider_req,
                        decision=decision,
                        provider=used_provider,
                        allowed_cjk_terms=allowed_cjk_terms,
                    )
                )
                total_input_tokens += extra_in
                total_output_tokens += extra_out
                if repaired:
                    cjk_repaired_any = True

                translated_chunks.append(cleaned_chunk)
                last_provider_used = result.provider_name
                last_model_used = result.model_name
                if chunk_fallback:
                    fallback_triggered_any = True
                    fallback_from = fallback_from or chunk_from
        except AllProvidersFailedError as exc:
            self.metrics.record_error(is_private=decision.is_private)
            log_translation_event(
                "translation_failed",
                request_id=request_id,
                detected_lang=detected_lang,
                actual_detected_lang=actual_lang,
                lang_mismatch=lang_mismatch,
                routing_reason=decision.reason,
                privacy_level=decision.privacy_level,
                pii_types_detected=list(decision.pii_scan.pii_types),
                cache_hit=False,
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
                fallback_triggered=True,
                error_count=len(exc.errors),
            )
            raise

        final_text = "".join(translated_chunks)
        format_warnings = check_format_integrity(request.text, final_text)
        is_paper = is_academic(request.tone, request.target_lang)
        lost_numbers = missing_numbers(request.text, final_text) if is_paper else []
        if lost_numbers:
            format_warnings.append(f"number_mismatch:{', '.join(lost_numbers[:8])}")
        # Reference lists legitimately keep their original script
        checked_text = (
            "".join(part for is_ref, part in split_reference_sections(final_text) if not is_ref)
            if is_paper
            else final_text
        )
        remaining_leaks = find_leaked_source_segments(
            checked_text,
            source_lang=leak_lang,
            target_lang=request.target_lang,
            allowed_terms=allowed_cjk_terms,
        )
        if remaining_leaks:
            format_warnings.append(f"cjk_leakage:{','.join(remaining_leaks[:5])}")
        incomplete = self._is_incomplete(chunks, final_text, request, allowed_cjk_terms)
        if incomplete:
            format_warnings.append("untranslated_or_missing_text")

        # Only cache clean translations without lingering script leakage
        if final_text and last_provider_used and not remaining_leaks and not incomplete and not lost_numbers:
            await self.cache.set(
                cache_key,
                CachedTranslation(
                    translated_text=final_text,
                    provider_used=last_provider_used,
                    model_used=last_model_used,
                    detected_lang=detected_lang,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    format_warnings=format_warnings,
                ),
            )

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        self.metrics.record_success(
            provider_used=last_provider_used,
            detected_lang=detected_lang,
            cache_hit=False,
            fallback_triggered=fallback_triggered_any,
            is_private=decision.is_private,
            pii_detected=decision.pii_scan.has_pii,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
        )
        log_translation_event(
            "translation_completed",
            request_id=request_id,
            provider_used=last_provider_used,
            detected_lang=detected_lang,
            actual_detected_lang=actual_lang,
            lang_mismatch=lang_mismatch,
            routing_reason=decision.reason,
            privacy_level=decision.privacy_level,
            pii_types_detected=list(decision.pii_scan.pii_types),
            cache_hit=False,
            latency_ms=latency_ms,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            fallback_triggered=fallback_triggered_any,
            fallback_from=fallback_from,
            cjk_leakage_repaired=cjk_repaired_any,
            chunk_count=len(chunks),
            format_warnings_count=len(format_warnings),
        )

        return TranslateResponse(
            request_id=request_id,
            translated_text=self._finalize_text(final_text, request),
            source_lang_requested=request.source_lang,
            detected_lang=detected_lang,
            actual_detected_lang=actual_lang,
            lang_mismatch=lang_mismatch,
            target_lang=request.target_lang,
            provider_used=last_provider_used,
            model_used=last_model_used,
            routing_reason=decision.reason,
            privacy_level=decision.privacy_level,
            pii_detected=decision.pii_scan.has_pii,
            pii_types=list(decision.pii_scan.pii_types),
            cache_hit=False,
            fallback_triggered=fallback_triggered_any,
            fallback_from=fallback_from,
            chunk_count=len(chunks),
            cjk_leakage_repaired=cjk_repaired_any,
            glossary_terms_applied=glossary_match.matched_keys,
            format_warnings=format_warnings,
            latency_ms=latency_ms,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
        )

    async def translate_stream(self, request: TranslateRequest) -> AsyncIterator[str]:
        """Yield SSE-formatted events (`meta`, `delta`, `chunk_done`, `done`, `error`)."""
        request_id = f"req_{uuid.uuid4().hex[:12]}"
        start = time.perf_counter()

        (
            detected_lang,
            actual_lang,
            lang_mismatch,
            effective_tone,
            merged_glossary,
            glossary_match,
            decision,
        ) = self._prepare_context(request)
        if decision.is_private:
            request = request.model_copy(
                update={
                    "internal_model": self.resolve_internal_model(
                        request.internal_model, request.tone
                    )
                }
            )

        model_hint = (request.internal_model or "").strip() if decision.is_private else ""
        cache_key = build_cache_key(
            text=request.text,
            source_lang=detected_lang,
            target_lang=request.target_lang,
            tone=effective_tone,
            glossary_version=merged_glossary.version,
            privacy_level=decision.privacy_level,
            model_hint=model_hint,
        )

        # Cache hit fast-path for SSE
        if not request.skip_cache:
            cached = await self.cache.get(cache_key)
            if cached is not None:
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                yield _format_sse(
                    "meta",
                    {
                        "request_id": request_id,
                        "source_lang_requested": request.source_lang,
                        "detected_lang": detected_lang,
                        "actual_detected_lang": actual_lang,
                        "lang_mismatch": lang_mismatch,
                        "target_lang": request.target_lang,
                        "provider_used": cached.provider_used,
                        "model_used": cached.model_used,
                        "routing_reason": decision.reason,
                        "privacy_level": decision.privacy_level,
                        "pii_detected": decision.pii_scan.has_pii,
                        "pii_types": list(decision.pii_scan.pii_types),
                        "cache_hit": True,
                        "chunk_count": 1,
                        "glossary_terms_applied": glossary_match.matched_keys,
                    },
                )
                yield _format_sse("delta", {"chunk_index": 0, "text": self._finalize_text(cached.translated_text, request)})
                yield _format_sse(
                    "chunk_done",
                    {
                        "chunk_index": 0,
                        "provider_used": cached.provider_used,
                        "fallback_triggered": False,
                    },
                )
                yield _format_sse(
                    "done",
                    {
                        "request_id": request_id,
                        "translated_text": self._finalize_text(cached.translated_text, request),
                        "provider_used": cached.provider_used,
                        "model_used": cached.model_used,
                        "cache_hit": True,
                        "fallback_triggered": False,
                        "cjk_leakage_repaired": False,
                        "format_warnings": list(cached.format_warnings or []),
                        "latency_ms": latency_ms,
                        "input_tokens": 0,
                        "output_tokens": 0,
                    },
                )
                self.metrics.record_success(
                    provider_used=cached.provider_used,
                    detected_lang=detected_lang,
                    cache_hit=True,
                    fallback_triggered=False,
                    is_private=decision.is_private,
                    pii_detected=decision.pii_scan.has_pii,
                    input_tokens=0,
                    output_tokens=0,
                )
                return

        candidates = self.router.assert_safe_candidates(decision)
        if not candidates:
            self.metrics.record_error(is_private=decision.is_private)
            yield _format_sse(
                "error",
                {
                    "request_id": request_id,
                    "code": "no_providers_available",
                    "message": describe_failure(
                        is_private=decision.is_private,
                        causes=[],
                        pii_types=decision.pii_scan.pii_types,
                    ),
                },
            )
            return

        chunks, leak_lang = self._plan_chunks(
            request, detected_lang, is_private=decision.is_private
        )
        allowed_cjk_terms = self._allowed_cjk_terms(merged_glossary)

        primary_model_name = self._resolve_active_model_name(
            candidates[0], request.internal_model if decision.is_private else None
        )
        yield _format_sse(
            "meta",
            {
                "request_id": request_id,
                "source_lang_requested": request.source_lang,
                "detected_lang": detected_lang,
                "actual_detected_lang": actual_lang,
                "lang_mismatch": lang_mismatch,
                "target_lang": request.target_lang,
                "provider_used": candidates[0].name,
                "model_used": primary_model_name,
                "routing_reason": decision.reason,
                "privacy_level": decision.privacy_level,
                "pii_detected": decision.pii_scan.has_pii,
                "pii_types": list(decision.pii_scan.pii_types),
                "cache_hit": False,
                "chunk_count": len(chunks),
                "glossary_terms_applied": glossary_match.matched_keys,
            },
        )

        assembled_chunks: list[str] = []
        total_in = 0
        total_out = 0
        fallback_triggered_any = False
        cjk_repaired_any = False
        last_provider_used = candidates[0].name
        last_model_used = primary_model_name

        for chunk in chunks:
            if chunk.separator:
                assembled_chunks.append(chunk.separator)
                yield _format_sse(
                    "delta", {"chunk_index": chunk.index, "text": chunk.separator}
                )

            if chunk.is_passthrough:
                kept_text = (
                    await self.translate_reference_titles(
                        chunk.text, request, is_private=decision.is_private
                    )
                    if chunk.is_reference
                    else chunk.text
                )
                assembled_chunks.append(kept_text)
                yield _format_sse("delta", {"chunk_index": chunk.index, "text": kept_text})
                yield _format_sse(
                    "chunk_done",
                    {
                        "chunk_index": chunk.index,
                        "provider_used": "passthrough",
                        "fallback_triggered": False,
                    },
                )
                continue

            chunk_glossary = merged_glossary.filter_for_text(chunk.text)
            strict_terms, strict_dnt = self._build_strict_glossary_payload(
                chunk_glossary, request.do_not_translate
            )
            provider_req = ProviderRequest(
                text=chunk.text,
                source_lang=chunk.lang,
                target_lang=request.target_lang,
                tone=effective_tone,
                glossary_section=chunk_glossary.format_prompt_section(),
                previous_context=chunk.previous_context,
                preferred_model=request.internal_model if decision.is_private else None,
                strict_terms=strict_terms,
                strict_dnt=strict_dnt,
                metadata={"request_id": request_id, "chunk_index": str(chunk.index)},
            )

            chunk_succeeded = False
            causes: list[tuple[str, str]] = []
            for idx, provider in enumerate(candidates):
                if decision.is_private and not provider.is_internal:
                    continue
                breaker = self.router.get_breaker(provider.name)
                buffer: list[str] = []
                in_tok = 0
                out_tok = 0
                try:
                    async for delta in provider.translate_stream(provider_req):
                        if delta.text:
                            buffer.append(delta.text)
                            yield _format_sse(
                                "delta", {"chunk_index": chunk.index, "text": delta.text}
                            )
                        in_tok = max(in_tok, delta.input_tokens)
                        out_tok = max(out_tok, delta.output_tokens)
                    breaker.record_success()
                    raw_chunk = "".join(buffer)
                    cleaned_chunk = clean_translation_output(
                        raw_chunk, source_text=chunk.text
                    )
                    cleaned_chunk, retry_in, retry_out = await self._maybe_retry_unfaithful(
                        cleaned_translation=cleaned_chunk,
                        base_request=provider_req,
                        decision=decision,
                        provider=provider,
                        allowed_terms=allowed_cjk_terms,
                    )
                    in_tok += retry_in
                    out_tok += retry_out
                    # Check & auto-repair CJK leakage seamlessly before finalizing
                    cleaned_chunk, repaired, extra_in, extra_out = (
                        await self._maybe_repair_cjk_leakage(
                            chunk_text=chunk.text,
                            cleaned_translation=cleaned_chunk,
                            base_request=provider_req,
                            decision=decision,
                            provider=provider,
                            allowed_cjk_terms=allowed_cjk_terms,
                        )
                    )
                    if repaired:
                        cjk_repaired_any = True
                    assembled_chunks.append(cleaned_chunk)
                    total_in += in_tok + extra_in
                    total_out += out_tok + extra_out
                    last_provider_used = provider.name
                    last_model_used = self._resolve_active_model_name(
                        provider,
                        request.internal_model if decision.is_private else None,
                    )
                    chunk_fallback = idx > 0
                    if chunk_fallback:
                        fallback_triggered_any = True
                    yield _format_sse(
                        "chunk_done",
                        {
                            "chunk_index": chunk.index,
                            "provider_used": provider.name,
                            "fallback_triggered": chunk_fallback,
                            "cjk_repaired": repaired,
                        },
                    )
                    chunk_succeeded = True
                    break
                except Exception as exc:
                    breaker.record_failure()
                    causes.append((provider.name, getattr(exc, "reason", "unknown")))
                    if buffer:
                        break
                    continue

            if not chunk_succeeded:
                self.metrics.record_error(is_private=decision.is_private)
                yield _format_sse(
                    "error",
                    {
                        "request_id": request_id,
                        "code": "translation_failed",
                        "message": describe_failure(
                            is_private=decision.is_private,
                            causes=causes,
                            pii_types=decision.pii_scan.pii_types,
                        ),
                    },
                )
                return

        final_text = "".join(assembled_chunks)
        format_warnings = check_format_integrity(request.text, final_text)
        is_paper = is_academic(request.tone, request.target_lang)
        lost_numbers = missing_numbers(request.text, final_text) if is_paper else []
        if lost_numbers:
            format_warnings.append(f"number_mismatch:{', '.join(lost_numbers[:8])}")
        # Reference lists legitimately keep their original script
        checked_text = (
            "".join(part for is_ref, part in split_reference_sections(final_text) if not is_ref)
            if is_paper
            else final_text
        )
        remaining_leaks = find_leaked_source_segments(
            checked_text,
            source_lang=leak_lang,
            target_lang=request.target_lang,
            allowed_terms=allowed_cjk_terms,
        )
        if remaining_leaks:
            format_warnings.append(f"cjk_leakage:{','.join(remaining_leaks[:5])}")
        incomplete = self._is_incomplete(chunks, final_text, request, allowed_cjk_terms)
        if incomplete:
            format_warnings.append("untranslated_or_missing_text")

        if final_text and not remaining_leaks and not incomplete and not lost_numbers:
            await self.cache.set(
                cache_key,
                CachedTranslation(
                    translated_text=final_text,
                    provider_used=last_provider_used,
                    model_used=last_model_used,
                    detected_lang=detected_lang,
                    input_tokens=total_in,
                    output_tokens=total_out,
                    format_warnings=format_warnings,
                ),
            )

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        self.metrics.record_success(
            provider_used=last_provider_used,
            detected_lang=detected_lang,
            cache_hit=False,
            fallback_triggered=fallback_triggered_any,
            is_private=decision.is_private,
            pii_detected=decision.pii_scan.has_pii,
            input_tokens=total_in,
            output_tokens=total_out,
        )
        log_translation_event(
            "translation_stream_completed",
            request_id=request_id,
            provider_used=last_provider_used,
            detected_lang=detected_lang,
            actual_detected_lang=actual_lang,
            lang_mismatch=lang_mismatch,
            routing_reason=decision.reason,
            privacy_level=decision.privacy_level,
            pii_types_detected=list(decision.pii_scan.pii_types),
            cache_hit=False,
            latency_ms=latency_ms,
            input_tokens=total_in,
            output_tokens=total_out,
            fallback_triggered=fallback_triggered_any,
            cjk_leakage_repaired=cjk_repaired_any,
            chunk_count=len(chunks),
            format_warnings_count=len(format_warnings),
        )
        yield _format_sse(
            "done",
            {
                "request_id": request_id,
                "translated_text": self._finalize_text(final_text, request),
                "provider_used": last_provider_used,
                "model_used": last_model_used,
                "cache_hit": False,
                "fallback_triggered": fallback_triggered_any,
                "cjk_leakage_repaired": cjk_repaired_any,
                "format_warnings": format_warnings,
                "latency_ms": latency_ms,
                "input_tokens": total_in,
                "output_tokens": total_out,
            },
        )
