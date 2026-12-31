"""Điều phối quy trình dịch 6 bước (trả JSON một lần hoặc stream SSE).

Các bước:
1. Nhận diện ngôn ngữ và phát hiện chọn nhầm (`auto` -> `en`, `ko`, `ja`, `zh-CN`, `zh-TW`)
2. Chọn đường đi và chặn lộ dữ liệu (quét dữ liệu cá nhân, cờ bảo mật, chế độ Public hoặc Internal)
3. Tra bộ nhớ dịch (khóa theo văn bản + ngôn ngữ + văn phong + phiên bản thuật ngữ + mức riêng tư)
4. Giữ định dạng, chia phần (CJK chia ngắn hơn, kèm `previous_context`) và lọc thuật ngữ
5. Gọi model, có dự phòng an toàn, ngắt mạch, stream SSE và tự sửa chữ CJK còn sót
6. Làm sạch bản dịch (lời mở đầu, `<think>`, định dạng, chữ còn sót), ghi cache và số liệu
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from typing import Any

from app.core.config import Settings
from app.core.observability import MetricsCollector, log_translation_event
from app.models.schemas import DetectedLang, TranslateRequest, TranslateResponse
from app.pipeline.academic import (
    ACADEMIC_CJK_CHUNK_CHARS,
    find_cjk_reference_titles,
    gloss_first_grounding,
    is_academic,
    missing_codes,
    missing_numbers,
    split_reference_sections,
    vietnamese_number_style,
    with_academic_terms,
)
from app.pipeline.added_only import has_added_only
from app.pipeline.cache import CachedTranslation, TranslationCache, build_cache_key
from app.pipeline.chunker import TextChunk
from app.pipeline.glossary import Glossary, GlossaryMatch, filter_safe_default_dnt
from app.pipeline.lang_detect import resolve_segment_language, resolve_source_language
from app.pipeline.lang_runs import plan_chunks
from app.pipeline.negation import has_reversed_prohibition
from app.pipeline.postprocess import (
    build_fidelity_retry_note,
    build_leak_retry_note,
    check_format_integrity,
    clean_translation_output,
    find_leaked_source_segments,
    find_sentences_with_leaks,
    find_stray_scripts,
    find_untranslated_lines,
    has_added_weekday,
    has_broken_formulas,
    looks_truncated,
    replace_leaked_segment_cleanly,
)
from app.prompts.translation_prompt import is_translategemma_model
from app.providers.base import (
    AllProvidersFailedError,
    ProviderRequest,
    TranslationProvider,
)
from app.providers.script_guard import GUARDED_LANGS
from app.routing.fallback import ProviderAttempts
from app.routing.router import RoutingDecision, TranslationRouter


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


@dataclass(slots=True)
class _Job:
    """Những gì đã biết về một yêu cầu trước khi gọi model."""

    request: TranslateRequest
    request_id: str
    detected_lang: DetectedLang
    actual_lang: DetectedLang
    lang_mismatch: bool
    tone: str
    glossary: Glossary
    glossary_match: GlossaryMatch
    decision: RoutingDecision
    cache_key: str

    @property
    def is_private(self) -> bool:
        return self.decision.is_private

    @property
    def preferred_model(self) -> str | None:
        return self.request.internal_model if self.is_private else None

    def log_fields(self) -> dict[str, Any]:
        """Các trường có mặt trong mọi dòng nhật ký của yêu cầu này."""
        return {
            "request_id": self.request_id,
            "detected_lang": self.detected_lang,
            "actual_detected_lang": self.actual_lang,
            "lang_mismatch": self.lang_mismatch,
            "routing_reason": self.decision.reason,
            "privacy_level": self.decision.privacy_level,
            "pii_types_detected": list(self.decision.pii_scan.pii_types),
        }

    def reply_fields(self) -> dict[str, Any]:
        """Các trường chung của câu trả lời JSON và sự kiện `meta` khi stream."""
        return {
            "request_id": self.request_id,
            "source_lang_requested": self.request.source_lang,
            "detected_lang": self.detected_lang,
            "actual_detected_lang": self.actual_lang,
            "lang_mismatch": self.lang_mismatch,
            "target_lang": self.request.target_lang,
            "routing_reason": self.decision.reason,
            "privacy_level": self.decision.privacy_level,
            "pii_detected": self.decision.pii_scan.has_pii,
            "pii_types": list(self.decision.pii_scan.pii_types),
            "glossary_terms_applied": self.glossary_match.matched_keys,
        }


class TranslationService:
    """Điều phối toàn bộ quy trình dịch 2 chế độ."""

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

    def _prepare(self, request: TranslateRequest) -> _Job:
        detected_lang, actual_lang, lang_mismatch = resolve_source_language(
            request.text, request.source_lang
        )
        tone = (request.tone or "").strip() or self.settings.default_tone
        # Bảng thuật ngữ mặc định có nghĩa tiếng Việt, nên chỉ dùng `terms` khi dịch sang `vi`
        base = (
            self.base_glossary
            if request.target_lang == "vi"
            else Glossary(terms={}, do_not_translate=self.base_glossary.do_not_translate)
        )
        glossary = with_academic_terms(base, request.tone, request.target_lang).merge(
            extra_terms=request.glossary,
            extra_dnt=request.do_not_translate,
        )
        decision = self.router.route(
            text=request.text,
            mode=request.mode,
            is_confidential=request.is_confidential,
        )
        if decision.is_private:
            model = self.resolve_internal_model(request.internal_model, request.tone)
            request = request.model_copy(update={"internal_model": model})
        cache_key = build_cache_key(
            text=request.text,
            source_lang=detected_lang,
            target_lang=request.target_lang,
            tone=tone,
            glossary_version=glossary.version,
            privacy_level=decision.privacy_level,
            model_hint=(request.internal_model or "").strip() if decision.is_private else "",
        )
        return _Job(
            request=request,
            request_id=f"req_{uuid.uuid4().hex[:12]}",
            detected_lang=detected_lang,
            actual_lang=actual_lang,
            lang_mismatch=lang_mismatch,
            tone=tone,
            glossary=glossary,
            glossary_match=glossary.filter_for_text(request.text),
            decision=decision,
            cache_key=cache_key,
        )

    def _record_success(
        self,
        job: _Job,
        provider_used: str,
        *,
        cache_hit: bool = False,
        fallback_triggered: bool = False,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        self.metrics.record_success(
            provider_used=provider_used,
            detected_lang=job.detected_lang,
            cache_hit=cache_hit,
            fallback_triggered=fallback_triggered,
            is_private=job.is_private,
            pii_detected=job.decision.pii_scan.has_pii,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def _finish(
        self,
        job: _Job,
        start: float,
        event: str | None,
        *,
        text: str,
        provider_used: str,
        model_used: str,
        cache_hit: bool = False,
        fallback_triggered: bool = False,
        cjk_repaired: bool = False,
        format_warnings: list[str] | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        chunk_count: int = 1,
        **log_extra: Any,
    ) -> dict[str, Any]:
        """Ghi số liệu và nhật ký `event`; trả về phần kết quả chung của JSON và sự kiện `done`."""
        tokens = {"input_tokens": input_tokens, "output_tokens": output_tokens}
        self._record_success(
            job, provider_used, cache_hit=cache_hit, fallback_triggered=fallback_triggered, **tokens
        )
        shared = {
            "provider_used": provider_used,
            "cache_hit": cache_hit,
            "latency_ms": _elapsed_ms(start),
            "fallback_triggered": fallback_triggered,
            "cjk_leakage_repaired": cjk_repaired,
            **tokens,
        }
        warnings = list(format_warnings or [])
        if event:
            log_translation_event(
                event,
                **job.log_fields(),
                **shared,
                **log_extra,
                chunk_count=chunk_count,
                format_warnings_count=len(warnings),
            )
        return {
            **shared,
            "translated_text": self._finalize_text(text, job.request),
            "model_used": model_used,
            "format_warnings": warnings,
        }

    async def _kept_text(self, chunk: TextChunk, job: _Job) -> str:
        """Chữ của đoạn được giữ nguyên; danh mục tham khảo có thêm bản dịch tên bài."""
        if not chunk.is_reference:
            return chunk.text
        return await self.translate_reference_titles(
            chunk.text, job.request, is_private=job.is_private
        )

    def _chunk_request(self, chunk: TextChunk, job: _Job) -> ProviderRequest:
        glossary = job.glossary.filter_for_text(chunk.text)
        strict_terms, strict_dnt = self._build_strict_glossary_payload(
            glossary, job.request.do_not_translate
        )
        return ProviderRequest(
            text=chunk.text,
            source_lang=chunk.lang,
            target_lang=job.request.target_lang,
            tone=job.tone,
            glossary_section=glossary.format_prompt_section(),
            previous_context=chunk.previous_context,
            preferred_model=job.preferred_model,
            strict_terms=strict_terms,
            strict_dnt=strict_dnt,
            metadata={"request_id": job.request_id, "chunk_index": str(chunk.index)},
        )

    async def _check_and_cache(
        self,
        job: _Job,
        chunks: list[TextChunk],
        final_text: str,
        *,
        leak_lang: str,
        allowed_terms: list[str],
        provider_used: str,
        model_used: str,
        input_tokens: int,
        output_tokens: int,
    ) -> list[str]:
        """Kiểm tra bản dịch hoàn chỉnh, lưu cache nếu đạt và trả về các cảnh báo."""
        request = job.request
        format_warnings = check_format_integrity(request.text, final_text)
        is_paper = is_academic(request.tone, request.target_lang)
        lost_numbers = missing_numbers(request.text, final_text) if is_paper else []
        lost_numbers += [code for code in missing_codes(request.text, final_text) if code not in lost_numbers]
        if lost_numbers:
            format_warnings.append(f"number_mismatch:{', '.join(lost_numbers[:8])}")
        # Danh mục tham khảo được phép giữ chữ viết gốc
        checked_text = (
            "".join(part for is_ref, part in split_reference_sections(final_text) if not is_ref)
            if is_paper
            else final_text
        )
        remaining_leaks = find_leaked_source_segments(
            checked_text,
            source_lang=leak_lang,
            target_lang=request.target_lang,
            allowed_terms=allowed_terms,
            source_text=request.text,
        )
        if remaining_leaks:
            format_warnings.append(f"cjk_leakage:{','.join(remaining_leaks[:5])}")
        reversed_meaning = has_reversed_prohibition(
            request.text, final_text, source_lang=job.detected_lang, target_lang=request.target_lang
        )
        if reversed_meaning:
            format_warnings.append("prohibition_may_be_reversed")
        incomplete = self._is_incomplete(chunks, final_text, request, allowed_terms)
        if incomplete:
            format_warnings.append("untranslated_or_missing_text")

        # Chỉ lưu cache bản dịch sạch, không sót chữ của ngôn ngữ nguồn
        if final_text and not (remaining_leaks or incomplete or lost_numbers or reversed_meaning):
            await self.cache.set(
                job.cache_key,
                CachedTranslation(
                    translated_text=final_text,
                    provider_used=provider_used,
                    model_used=model_used,
                    detected_lang=job.detected_lang,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    format_warnings=format_warnings,
                ),
            )
        return format_warnings

    def resolve_internal_model(self, requested: str | None, tone: str | None) -> str | None:
        """Luật học thuật cần model biết làm theo lời dặn; TranslateGemma không nhận luật nào."""
        cleaned = (requested or "").strip()
        if cleaned or not is_academic(tone):
            return cleaned or None
        provider = self.router.providers.get("internal_llm")
        models = getattr(provider, "available_models", None) or []
        return next((m for m in models if not is_translategemma_model(m)), None)

    async def translate_reference_titles(
        self, text: str, request: TranslateRequest, *, is_private: bool
    ) -> str:
        """Giữ nguyên danh mục tham khảo, thêm `[bản dịch]` sau mỗi tên bài CJK."""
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
        # Đoạn của tài liệu được phần dịch theo lô chú giải một lần cho cả tài liệu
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
        """Trả về các phần đã chia theo ngôn ngữ và ngôn ngữ nguồn dùng để tìm chữ còn sót."""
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
        """Dịch lại một lần khi còn câu chưa dịch hoặc thiếu nhiều nội dung."""
        if base_request.source_lang == base_request.target_lang or (
            decision.is_private and not provider.is_internal
        ):
            return cleaned_translation, 0, 0

        academic = is_academic(base_request.tone, base_request.target_lang)

        def _lost_numbers(candidate: str) -> list[str]:
            lost = missing_numbers(base_request.text, candidate)
            if academic:
                return lost
            # Số ngắn hay được viết bằng chữ, năm Phật lịch được đổi ra dương lịch
            is_thai = base_request.source_lang == "th"
            # Ngày viết liền như `31.12.2028` vẫn còn đủ số
            written = re.sub(r"[.,\s]", "", candidate)
            return [
                n for n in lost
                if (sum(ch.isdigit() for ch in n) >= 3 or re.search(r"\d[.,]\d", n))
                and re.sub(r"[.,]", "", n) not in written
                and not (is_thai and re.fullmatch(r"2[45]\d\d", n))
            ]

        def _reversed(candidate: str) -> bool:
            return has_reversed_prohibition(
                base_request.text,
                candidate,
                source_lang=base_request.source_lang,
                target_lang=base_request.target_lang,
            )

        def _other_words(candidate: str) -> list[str]:
            if base_request.target_lang not in GUARDED_LANGS:
                return find_stray_scripts(base_request.text, candidate)
            return find_leaked_source_segments(
                candidate,
                source_lang=base_request.source_lang,
                target_lang=base_request.target_lang,
                allowed_terms=allowed_terms,
                source_text=base_request.text,
            )

        def _only_added(candidate: str) -> bool:
            return has_added_only(
                base_request.text,
                candidate,
                source_lang=base_request.source_lang,
                target_lang=base_request.target_lang,
            )

        def _changed_meaning(candidate: str) -> bool:
            return (
                _reversed(candidate) or _only_added(candidate) or has_added_weekday(base_request.text, candidate)
            )

        def _untranslated(candidate: str) -> list[str]:
            return find_untranslated_lines(
                base_request.text, candidate, allowed_terms=allowed_terms
            )

        def _problems(candidate: str) -> int:
            return int(has_broken_formulas(base_request.text, candidate)) + len(
                _lost_numbers(candidate)
            ) + len(missing_codes(base_request.text, candidate)) + len(_untranslated(candidate)) + 3 * int(_reversed(candidate)) + 3 * int(
                _only_added(candidate)
            ) + 3 * int(has_added_weekday(base_request.text, candidate)) + len(_other_words(candidate)) + int(
                looks_truncated(
                    base_request.text, candidate, target_lang=base_request.target_lang
                )
            )

        before = _problems(cleaned_translation)
        if not before:
            return cleaned_translation, 0, 0
        preferred = base_request.preferred_model
        active = self._resolve_active_model_name(provider, preferred)
        changed_meaning = _changed_meaning(cleaned_translation)
        if changed_meaning and is_translategemma_model(active):
            # TranslateGemma dịch lại vẫn sai y như cũ, model biết làm theo lời dặn thì sửa được
            models = getattr(provider, "available_models", None) or []
            preferred = next((m for m in models if not is_translategemma_model(m)), preferred)
        try:
            result = await provider.translate(
                replace(
                    base_request,
                    preferred_model=preferred,
                    retry_note=build_fidelity_retry_note(
                        base_request.target_lang,
                        _lost_numbers(cleaned_translation),
                        _untranslated(cleaned_translation),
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

    async def _maybe_repair_cjk_leakage(
        self,
        *,
        cleaned_translation: str,
        base_request: ProviderRequest,
        decision: RoutingDecision,
        provider: TranslationProvider,
        allowed_cjk_terms: list[str],
    ) -> tuple[str, bool, int, int]:
        """Sửa cụm CJK còn sót bằng cách chỉnh lại đúng câu bị lỗi.

        CHỈ sửa các câu có lỗi, trong ngữ cảnh bản dịch (nhanh, và tránh
        để model lại bị kéo theo chữ CJK của đoạn gốc dài).
        Trả về `(bản dịch cuối, đã sửa, token vào thêm, token ra thêm)`.
        """
        if decision.is_private and not provider.is_internal:
            return cleaned_translation, False, 0, 0

        broken_sentences = find_sentences_with_leaks(
            cleaned_translation,
            source_lang=base_request.source_lang,
            target_lang=base_request.target_lang,
            allowed_terms=allowed_cjk_terms,
            source_text=base_request.text,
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

            # Bước 1: chỉnh lại đúng câu bị lỗi (cho model làm theo lời dặn như Qwen/Gemini;
            # bỏ qua với TranslateGemma, model này dịch thẳng cụm từ gốc ở bước 2).
            if not use_tg_mode:
                retry_req = replace(
                    base_request,
                    text=broken_sent,
                    previous_context=None,
                    retry_note=build_leak_retry_note(
                        leaks, target_lang=base_request.target_lang
                    ),
                    temperature_override=0.4,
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
                            source_text=base_request.text,
                        )
                        if len(new_leaks) < len(remaining_leaks):
                            current_sent = fixed_sent
                            remaining_leaks = new_leaks
                            repaired_any = True
                except Exception:
                    pass

            # Bước 2: dịch riêng từng cụm ngắn vẫn còn sót.
            # Vụn chữ của hệ chữ lạ nằm giữa từ, dịch riêng chỉ ra chữ vô nghĩa
            for seg in (s for s in remaining_leaks if not find_stray_scripts("", s)):
                phrase_req = replace(
                    base_request,
                    text=seg,
                    source_lang=resolve_segment_language(seg, base_request.source_lang),
                    previous_context=None,
                    strict_terms={},
                    strict_dnt=[],
                    retry_note=(
                        f'Chỉ dịch đúng cụm từ "{seg}" sang ngôn ngữ đích thật ngắn gọn, tự nhiên. '
                        "Không viết thành câu dài, không giải thích, không còn từ ngôn ngữ nguồn."
                    ),
                    temperature_override=0.2 if use_tg_mode else 0.3,
                    metadata={**base_request.metadata, "cjk_retry": "2"},
                )
                try:
                    phrase_res = await provider.translate(phrase_req)
                    extra_in += phrase_res.input_tokens
                    extra_out += phrase_res.output_tokens
                    repaired_phrase = clean_translation_output(
                        phrase_res.translated_text, source_text=seg
                    )
                    # Câu dài hơn hẳn cụm gốc là lời model hỏi lại, không phải bản dịch
                    fits = len(repaired_phrase) <= max(24, len(seg) * 5)
                    if repaired_phrase and fits and not find_leaked_source_segments(
                        repaired_phrase,
                        source_lang=base_request.source_lang,
                        target_lang=base_request.target_lang,
                        allowed_terms=allowed_cjk_terms,
                        source_text=base_request.text,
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
        start = time.perf_counter()
        job = self._prepare(request)
        request, decision = job.request, job.decision

        # Bước 2: tìm trong bộ nhớ dịch
        cached = None if request.skip_cache else await self.cache.get(job.cache_key)
        if cached is not None:
            outcome = self._finish(
                job,
                start,
                "translation_completed",
                text=cached.translated_text,
                provider_used=cached.provider_used,
                model_used=cached.model_used,
                cache_hit=True,
                format_warnings=cached.format_warnings,
            )
            return TranslateResponse(**job.reply_fields(), **outcome, chunk_count=1)

        # Bước 3: chia đoạn và giữ định dạng (đoạn CJK ngắn hơn)
        chunks, leak_lang = self._plan_chunks(
            request, job.detected_lang, is_private=job.is_private
        )
        allowed_cjk_terms = self._allowed_cjk_terms(job.glossary)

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
                    translated_chunks.append(await self._kept_text(chunk, job))
                    continue

                provider_req = self._chunk_request(chunk, job)
                answer = await ProviderAttempts(self.router, decision).call(
                    lambda provider, req=provider_req: provider.translate(req)
                )
                result = answer.result
                cleaned_chunk, repaired, extra_in, extra_out = await self._polish(
                    clean_translation_output(result.translated_text, source_text=chunk.text),
                    provider_req,
                    decision,
                    answer.provider,
                    allowed_cjk_terms,
                )
                total_input_tokens += result.input_tokens + extra_in
                total_output_tokens += result.output_tokens + extra_out
                cjk_repaired_any = cjk_repaired_any or repaired

                translated_chunks.append(cleaned_chunk)
                last_provider_used = result.provider_name
                last_model_used = result.model_name
                if answer.fallback_triggered:
                    fallback_triggered_any = True
                    fallback_from = fallback_from or answer.fallback_from
        except AllProvidersFailedError as exc:
            self.metrics.record_error(is_private=job.is_private)
            log_translation_event(
                "translation_failed",
                **job.log_fields(),
                cache_hit=False,
                latency_ms=_elapsed_ms(start),
                fallback_triggered=True,
                error_count=len(exc.errors),
            )
            raise

        final_text = "".join(translated_chunks)
        format_warnings = await self._check_and_cache(
            job,
            chunks,
            final_text,
            leak_lang=leak_lang,
            allowed_terms=allowed_cjk_terms,
            provider_used=last_provider_used,
            model_used=last_model_used,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
        )

        outcome = self._finish(
            job,
            start,
            "translation_completed",
            text=final_text,
            provider_used=last_provider_used,
            model_used=last_model_used,
            fallback_triggered=fallback_triggered_any,
            cjk_repaired=cjk_repaired_any,
            format_warnings=format_warnings,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            chunk_count=len(chunks),
            fallback_from=fallback_from,
        )
        return TranslateResponse(
            **job.reply_fields(), **outcome, chunk_count=len(chunks), fallback_from=fallback_from
        )

    async def _polish(
        self,
        translation: str,
        base_request: ProviderRequest,
        decision: RoutingDecision,
        provider: TranslationProvider,
        allowed_terms: list[str],
    ) -> tuple[str, bool, int, int]:
        """Dịch lại đoạn bị thiếu, sửa chữ nguồn còn sót; trả về `(bản dịch, đã sửa, token vào, token ra)`."""
        translation, retry_in, retry_out = await self._maybe_retry_unfaithful(
            cleaned_translation=translation,
            base_request=base_request,
            decision=decision,
            provider=provider,
            allowed_terms=allowed_terms,
        )
        translation, repaired, repair_in, repair_out = await self._maybe_repair_cjk_leakage(
            cleaned_translation=translation,
            base_request=base_request,
            decision=decision,
            provider=provider,
            allowed_cjk_terms=allowed_terms,
        )
        return translation, repaired, retry_in + repair_in, retry_out + repair_out

    async def translate_stream(self, request: TranslateRequest) -> AsyncIterator[str]:
        """Trả lần lượt các sự kiện SSE (`meta`, `delta`, `chunk_done`, `done`, `error`)."""
        start = time.perf_counter()
        job = self._prepare(request)
        request, request_id, decision = job.request, job.request_id, job.decision

        def _delta(index: int, text: str) -> str:
            return _format_sse("delta", {"chunk_index": index, "text": text})

        def _chunk_done(index: int, provider_used: str, fallback: bool = False, **extra: Any) -> str:
            return _format_sse(
                "chunk_done",
                {
                    "chunk_index": index,
                    "provider_used": provider_used,
                    "fallback_triggered": fallback,
                    **extra,
                },
            )

        def _error(code: str, message: str) -> str:
            return _format_sse(
                "error", {"request_id": request_id, "code": code, "message": message}
            )

        # Đã có trong cache thì trả về ngay
        cached = None if request.skip_cache else await self.cache.get(job.cache_key)
        if cached is not None:
            outcome = self._finish(
                job,
                start,
                None,
                text=cached.translated_text,
                provider_used=cached.provider_used,
                model_used=cached.model_used,
                cache_hit=True,
                format_warnings=cached.format_warnings,
            )
            yield _format_sse(
                "meta",
                {
                    **job.reply_fields(),
                    "provider_used": cached.provider_used,
                    "model_used": cached.model_used,
                    "cache_hit": True,
                    "chunk_count": 1,
                },
            )
            yield _delta(0, outcome["translated_text"])
            yield _chunk_done(0, cached.provider_used)
            yield _format_sse("done", {"request_id": request_id, **outcome})
            return

        try:
            candidates = ProviderAttempts(self.router, decision).candidates
        except AllProvidersFailedError as exc:
            self.metrics.record_error(is_private=job.is_private)
            yield _error("no_providers_available", exc.user_message)
            return

        chunks, leak_lang = self._plan_chunks(
            request, job.detected_lang, is_private=job.is_private
        )
        allowed_cjk_terms = self._allowed_cjk_terms(job.glossary)

        last_provider_used = candidates[0].name
        last_model_used = self._resolve_active_model_name(candidates[0], job.preferred_model)
        yield _format_sse(
            "meta",
            {
                **job.reply_fields(),
                "provider_used": last_provider_used,
                "model_used": last_model_used,
                "cache_hit": False,
                "chunk_count": len(chunks),
            },
        )

        assembled_chunks: list[str] = []
        total_in = 0
        total_out = 0
        fallback_triggered_any = False
        cjk_repaired_any = False

        for chunk in chunks:
            if chunk.separator:
                assembled_chunks.append(chunk.separator)
                yield _delta(chunk.index, chunk.separator)

            if chunk.is_passthrough:
                kept_text = await self._kept_text(chunk, job)
                assembled_chunks.append(kept_text)
                yield _delta(chunk.index, kept_text)
                yield _chunk_done(chunk.index, "passthrough")
                continue

            provider_req = self._chunk_request(chunk, job)
            chunk_succeeded = False
            attempts = ProviderAttempts(self.router, decision)
            for provider in attempts:
                buffer: list[str] = []
                in_tok = 0
                out_tok = 0
                try:
                    async for delta in provider.translate_stream(provider_req):
                        if delta.text:
                            buffer.append(delta.text)
                            yield _delta(chunk.index, delta.text)
                        in_tok = max(in_tok, delta.input_tokens)
                        out_tok = max(out_tok, delta.output_tokens)
                    attempts.succeeded(provider)
                    cleaned_chunk, repaired, extra_in, extra_out = await self._polish(
                        clean_translation_output("".join(buffer), source_text=chunk.text),
                        provider_req,
                        decision,
                        provider,
                        allowed_cjk_terms,
                    )
                    cjk_repaired_any = cjk_repaired_any or repaired
                    assembled_chunks.append(cleaned_chunk)
                    total_in += in_tok + extra_in
                    total_out += out_tok + extra_out
                    last_provider_used = provider.name
                    last_model_used = self._resolve_active_model_name(
                        provider, job.preferred_model
                    )
                    chunk_fallback = attempts.is_fallback(provider)
                    fallback_triggered_any = fallback_triggered_any or chunk_fallback
                    yield _chunk_done(
                        chunk.index, provider.name, chunk_fallback, cjk_repaired=repaired
                    )
                    chunk_succeeded = True
                    break
                except Exception as exc:
                    attempts.failed(provider, exc)
                    if buffer:
                        break

            if not chunk_succeeded:
                self.metrics.record_error(is_private=job.is_private)
                yield _error("translation_failed", attempts.error().user_message)
                return

        final_text = "".join(assembled_chunks)
        format_warnings = await self._check_and_cache(
            job,
            chunks,
            final_text,
            leak_lang=leak_lang,
            allowed_terms=allowed_cjk_terms,
            provider_used=last_provider_used,
            model_used=last_model_used,
            input_tokens=total_in,
            output_tokens=total_out,
        )

        outcome = self._finish(
            job,
            start,
            "translation_stream_completed",
            text=final_text,
            provider_used=last_provider_used,
            model_used=last_model_used,
            fallback_triggered=fallback_triggered_any,
            cjk_repaired=cjk_repaired_any,
            format_warnings=format_warnings,
            input_tokens=total_in,
            output_tokens=total_out,
            chunk_count=len(chunks),
        )
        yield _format_sse("done", {"request_id": request_id, **outcome})
