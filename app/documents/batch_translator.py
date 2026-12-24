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
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from app.models.schemas import (
    DetectedLang,
    PrivacyLevel,
    SourceLang,
    TargetLang,
    TranslateRequest,
    TranslationMode,
)
from app.pipeline.cache import CachedTranslation, build_cache_key
from app.pipeline.glossary import Glossary
from app.pipeline.lang_detect import detect_language_with_mismatch
from app.pipeline.postprocess import (
    clean_translation_output,
    find_leaked_source_segments,
)
from app.pipeline.service import TranslationService
from app.prompts.translation_prompt import LANG_LABELS, is_translategemma_model
from app.providers.base import AllProvidersFailedError, ProviderError, ProviderRequest
from app.routing.router import RoutingDecision

_CJK_LANGS = {"ja", "ko", "zh-CN", "zh-TW"}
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
    stripped = _INLINE_TAG_STRIP_RE.sub("", text).strip()
    if not stripped:
        return False
    if _PURE_URL_OR_EMAIL_RE.match(stripped):
        return False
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
    input_tokens: int = 0
    output_tokens: int = 0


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
        full_user = (
            f"{batch_instruction}\n\n"
            + "\n".join(f'<seg id="{idx}">{txt}</seg>' for idx, txt in batch)
        )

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
            retry_note=batch_instruction,
            preferred_model=preferred_model if decision.is_private else None,
        )

        errors: list[str] = []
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
            except (ProviderError, Exception) as exc:
                breaker.record_failure()
                errors.append(f"{provider.name}:{exc}")
                continue

        raise AllProvidersFailedError(
            "All permitted translation providers failed during document batch.",
            is_private=decision.is_private,
            errors=errors,
        )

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
    ) -> tuple[list[str], BatchTranslationStats]:
        """Translate `segments` preserving 1-to-1 index correspondence."""
        plain_joined = "\n".join(
            _INLINE_TAG_STRIP_RE.sub("", s) for s in segments if s and s.strip()
        )
        detected_lang, actual_lang, lang_mismatch = detect_language_with_mismatch(
            plain_joined or "Hello", source_lang
        )
        effective_tone = (tone or "").strip() or self.service.settings.default_tone
        effective_base = (
            self.service.base_glossary
            if target_lang == "vi"
            else Glossary(
                terms={},
                do_not_translate=self.service.base_glossary.do_not_translate,
            )
        )
        merged_glossary = effective_base.merge(
            extra_terms=glossary or {},
            extra_dnt=do_not_translate or [],
        )
        allowed_terms = list(merged_glossary.do_not_translate) + list(
            merged_glossary.terms.values()
        )

        # Whole-document privacy firewall check upfront!
        decision = self.service.router.route(
            text=plain_joined,
            mode=mode,
            is_confidential=is_confidential,
        )
        effective_mode: TranslationMode = "internal" if decision.is_private else "public"
        effective_internal_model = (
            (internal_model or "").strip() or None if decision.is_private else None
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
            pii_detected=decision.pii_scan.has_pii,
            pii_types=list(decision.pii_scan.pii_types),
            total_segments=len(segments),
            unique_segments=len(unique_list),
        )

        if not unique_list:
            return list(segments), stats

        translated_unique: dict[int, str] = {}
        pending: list[tuple[int, str]] = []

        # Step 1: Check Translation Memory cache for each unique segment
        for u_idx, u_text in enumerate(unique_list):
            c_key = build_cache_key(
                text=u_text,
                source_lang=detected_lang,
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
                        TranslateRequest(
                            text=clean_src or raw_seg,
                            source_lang=detected_lang,
                            target_lang=target_lang,
                            mode=effective_mode,
                            internal_model=effective_internal_model,
                            tone=effective_tone,
                            is_confidential=decision.is_private,
                            glossary=glossary or {},
                            do_not_translate=do_not_translate or [],
                        )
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
        is_cjk = (
            detected_lang in _CJK_LANGS
            or actual_lang in _CJK_LANGS
            or target_lang in _CJK_LANGS
        )
        batches = self._build_batches(pending, is_cjk=is_cjk)

        for batch in batches:
            batch_plain = "\n".join(_INLINE_TAG_STRIP_RE.sub("", t) for _, t in batch)
            glossary_match = merged_glossary.filter_for_text(batch_plain)

            parsed_map: dict[int, str] = {}
            if len(batch) > 1:
                parsed_map, prov_name, mod_name, fb, in_tok, out_tok = (
                    await self._call_batch_provider(
                        batch=batch,
                        decision=decision,
                        source_lang=detected_lang,
                        target_lang=target_lang,
                        tone=effective_tone,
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
                        source_lang=detected_lang,
                        target_lang=target_lang,
                        allowed_terms=allowed_terms,
                    )
                    if cleaned
                    else []
                )

                if cleaned and not leaks:
                    translated_unique[u_idx] = cleaned
                    c_key = build_cache_key(
                        text=src_seg,
                        source_lang=detected_lang,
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
                            detected_lang=detected_lang,
                        ),
                    )
                else:
                    # Per-segment fallback using full TranslationService (includes 2-stage leak repair)
                    single_resp = await self.service.translate(
                        TranslateRequest(
                            text=src_seg,
                            source_lang=detected_lang,
                            target_lang=target_lang,
                            mode=effective_mode,
                            internal_model=effective_internal_model,
                            tone=effective_tone,
                            is_confidential=decision.is_private,
                            glossary=glossary or {},
                            do_not_translate=do_not_translate or [],
                        )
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

        return final_segments, stats
