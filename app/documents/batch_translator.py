"""Dịch các đoạn của tài liệu PDF và DOCX theo lô, giữ nguyên bố cục.

Những điều được bảo đảm:
1. Quét dữ liệu riêng tư của CẢ tài liệu trước khi dịch: chỉ cần MỘT trang hay đoạn bị `PIIGuard`
   phát hiện, hoặc `mode == "internal"`, là TOÀN BỘ file chỉ được dùng model nội bộ.
2. Đầu trang, chân trang, nhãn lặp lại chỉ dịch một lần, và có tra bộ nhớ dịch.
3. Gom các đoạn thành lô `<seg id="N">...</seg>` để dịch nhanh và thống nhất ngữ cảnh. Đoạn nào mất
   thẻ hoặc còn sót chữ gốc thì tự dịch lại riêng qua `TranslationService`.
"""

from __future__ import annotations

import asyncio
import functools
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from app.documents.inline_math import MATH_TOKEN_RE
from app.documents.inline_tags import (
    bold_phrases,
    count_bold,
    from_markdown,
    from_quotes,
    mark_phrases,
    strip_tags,
    to_markdown,
    to_quotes,
)
from app.documents.options import TranslationOptions
from app.models.schemas import (
    DetectedLang,
    PrivacyLevel,
    TargetLang,
    TranslateRequest,
    TranslateResponse,
    TranslationMode,
)
from app.pipeline.academic import (
    capitalize_heading,
    gloss_first_grounding,
    is_academic,
    is_english_label,
    missing_numbers,
    reference_flags,
    restore_citations,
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
from app.providers.base import (
    AllProvidersFailedError,
    ProviderRequest,
    ProviderResult,
    TranslationProvider,
)
from app.providers.script_guard import GUARDED_LANGS
from app.routing.fallback import ProviderAttempts
from app.routing.router import RoutingDecision

_SEG_TAG_RE = re.compile(r'<seg\s+id=["\']?(\d+)["\']?\s*>([\s\S]*?)</seg>', re.IGNORECASE)
# Thẻ `<r0>...</r0>` đánh dấu kiểu chữ trong câu
_INLINE_TAG_STRIP_RE = re.compile(r"</?r\d+>")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Chuỗi không có chữ cái nào (số, ngày, ký hiệu, tiền tệ) hoặc chỉ là URL
_PURE_URL_OR_EMAIL_RE = re.compile(
    r"^(?:https?://\S+|[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})$"
)
# Số liệu viết gọn trong bảng (`100K`, `1.5M`), giữ nguyên để không bị viết dài ra
_SHORT_NUMBER_RE = re.compile(r"^[+\-~≈<>]?\d+(?:[.,]\d+)*\s?[KMBG]$")

ProgressCallback = Callable[[int, int, str], Awaitable[None] | None]
# Nhận vị trí của đoạn và bản dịch khi cả nhóm đã xong. Danh sách trả về mới là bản cuối:
# cách dùng từ học thuật chỉ được chỉnh ở đó.
SegmentCallback = Callable[[int, str], None]
# Khi có người đang xem, dịch và hiện mỗi lần chừng này đoạn, từ trên xuống dưới
LIVE_GROUP_SIZE = 5
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
# Hết câu rồi đến chữ hoa hoặc chữ Á Đông, nên "et al. (2019)" không bị cắt
_SENTENCE_GAP_RE = re.compile(
    r"(?<=[。！？．])|(?:(?<=[^\W\d_]{2}[.!?])|(?<=[)\]\d][.!?]))\s+(?=[^\W\d_])(?![a-z])"
)
# Số đoạn đã dịch đưa kèm mỗi lô, và độ dài tối đa của từng đoạn
_MAX_EXAMPLES, _MAX_EXAMPLE_CHARS = 3, 400


# Nhãn ngắn không có số; cả nhãn có thể nằm trong một thẻ đậm
_LABEL_RE = re.compile(r"(?P<open><r(?P<n>\d+)>)?(?P<text>[^\W\d_][^<>{}\n*\d]{0,29})(?P<close></r(?P=n)>)?")


def label_runs(
    group: list[tuple[int, str]], langs: list[Any], skipped: set[int]
) -> list[list[tuple[int, str]]]:
    """Các dãy từ 2 đến 8 nhãn ngắn liền nhau, cùng ngôn ngữ."""
    runs: list[list[tuple[int, str]]] = [[]]
    for u_idx, text in group:
        match = _LABEL_RE.fullmatch(text)
        short = match is not None and bool(match["open"]) == bool(match["close"]) and len(match["text"].split()) <= 4
        # Tiếng Trung, Nhật viết liền nên phải đếm theo chữ
        short = short and len(_CJK_CHAR_RE.findall(match["text"])) <= 12
        if not short or u_idx in skipped or re.search(r"[.!?。！？:：]$", match["text"]):
            runs.append([])
            continue
        last = runs[-1]
        if last and (len(last) >= 8 or last[-1][0] != u_idx - 1 or langs[last[-1][0]] != langs[u_idx]):
            runs.append([])
        runs[-1].append((u_idx, text))
    return [run for run in runs if len(run) >= 2]


def is_translatable_segment(text: str) -> bool:
    """True nếu đoạn có chữ thật sự cần dịch."""
    stripped = MATH_TOKEN_RE.sub("", _INLINE_TAG_STRIP_RE.sub("", text)).strip()
    if not stripped:
        return False
    if _PURE_URL_OR_EMAIL_RE.match(stripped) or _SHORT_NUMBER_RE.match(stripped):
        return False
    if len(stripped) == 1 and stripped.isascii():
        return False  # Nhãn như `A`, `B` trong bảng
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

    def add_call(
        self, provider: str, model: str, fallback: bool, input_tokens: int, output_tokens: int
    ) -> None:
        """Cộng thêm số liệu của một lần gọi model."""
        self.provider_used = provider
        self.model_used = model
        self.fallback_triggered = self.fallback_triggered or fallback
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens

    def add_response(self, reply: TranslateResponse) -> None:
        self.add_call(
            reply.provider_used,
            reply.model_used,
            reply.fallback_triggered,
            reply.input_tokens,
            reply.output_tokens,
        )


def merge_stats(
    total: BatchTranslationStats | None, part: BatchTranslationStats
) -> BatchTranslationStats:
    """Cộng số liệu của một phần đã dịch vào các phần trước."""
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
    """Những gì các phần của một tài liệu dùng chung khi được dịch lần lượt.

    `text` là chữ của CẢ tài liệu: phần quét riêng tư và nhận diện ngôn ngữ dùng nó trước khi gửi
    phần đầu tiên, nên một trang ở cuối vẫn khóa được cả file vào model nội bộ.
    """

    text: str
    private: bool = False
    pii_types: list[str] = field(default_factory=list)
    language: tuple[DetectedLang, DetectedLang, bool] | None = None
    history: list[str] = field(default_factory=list)
    translations: dict[str, str] = field(default_factory=dict)
    grounding_glossed: bool = False


def _term_pieces(text: str) -> set[str]:
    """Các mẩu chữ dùng để so hai đoạn: từ dài, từ katakana và cặp chữ Hán hoặc Hangul liền nhau."""
    pieces = {w.lower() for w in re.findall(r"[^\W\d_]{5,}", text) if not _CJK_CHAR_RE.search(w)}
    pieces.update(re.findall(r"[\u30a1-\u30ff]{3,}", text))
    for run in re.findall(r"[\u3400-\u9fff]{2,}|[\uac00-\ud7af]{2,}", text):
        pieces.update(run[i : i + 2] for i in range(len(run) - 1))
    return pieces


def _aligned_sentences(source: str, translated: str) -> list[tuple[str, str]]:
    """Tách đoạn dài thành từng cặp câu, chỉ khi hai bên có cùng số câu."""
    if len(source) <= _MAX_EXAMPLE_CHARS // 2:
        return [(source, translated)]
    sentences = [
        [part.strip() for part in _SENTENCE_GAP_RE.split(text) if part.strip()]
        for text in (source, translated)
    ]
    if len(sentences[0]) != len(sentences[1]):
        return [(source, translated)]
    return list(zip(*sentences))


def similar_translations(text: str, earlier: list[tuple[str, str]]) -> str:
    """Vài đoạn đã dịch có chung nhiều thuật ngữ nhất với `text`, để model dùng lại cách dịch cũ."""
    wanted = _term_pieces(text)
    pool = [
        (src, out, _term_pieces(src))
        for pair in earlier
        for src, out in _aligned_sentences(*pair)
        if 12 <= len(src) <= _MAX_EXAMPLE_CHARS
    ]
    seen_in = Counter(piece for *_, pieces in pool for piece in pieces)
    chosen: list[str] = []
    for _ in range(_MAX_EXAMPLES):
        # Từ xuất hiện khắp tài liệu thì ít giá trị hơn từ hiếm
        best = max(
            pool, key=lambda item: sum(1 / seen_in[p] ** 0.5 for p in item[2] & wanted), default=None
        )
        if best is None or len(best[2] & wanted) < 2:
            break
        chosen.append(f"{best[0]}\n=> {best[1]}")
        wanted -= best[2]
        pool.remove(best)
    return "\n".join(chosen)


def _keep_outer_space(source: str, translated: str) -> str:
    leading = source[: len(source) - len(source.lstrip())]
    trailing = source[len(source.rstrip()) :]
    return f"{leading}{translated}{trailing}"


def _explain_document_lock(translate):
    """Thêm vào lỗi các loại dữ liệu cá nhân tìm thấy trong cả tài liệu.

    Từng đoạn được gửi đi khi đã đánh dấu bảo mật, nên lỗi của riêng đoạn đó không biết lý do.
    """

    @functools.wraps(translate)
    async def wrapper(self, segments, **kwargs):
        try:
            return await translate(self, segments, **kwargs)
        except AllProvidersFailedError as exc:
            context = kwargs.get("context")
            if context is not None:
                exc.pii_types = list(context.pii_types)
            raise

    return wrapper


class BatchSegmentTranslator:
    """Dịch danh sách đoạn văn của tài liệu và giữ các thẻ cấu trúc."""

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

    async def _stream_batch(
        self,
        provider: TranslationProvider,
        request: ProviderRequest,
    ) -> ProviderResult:
        """Như `provider.translate`, nhưng chỉ tính hết giờ khi model im lặng."""
        text = ""
        model_name, in_tok, out_tok = "", 0, 0
        async for delta in provider.translate_stream(request):
            text += delta.text
            model_name = delta.model_name or model_name
            in_tok = max(in_tok, delta.input_tokens)
            out_tok = max(out_tok, delta.output_tokens)
        return ProviderResult(
            translated_text=text,
            provider_name=provider.name,
            model_name=model_name
            or self.service._resolve_active_model_name(provider, request.preferred_model),
            input_tokens=in_tok,
            output_tokens=out_tok,
        )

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
        stream: bool = False,
    ) -> tuple[dict[int, str], str, str, bool, int, int]:
        """Dịch một lô `(idx, text)` theo dạng XML `<seg id="idx">...</seg>`."""
        target_label = LANG_LABELS.get(target_lang, target_lang)
        batch_instruction = (
            "ĐỊNH DẠNG ĐẦU RA BẮT BUỘC CHO DỊCH TÀI LIỆU:\n"
            f"- Mỗi đoạn nguồn nằm trong thẻ `<seg id=\"N\">...</seg>`. Hãy dịch từng đoạn sang {target_label} "
            "và trả về ĐÚNG các thẻ `<seg id=\"N\">bản dịch</seg>` tương ứng theo đúng thứ tự `id`.\n"
            "- KHÔNG gộp thẻ, KHÔNG bỏ sót thẻ nào, KHÔNG thêm bất kỳ lời dẫn hay giải thích nào ngoài các thẻ `<seg>`.\n"
            "- Nếu bên trong đoạn có thẻ định dạng inline như `<r0>...</r0>`, `<r1>...</r1>`, hãy giữ nguyên cặp thẻ đó bao quanh từ tương ứng sau khi dịch."
        )
        if strict_terms:
            # Bảng thuật ngữ nằm xa ở đầu prompt nên model hay bỏ qua, phải nhắc lại sát đoạn cần dịch
            required = "; ".join(f'"{src}" là "{tgt}"' for src, tgt in strict_terms.items())
            batch_instruction += f"\n- Thuật ngữ có trong các đoạn này PHẢI dịch đúng như sau: {required}."
        # Lời dặn chỉ nằm trong system prompt: `text` chỉ được chứa nội dung gốc.
        full_user = "\n".join(f'<seg id="{idx}">{txt}</seg>' for idx, txt in batch)

        provider_req = ProviderRequest(
            text=full_user,
            source_lang=source_lang,
            target_lang=target_lang,
            tone=tone,
            glossary_section=glossary_section,
            previous_context=previous_context,
            retry_note=batch_instruction,
            preferred_model=preferred_model if decision.is_private else None,
            # Dùng khi phải chuyển sang TranslateGemma, model này không đọc bảng thuật ngữ trong prompt
            strict_terms=strict_terms or {},
            strict_dnt=strict_dnt or [],
        )

        async def _send(provider: TranslationProvider) -> ProviderResult:
            if stream and provider.supports_streaming:
                return await self._stream_batch(provider, provider_req)
            return await provider.translate(provider_req)

        answer = await ProviderAttempts(self.service.router, decision).call(_send)
        parsed = {
            int(match.group(1)): match.group(2).strip()
            for match in _SEG_TAG_RE.finditer(answer.result.translated_text)
        }
        return (
            parsed,
            answer.result.provider_name,
            answer.result.model_name,
            answer.fallback_triggered,
            answer.result.input_tokens,
            answer.result.output_tokens,
        )

    @_explain_document_lock
    async def translate_segments(
        self,
        segments: list[str],
        *,
        options: TranslationOptions | None = None,
        progress_cb: ProgressCallback | None = None,
        segment_cb: SegmentCallback | None = None,
        context: DocumentContext | None = None,
    ) -> tuple[list[str], BatchTranslationStats]:
        """Dịch `segments`, mỗi đoạn vào ứng với đúng một đoạn ra.

        Truyền cùng một `context` cho mọi phần của tài liệu được dịch từng phần.
        """
        options = options or TranslationOptions()
        target_lang = options.target_lang
        plain_joined = "\n".join(
            _INLINE_TAG_STRIP_RE.sub("", s) for s in segments if s and s.strip()
        )
        language = context.language if context else None
        if language is None:
            document_text = context.text if context else plain_joined
            language = resolve_source_language(document_text or plain_joined or "Hello", options.source_lang)
            if context:
                context.language = language
        detected_lang, actual_lang, lang_mismatch = language
        effective_tone = (options.tone or "").strip() or self.service.settings.default_tone
        effective_base = (
            self.service.base_glossary
            if target_lang == "vi"
            else Glossary(
                terms={},
                do_not_translate=self.service.base_glossary.do_not_translate,
            )
        )
        academic = is_academic(options.tone, target_lang)
        effective_base = with_academic_terms(effective_base, options.tone, target_lang)
        merged_glossary = effective_base.merge(
            extra_terms=options.glossary,
            extra_dnt=options.do_not_translate,
        )
        allowed_terms = list(merged_glossary.do_not_translate) + list(
            merged_glossary.terms.values()
        )

        # Kiểm tra riêng tư của cả tài liệu ngay từ đầu!
        if context and not context.history:
            whole = self.service.router.route(
                text=context.text, mode=options.mode, is_confidential=options.is_confidential
            )
            context.private = whole.is_private
            context.pii_types = list(whole.pii_scan.pii_types)
        decision = self.service.router.route(
            text=plain_joined,
            mode=options.mode,
            is_confidential=options.is_confidential or bool(context and context.private),
        )
        pii_types = list(decision.pii_scan.pii_types)
        if context:
            context.private = decision.is_private
            pii_types = list(dict.fromkeys([*context.pii_types, *pii_types]))
            context.pii_types = pii_types
        effective_mode: TranslationMode = "internal" if decision.is_private else "public"
        effective_internal_model = (
            self.service.resolve_internal_model(options.internal_model, options.tone)
            if decision.is_private
            else None
        )

        # Bỏ các đoạn trùng nhau nhưng nhớ vị trí ban đầu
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

        def _cache_key(text: str, lang: DetectedLang) -> str:
            return build_cache_key(
                text=text,
                source_lang=lang,
                target_lang=target_lang,
                tone=effective_tone,
                glossary_version=merged_glossary.version,
                privacy_level=decision.privacy_level,
                model_hint=effective_internal_model or "",
            )

        def _segment_request(text: str, lang: DetectedLang, context: str = "") -> TranslateRequest:
            return TranslateRequest(
                text=text,
                source_lang=lang,
                target_lang=target_lang,
                mode=effective_mode,
                internal_model=effective_internal_model,
                tone=effective_tone,
                is_confidential=decision.is_private,
                glossary=options.glossary,
                do_not_translate=options.do_not_translate,
                document_context=context,
            )

        # Phần đầu bài báo (tên bài, tác giả, tóm tắt) cho model biết các lô đang nói về gì
        paper_start = ""
        # Email không nằm trong các đoạn cần dịch, nhưng tên chữ Hán phải đọc theo nó.
        # Đây là thông tin cá nhân nên chỉ đưa cho model nội bộ
        author_emails = ""
        if academic and context is not None and decision.is_private:
            author_emails = ", ".join(dict.fromkeys(_EMAIL_RE.findall(context.text[:4000])))[:400]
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

        positions: dict[int | None, list[int]] = {}
        for position, u_idx in enumerate(segment_to_unique):
            positions.setdefault(u_idx, []).append(position)

        def _show(u_idx: int, text: str) -> None:
            if segment_cb is None:
                return
            for position in positions.get(u_idx, []):
                segment_cb(position, _keep_outer_space(segments[position], text))

        def _checked(src_seg: str, candidate: str, lang: DetectedLang) -> str:
            """Trả về bản dịch đã làm sạch, hoặc "" nếu phải dịch lại đoạn này."""
            cleaned = clean_translation_output(candidate, source_text=src_seg) if candidate else ""
            if not cleaned:
                return ""
            plain_src = _INLINE_TAG_STRIP_RE.sub("", src_seg)
            if academic:
                cleaned = restore_citations(plain_src, cleaned)
            plain_cleaned = _INLINE_TAG_STRIP_RE.sub("", cleaned)
            leaks = find_leaked_source_segments(
                plain_cleaned,
                source_lang=lang,
                target_lang=target_lang,
                allowed_terms=allowed_terms,
                source_text=plain_src,
            )
            unfaithful = lang != target_lang and bool(
                find_untranslated_lines(plain_src, plain_cleaned, allowed_terms=allowed_terms)
                or looks_truncated(plain_src, plain_cleaned, target_lang=target_lang)
                or has_broken_formulas(plain_src, plain_cleaned)
                or (academic and missing_numbers(plain_src, plain_cleaned))
            )
            return "" if leaks or unfaithful else cleaned

        def _context_for(u_idx: int, texts: list[str]) -> str:
            position = len(earlier) + u_idx
            recent = "\n".join(running_text[max(0, position - 2) : position])[-600:]
            if author_emails and position < 20:
                recent = f"[Email tác giả, cho biết cách đọc tên người]\n{author_emails}\n{recent}"
            if paper_start and position > 2:
                recent = f"[Phần đầu bài]\n{paper_start}\n[Đoạn ngay trước]\n{recent}"
            if target_lang != "vi":
                return recent
            done = dict(context.translations) if context else {}
            done.update((unique_list[u], t) for u, t in translated_unique.items() if u not in reference_unique)
            examples = similar_translations(
                "\n".join(texts),
                [tuple(_INLINE_TAG_STRIP_RE.sub("", t) for t in pair) for pair in done.items() if pair[0] != pair[1]],
            )
            if examples:
                recent += f"\n[Đã dịch trong tài liệu này, thuật ngữ trùng thì dịch y như vậy]\n{examples}"
            return recent

        if context:
            # Đầu trang và nhãn lặp lại thì trang nào cũng giống nhau
            for u_idx, u_text in enumerate(unique_list):
                if u_idx not in reference_unique and u_text in context.translations:
                    translated_unique.setdefault(u_idx, context.translations[u_text])

        # Mỗi đoạn giữ ngôn ngữ nguồn riêng; ngôn ngữ của tài liệu chỉ dùng cho đoạn không rõ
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

        # Bước 1: tra bộ nhớ dịch cho từng đoạn
        for u_idx, u_text in enumerate(unique_list):
            if u_idx in translated_unique:
                continue
            cached = await self.service.cache.get(_cache_key(u_text, segment_langs[u_idx]))
            if cached is not None:
                translated_unique[u_idx] = cached.translated_text
                stats.cache_hits += 1
                stats.provider_used = stats.provider_used or cached.provider_used
                stats.model_used = stats.model_used or cached.model_used
            else:
                pending.append((u_idx, u_text))

        total_unique = len(unique_list)
        done_count = len(translated_unique)
        if segment_cb is not None:
            for position in positions.get(None, []):
                segment_cb(position, segments[position])
        for u_idx, text in translated_unique.items():
            _show(u_idx, text)
        await self._notify(progress_cb, done_count, total_unique, "translating")

        # Xem model được ưu tiên có phải TranslateGemma không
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

        group_size = LIVE_GROUP_SIZE if segment_cb is not None else max(1, len(pending))
        groups = [pending[i : i + group_size] for i in range(0, len(pending), group_size)]

        if use_native_single_segment and groups:
            # Đường riêng cho TranslateGemma: gửi chữ thuần, không có thẻ `<seg>` hay `<rN>`.
            # Từ in đậm được đánh dấu `**như thế này**`, model sẽ tự giữ lại.
            sem = asyncio.Semaphore(4)

            async def _recover_bold(source: str, first: str, numbers: list[int], lang: DetectedLang) -> str:
                """Model bỏ dấu đậm: dịch lại với ngoặc kép, chưa được thì dịch riêng từng cụm rồi tìm trong câu."""
                phrases = bold_phrases(source)
                if len(phrases) != len(numbers):
                    return first
                if quoted := to_quotes(source):
                    answer = await self.service.translate(_segment_request(quoted, lang))
                    stats.add_response(answer)
                    again = from_quotes(answer.translated_text, numbers, phrases)
                    kept = set(MATH_TOKEN_RE.findall(first)) <= set(MATH_TOKEN_RE.findall(again))
                    if again and kept:
                        return again
                answers = [await self.service.translate(_segment_request(p, lang)) for p in phrases[:4]]
                for answer in answers:
                    stats.add_response(answer)
                found = mark_phrases(strip_tags(first), [a.translated_text for a in answers], numbers)
                return found if count_bold(found) >= count_bold(first) else first

            async def _translate_one_tg(u_idx: int, raw_seg: str) -> None:
                nonlocal done_count
                marked, tag_numbers = to_markdown(raw_seg)
                clean_src = marked.strip()
                async with sem:
                    single_resp = await self.service.translate(
                        _segment_request(clean_src or raw_seg, segment_langs[u_idx])
                    )
                translated_unique[u_idx] = from_markdown(
                    single_resp.translated_text, tag_numbers, clean_src
                )
                if count_bold(translated_unique[u_idx]) < len(tag_numbers) <= 6:
                    async with sem:
                        translated_unique[u_idx] = await _recover_bold(
                            clean_src, translated_unique[u_idx], tag_numbers, segment_langs[u_idx]
                        )
                stats.add_response(single_resp)
                done_count += 1
                await self._notify(progress_cb, done_count, total_unique, "translating")

            async def _translate_labels(run: list[tuple[int, str]]) -> None:
                """Dịch chung các nhãn ngắn đứng cạnh nhau: `Minutes` cạnh `Error rate` là phút, không phải biên bản."""
                nonlocal done_count
                labels = [_LABEL_RE.fullmatch(text) for _, text in run]
                sources = [m["text"] for m in labels if m]
                async with sem:
                    answer = await self.service.translate(
                        _segment_request("\n".join(sources), segment_langs[run[0][0]])
                    )
                stats.add_response(answer)
                lines = [line.strip() for line in answer.translated_text.split("\n") if line.strip()]
                if len(lines) != len(run):
                    return
                for (u_idx, _), label, line in zip(run, labels, lines):
                    text = _checked(label["text"], line, segment_langs[u_idx]) if label else ""
                    if not text or "**" in text:
                        continue
                    translated_unique[u_idx] = f"{label['open'] or ''}{text}{label['close'] or ''}"
                    done_count += 1
                await self._notify(progress_cb, done_count, total_unique, "translating")

            for group in groups:
                skipped = {i for i, _ in group if i in mixed_segments}
                # Lào, Khmer phải dịch từng dòng nên không gộp
                runs = [] if target_lang in GUARDED_LANGS else label_runs(group, segment_langs, skipped)
                await asyncio.gather(*(_translate_labels(run) for run in runs))
                await asyncio.gather(*(_translate_one_tg(i, s) for i, s in group if i not in translated_unique))
                for u_idx, _ in group:
                    _show(u_idx, translated_unique[u_idx])
            groups = []

        # Bước 2: dịch theo lô các đoạn còn lại (Qwen3 / Gemini / giả lập)
        # Mỗi lô chỉ có một ngôn ngữ nguồn; lô cuối của nhóm còn kèm danh sách đoạn cần hiện
        batches: list[tuple[DetectedLang, list[tuple[int, str]], list[int]]] = []
        for group in groups:
            by_lang: dict[DetectedLang, list[tuple[int, str]]] = {}
            for item in group:
                by_lang.setdefault(segment_langs[item[0]], []).append(item)
            group_batches = [
                (lang, batch)
                for lang, items in by_lang.items()
                for batch in self._build_batches(
                    items,
                    # Model trên mạng xử lý được cả đoạn dài của bài báo trong một lô
                    is_cjk=(lang in CJK_LANGS or target_lang in CJK_LANGS)
                    and not (academic and not decision.is_private),
                )
            ]
            for n, (lang, batch) in enumerate(group_batches, start=1):
                finished = [u for u, _ in group] if n == len(group_batches) else []
                batches.append((lang, batch, finished))

        for batch_lang, batch, finished in batches:
            batch_context = _context_for(batch[0][0], [t for _, t in batch])
            batch_plain = "\n".join(_INLINE_TAG_STRIP_RE.sub("", t) for _, t in batch)
            glossary_match = merged_glossary.filter_for_text(batch_plain)

            strict_terms, strict_dnt = self.service._build_strict_glossary_payload(
                glossary_match, options.do_not_translate
            )

            parsed_map: dict[int, str] = {}
            # Lời dặn giữ thẻ chỉ có trong prompt dịch theo lô
            if len(batch) > 1 or _INLINE_TAG_STRIP_RE.search(batch[0][1]):
                parsed_map, *usage = (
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
                        stream=segment_cb is not None,
                    )
                )
                stats.add_call(*usage)

            # Kiểm tra từng đoạn của lô; đoạn thiếu hoặc còn sót chữ gốc thì dịch lại riêng
            for u_idx, src_seg in batch:
                cleaned = _checked(src_seg, parsed_map.get(u_idx, ""), batch_lang)
                if cleaned and u_idx not in mixed_segments:
                    translated_unique[u_idx] = cleaned
                    await self.service.cache.set(
                        _cache_key(src_seg, batch_lang),
                        CachedTranslation(
                            translated_text=cleaned,
                            provider_used=stats.provider_used or "llm",
                            model_used=stats.model_used or "llm",
                            detected_lang=batch_lang,
                        ),
                    )
                else:
                    # Dịch lại riêng từng đoạn qua TranslationService (có sửa chữ sót 2 bước)
                    single_resp = await self.service.translate(
                        _segment_request(src_seg, batch_lang, _context_for(u_idx, [src_seg]))
                    )
                    translated_unique[u_idx] = single_resp.translated_text
                    stats.add_response(single_resp)

                done_count += 1
                await self._notify(progress_cb, done_count, total_unique, "translating")

            for u_idx in finished:
                _show(u_idx, translated_unique[u_idx])

        if context:
            context.translations.update(
                (unique_list[u], text)
                for u, text in translated_unique.items()
                if u not in reference_unique
            )

        # Bước 3: ghép lại danh sách theo đúng thứ tự, giữ khoảng trắng đầu và cuối
        final_segments: list[str] = []
        for idx, orig in enumerate(segments):
            u_idx = segment_to_unique[idx]
            if u_idx is None:
                final_segments.append(orig)
                continue
            translated_core = translated_unique.get(u_idx, orig.strip())
            if academic:
                translated_core = restore_citations(orig, translated_core)
            final_segments.append(_keep_outer_space(orig, translated_core))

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
