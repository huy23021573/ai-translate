"""Làm sạch bản dịch, kiểm tra định dạng và phát hiện chữ gốc còn sót theo ngôn ngữ đích."""

from __future__ import annotations

import re
from collections.abc import Iterable

from app.pipeline.chunker import extract_protected_fragments

# Lời mở đầu thừa mà AI hay viết, bằng tiếng Việt, Anh, Nhật, Hàn và Trung.
_PREAMBLE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"^(?:dưới\s+đây\s+là|đây\s+là|sau\s+đây\s+là)\s+bản\s+dịch(?:\s+tiếng\s+việt)?(?:\s+của\s+đoạn\s+văn(?:\s+bản)?)?\s*[:\-–]\s*",
        re.IGNORECASE,
    ),
    re.compile(r"^bản\s+dịch(?:\s+tiếng\s+việt)?\s*[:\-–]\s*", re.IGNORECASE),
    re.compile(
        r"^(?:here\s+is\s+the\s+(?:vietnamese|english|japanese|korean|chinese)?\s*translation|"
        r"(?:vietnamese|english|japanese|korean|chinese)?\s*translation)\s*[:\-–]\s*",
        re.IGNORECASE,
    ),
    re.compile(r"^(?:以下は翻訳です|翻訳結果|翻訳)\s*[:：]\s*"),
    re.compile(r"^(?:以下是翻译|翻译结果|翻译|翻譯結果|翻譯)\s*[:：]\s*"),
    re.compile(r"^(?:번역\s*결과|번역)\s*[:：]\s*"),
]

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>\s*", re.IGNORECASE)

_TAG_WRAP_RE = re.compile(
    r"^\s*<(?:translation|source_text|output)>\s*([\s\S]*?)\s*</(?:translation|source_text|output)>\s*$",
    re.IGNORECASE,
)

# Mọi chữ Hán, Hiragana/Katakana hoặc Hangul
_CJK_LEAK_RE = re.compile(
    r"[\u3040-\u309F\u30A0-\u30FF\u31F0-\u31FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]+"
)
# Words containing Vietnamese-exclusive diacritics (ă, đ, ơ, ư, stacked tone marks)
_VI_WORD_LEAK_RE = re.compile(
    r"\b[^\W\d_]*[ăđơưĂĐƠƯ\u1EA0-\u1EF9\u0128\u0129\u0168\u0169][^\W\d_]*\b"
)
_CODE_AND_URL_RE = re.compile(r"```[\s\S]*?```|`[^`\n]+`|https?://[^\s<>)\]]+")
_KEPT_NAME_RE = re.compile(
    r"[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF々]+"
    r"(?:[ \u3000][\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF々]+)?\s*\[cần kiểm tra\]"
)


def clean_translation_output(translated: str, *, source_text: str) -> str:
    """Bỏ khối suy nghĩ `<think>`, lời mở đầu của AI, thẻ XML bị lọt và dấu khối code thừa."""
    cleaned = _THINK_BLOCK_RE.sub("", translated).strip()
    if not cleaned:
        return ""

    tag_match = _TAG_WRAP_RE.match(cleaned)
    if tag_match:
        cleaned = tag_match.group(1).strip()

    if (
        not source_text.strip().startswith("```")
        and cleaned.startswith("```")
        and cleaned.endswith("```")
    ):
        inner = re.sub(r"^```[a-zA-Z0-9_\-]*\n?", "", cleaned)
        inner = re.sub(r"\n?```$", "", inner)
        cleaned = inner.strip()

    for _ in range(2):
        before = cleaned
        for pattern in _PREAMBLE_PATTERNS:
            cleaned = pattern.sub("", cleaned, count=1).strip()
        if cleaned == before:
            break

    return cleaned


def _scrub_protected_and_allowed(text: str, allowed_terms: Iterable[str]) -> str:
    scrubbed = _CODE_AND_URL_RE.sub(" ", text)
    # Tên riêng cố ý giữ chữ gốc vì không biết cách đọc
    scrubbed = _KEPT_NAME_RE.sub(" ", scrubbed)
    for term in sorted(
        {t.strip() for t in allowed_terms if t and t.strip()}, key=len, reverse=True
    ):
        scrubbed = scrubbed.replace(term, " ")
    return scrubbed


def find_leaked_cjk_segments(
    translated_text: str,
    *,
    allowed_terms: Iterable[str] = (),
) -> list[str]:
    """Trả về các cụm CJK còn sót trong bản dịch chữ Latin, không trùng nhau."""
    if not translated_text:
        return []
    scrubbed = _scrub_protected_and_allowed(translated_text, allowed_terms)
    leaks: list[str] = []
    seen: set[str] = set()
    for match in _CJK_LEAK_RE.finditer(scrubbed):
        segment = match.group(0)
        if segment not in seen:
            seen.add(segment)
            leaks.append(segment)
    return leaks


def find_leaked_vietnamese_words(
    translated_text: str,
    *,
    allowed_terms: Iterable[str] = (),
) -> list[str]:
    """Trả về các từ có dấu tiếng Việt còn sót trong bản dịch sang ngôn ngữ khác, không trùng nhau."""
    if not translated_text:
        return []
    scrubbed = _scrub_protected_and_allowed(translated_text, allowed_terms)
    leaks: list[str] = []
    seen: set[str] = set()
    for match in _VI_WORD_LEAK_RE.finditer(scrubbed):
        word = match.group(0)
        if word not in seen:
            seen.add(word)
            leaks.append(word)
    return leaks


def find_leaked_source_segments(
    translated_text: str,
    *,
    source_lang: str,
    target_lang: str,
    allowed_terms: Iterable[str] = (),
) -> list[str]:
    """Kiểm tra chữ gốc còn sót theo ngôn ngữ đích.

    - Dịch sang `vi` hoặc `en` -> tìm cụm CJK còn sót.
    - Dịch từ `vi` sang ngôn ngữ khác (`en/ja/ko/zh-CN/zh-TW`) -> tìm từ tiếng Việt còn sót.
    """
    if not translated_text or source_lang == target_lang:
        return []
    leaks: list[str] = []
    if target_lang in {"vi", "en"}:
        leaks.extend(find_leaked_cjk_segments(translated_text, allowed_terms=allowed_terms))
    if source_lang == "vi" and target_lang != "vi":
        for word in find_leaked_vietnamese_words(
            translated_text, allowed_terms=allowed_terms
        ):
            if word not in leaks:
                leaks.append(word)
    return leaks


def build_leak_retry_note(leaked_segments: list[str], *, target_lang: str = "vi") -> str:
    """Viết lời dặn sửa đúng các từ gốc còn sót."""
    from app.prompts.translation_prompt import LANG_LABELS

    target_label = LANG_LABELS.get(target_lang, target_lang)
    joined = ", ".join(f'"{seg}"' for seg in leaked_segments[:8])
    return (
        f"Câu trong thẻ <source_text> bị sót các từ ngôn ngữ nguồn chưa dịch: {joined}. "
        f"Hãy CHỈ thay thế/dịch các cụm bị sót đó sang {target_label} tự nhiên cho mượt câu, "
        f"giữ nguyên phần đã dịch đúng và định dạng. TUYỆT ĐỐI không để sót từ ngôn ngữ gốc."
    )


def find_untranslated_lines(
    source_text: str, translated_text: str, *, allowed_terms: Iterable[str] = ()
) -> list[str]:
    """Trả về các dòng văn thường của bản gốc xuất hiện y nguyên trong bản dịch."""
    terms = list(allowed_terms)
    output_lines = {" ".join(ln.split()) for ln in translated_text.splitlines()}
    source_prose = re.sub(r"```[\s\S]*?```", " ", source_text)
    unchanged: list[str] = []
    for raw_line in source_prose.splitlines():
        line = " ".join(raw_line.split())
        if not line or line not in output_lines:
            continue
        scrubbed = _scrub_protected_and_allowed(line, terms)
        # Từ viết thường giúp phân biệt câu văn với tên riêng, tựa đề và danh sách sản phẩm.
        if len(re.findall(r"\b[^\W\d_A-Z][^\W\d_]+\b", scrubbed)) >= 4:
            unchanged.append(line)
    return unchanged


def looks_truncated(source_text: str, translated_text: str, *, target_lang: str) -> bool:
    """Phát hiện bản dịch quá ngắn, không thể chứa đủ nội dung gốc (tin cậy với đích `vi`/`en`)."""
    source_len = len(source_text.strip())
    if target_lang not in {"vi", "en"} or source_len < 120:
        return False
    return len(translated_text.strip()) < source_len * 0.4


_VARIABLE_RE = re.compile(r"\{\{[^{}]+\}\}")
_LATEX_RE = re.compile(r"\$[^$\n]*[\\_^][^$\n]*\$|\\(?:tau|in|theta|alpha|beta|hat|frac|text)\b")


def has_broken_formulas(source_text: str, translated_text: str) -> bool:
    """True khi mã `{{...}}` bị mất hoặc lặp lại, hoặc model tự bịa ra LaTeX."""
    if sorted(_VARIABLE_RE.findall(source_text)) != sorted(_VARIABLE_RE.findall(translated_text)):
        return True
    return bool(_LATEX_RE.search(translated_text)) and not _LATEX_RE.search(source_text)


def build_fidelity_retry_note(target_lang: str, lost_numbers: Iterable[str] = ()) -> str:
    from app.prompts.translation_prompt import LANG_LABELS

    label = LANG_LABELS.get(target_lang, target_lang)
    numbers = ", ".join(lost_numbers)
    number_note = f" Các con số sau phải xuất hiện chính xác: {numbers}." if numbers else ""
    return (
        "Bản dịch trước bị thiếu nội dung hoặc còn câu chưa dịch. "
        f"Hãy dịch lại ĐẦY ĐỦ từng câu, từng dòng sang {label}, không lược bỏ, không tóm tắt."
        + number_note
    )


def replace_leaked_segment_cleanly(
    text: str, leaked: str, replacement: str, *, target_lang: str = "vi"
) -> str:
    """Thay cụm chữ còn sót trong câu đã dịch, chỉnh lại khoảng trắng và chữ hoa."""
    clean_repl = replacement.strip().strip("\"'.,;:。、")
    if not clean_repl:
        return text

    is_cjk_target = target_lang in {"ja", "zh-CN", "zh-TW"}

    def _repl(match: re.Match[str]) -> str:
        before = match.group(1) or ""
        after = match.group(2) or ""
        repl_val = clean_repl
        if (
            not is_cjk_target
            and before
            and before not in ".!?\n"
            and len(repl_val) > 1
            and repl_val[0].isupper()
            and repl_val[1].islower()
        ):
            repl_val = repl_val[0].lower() + repl_val[1:]
        left_space = "" if is_cjk_target else (" " if before and before.isalnum() else "")
        right_space = "" if is_cjk_target else (" " if after and after.isalnum() else "")
        return f"{before}{left_space}{repl_val}{right_space}{after}"

    pattern = re.compile(rf"(.?){re.escape(leaked)}(.?)")
    return pattern.sub(_repl, text)


def find_sentences_with_leaks(
    translated_text: str,
    *,
    source_lang: str,
    target_lang: str,
    allowed_terms: Iterable[str] = (),
) -> list[tuple[str, list[str]]]:
    """Trả về `(câu, các_cụm_còn_sót)` cho mỗi câu còn chữ gốc."""
    raw_sentences = re.split(r"(?<=[.!?。！？\n])\s+|(?<=[。！？])(?=\S)", translated_text)
    results: list[tuple[str, list[str]]] = []
    seen: set[str] = set()
    for sent in raw_sentences:
        cleaned_sent = sent.strip()
        if not cleaned_sent or cleaned_sent in seen:
            continue
        leaks = find_leaked_source_segments(
            cleaned_sent,
            source_lang=source_lang,
            target_lang=target_lang,
            allowed_terms=allowed_terms,
        )
        if leaks:
            seen.add(cleaned_sent)
            results.append((cleaned_sent, leaks))
    return results


def check_format_integrity(source_text: str, translated_text: str) -> list[str]:
    """Kiểm tra khối code, biến mẫu, URL và thẻ HTML còn nguyên sau khi dịch."""
    warnings: list[str] = []
    source_fragments = extract_protected_fragments(source_text)
    if not source_fragments:
        return warnings

    seen: set[str] = set()
    for fragment in source_fragments:
        if fragment in seen:
            continue
        seen.add(fragment)
        if fragment not in translated_text:
            label = fragment if len(fragment) <= 40 else f"{fragment[:37]}..."
            warnings.append(f"missing_preserved_fragment:{label}")
    return warnings
