"""Đọc bảng thuật ngữ, lọc từ cần dùng (tiết kiệm token) và tạo phiên bản cho cache."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_CJK_RE = re.compile(r"[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]")


def _contains_cjk(term: str) -> bool:
    return bool(_CJK_RE.search(term))


def _term_in_text(term: str, text: str) -> bool:
    if not term:
        return False
    if _contains_cjk(term):
        return term in text
    # Với từ Latin/tiếng Anh, khớp theo ranh giới từ để 'main'
    # KHÔNG khớp bên trong 'domain' hay 'maintain'.
    escaped = re.escape(term)
    pattern = rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])"
    return bool(re.search(pattern, text, flags=re.IGNORECASE))


@dataclass(slots=True)
class GlossaryMatch:
    terms: dict[str, str] = field(default_factory=dict)
    do_not_translate: list[str] = field(default_factory=list)

    @property
    def has_matches(self) -> bool:
        return bool(self.terms or self.do_not_translate)

    @property
    def matched_keys(self) -> list[str]:
        return list(self.terms.keys()) + list(self.do_not_translate)

    def format_prompt_section(self) -> str:
        """Viết các thuật ngữ khớp được thành đoạn để chèn vào system prompt."""
        if not self.has_matches:
            return ""
        lines = ["TỪ ĐIỂN THUẬT NGỮ BẮT BUỘC (GLOSSARY):"]
        for src, tgt in self.terms.items():
            lines.append(f'- "{src}" -> "{tgt}"')
        for dnt in self.do_not_translate:
            lines.append(f'- Giữ nguyên không dịch: "{dnt}"')
        return "\n".join(lines)


@dataclass(slots=True)
class Glossary:
    terms: dict[str, str] = field(default_factory=dict)
    do_not_translate: list[str] = field(default_factory=list)
    version: str = "empty"

    @classmethod
    def from_file(cls, path: str | Path) -> Glossary:
        file_path = Path(path)
        if not file_path.exists():
            return cls()
        raw = yaml.safe_load(file_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            return cls()
        terms = {
            str(k).strip(): str(v).strip()
            for k, v in (raw.get("terms") or {}).items()
            if str(k).strip() and str(v).strip()
        }
        dnt = [
            str(item).strip()
            for item in (raw.get("do_not_translate") or [])
            if str(item).strip()
        ]
        version = str(raw.get("version") or "").strip() or compute_glossary_version(terms, dnt)
        return cls(terms=terms, do_not_translate=dnt, version=version)

    def merge(
        self,
        *,
        extra_terms: dict[str, str] | None = None,
        extra_dnt: list[str] | None = None,
    ) -> Glossary:
        """Trả về Glossary mới, ghép bảng gốc với thuật ngữ riêng của yêu cầu."""
        merged_terms = dict(self.terms)
        if extra_terms:
            for k, v in extra_terms.items():
                ks, vs = str(k).strip(), str(v).strip()
                if ks and vs:
                    merged_terms[ks] = vs

        merged_dnt = list(self.do_not_translate)
        seen_dnt = {item.lower() for item in merged_dnt}
        if extra_dnt:
            for item in extra_dnt:
                cleaned = str(item).strip()
                if cleaned and cleaned.lower() not in seen_dnt:
                    merged_dnt.append(cleaned)
                    seen_dnt.add(cleaned.lower())

        version = compute_glossary_version(merged_terms, merged_dnt)
        return Glossary(terms=merged_terms, do_not_translate=merged_dnt, version=version)

    def filter_for_text(self, text: str) -> GlossaryMatch:
        """CHỈ trả về các thuật ngữ và từ không dịch thật sự có trong `text`."""
        matched_terms = {
            src: tgt for src, tgt in self.terms.items() if _term_in_text(src, text)
        }
        matched_dnt = [
            term for term in self.do_not_translate if _term_in_text(term, text)
        ]
        return GlossaryMatch(terms=matched_terms, do_not_translate=matched_dnt)


def compute_glossary_version(terms: dict[str, str], do_not_translate: list[str]) -> str:
    """Mã băm ngắn của bảng thuật ngữ, luôn giống nhau, dùng làm khóa bộ nhớ dịch."""
    canonical = json.dumps(
        {
            "terms": dict(sorted(terms.items(), key=lambda kv: kv[0].lower())),
            "dnt": sorted({t.strip() for t in do_not_translate}, key=str.lower),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


_PROTECTED_SKIP_SPAN_RE = re.compile(
    r"```[\s\S]*?```|`[^`\n]+`|https?://\S+",
    re.MULTILINE,
)
# Từ tiếng Anh viết thường trong danh sách không dịch mặc định (vốn dành cho tên nhánh git như `main`),
# KHÔNG được che trong câu văn thường, trừ khi người dùng yêu cầu rõ.
_AMBIGUOUS_DEFAULT_DNT = {"main", "master"}


def protect_terms_for_mt(
    text: str,
    *,
    terms: dict[str, str] | None = None,
    do_not_translate: list[str] | None = None,
) -> tuple[str, dict[str, str]]:
    """Che thuật ngữ và từ không dịch bằng mã trung tính (`ZXK00Q`) cho model chuyên dịch.

    Model chuyên dịch như `TranslateGemma` dùng khuôn prompt cứng, không có chỗ đưa bảng thuật ngữ.
    Che thuật ngữ rồi trả lại sau khi dịch giúp dùng đúng 100% thuật ngữ mà prompt vẫn sạch.
    """
    if not text or (not terms and not do_not_translate):
        return text, {}

    # Gom `(từ gốc, từ thay thế, có phải từ không dịch)`, từ dài xếp trước
    candidates: list[tuple[str, str, bool]] = []
    seen_lower: set[str] = set()

    for src, tgt in (terms or {}).items():
        s_clean, t_clean = src.strip(), tgt.strip()
        if s_clean and t_clean and s_clean.lower() not in seen_lower:
            candidates.append((s_clean, t_clean, False))
            seen_lower.add(s_clean.lower())

    for dnt in do_not_translate or []:
        d_clean = dnt.strip()
        if not d_clean or d_clean.lower() in seen_lower:
            continue
        candidates.append((d_clean, d_clean, True))
        seen_lower.add(d_clean.lower())

    if not candidates:
        return text, {}

    candidates.sort(key=lambda item: len(item[0]), reverse=True)

    # Tách phần không được đụng (khối code / code trong câu / URL) và phần chữ thường
    segments: list[tuple[bool, str]] = []
    last_end = 0
    for m in _PROTECTED_SKIP_SPAN_RE.finditer(text):
        if m.start() > last_end:
            segments.append((False, text[last_end : m.start()]))
        segments.append((True, m.group(0)))
        last_end = m.end()
    if last_end < len(text):
        segments.append((False, text[last_end:]))

    token_map: dict[str, str] = {}
    counter = 0

    def _mask_chunk(chunk: str) -> str:
        nonlocal counter
        out = chunk
        for src_term, target_val, is_dnt in candidates:
            if _contains_cjk(src_term):
                pat = re.compile(re.escape(src_term))
            else:
                # Với từ viết tắt ngắn toàn chữ hoa (API, JWT, SQL), phân biệt chữ hoa chữ thường
                flags = 0 if (src_term.isupper() and len(src_term) <= 5) else re.IGNORECASE
                pat = re.compile(
                    rf"(?<![A-Za-z0-9_]){re.escape(src_term)}(?![A-Za-z0-9_])",
                    flags=flags,
                )

            def _repl(
                match_obj: re.Match[str], is_dnt: bool = is_dnt, target_val: str = target_val
            ) -> str:
                nonlocal counter
                tok = f"ZXK{counter:02d}Q"
                counter += 1
                token_map[tok] = match_obj.group(0) if is_dnt else target_val
                return tok

            out = pat.sub(_repl, out)
        return out

    rebuilt = "".join(
        seg_text if is_protected else _mask_chunk(seg_text)
        for is_protected, seg_text in segments
    )
    return rebuilt, token_map


def restore_protected_terms(translated_text: str, token_map: dict[str, str]) -> str:
    """Đổi mã `ZXK00Q` về lại đúng thuật ngữ đích hoặc từ không dịch."""
    if not translated_text or not token_map:
        return translated_text
    out = translated_text
    for tok, replacement in token_map.items():
        # Vẫn khớp `ZXK00Q` dù model đổi chữ hoa/thường hoặc chèn khoảng trắng nhỏ quanh số
        num_part = tok[3:-1]
        flex_re = re.compile(rf"ZXK\s*{re.escape(num_part)}\s*Q", flags=re.IGNORECASE)
        out = flex_re.sub(lambda _m, r=replacement: r, out)
    return out


def filter_safe_default_dnt(dnt_list: list[str], explicit_user_dnt: list[str]) -> list[str]:
    """Bỏ các từ mặc định viết thường dễ nhầm (như 'main'), trừ khi người dùng yêu cầu rõ."""
    explicit_lower = {t.strip().lower() for t in explicit_user_dnt if t.strip()}
    return [
        t
        for t in dnt_list
        if t.strip().lower() not in _AMBIGUOUS_DEFAULT_DNT or t.strip().lower() in explicit_lower
    ]
