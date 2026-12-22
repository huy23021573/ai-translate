"""Glossary loading, smart term filtering (to save tokens), and cache versioning."""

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
    # Use word-boundary matching for Latin/English terms so e.g. 'main'
    # does NOT match inside 'domain' or 'maintain'.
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
        """Render matched glossary rules cleanly for injection into the System Prompt."""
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
    def from_file(cls, path: str | Path) -> "Glossary":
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
    ) -> "Glossary":
        """Return a new Glossary merging base entries with per-request overrides."""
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
        """Return ONLY glossary terms and DNT entries that actually appear in `text`."""
        matched_terms = {
            src: tgt for src, tgt in self.terms.items() if _term_in_text(src, text)
        }
        matched_dnt = [
            term for term in self.do_not_translate if _term_in_text(term, text)
        ]
        return GlossaryMatch(terms=matched_terms, do_not_translate=matched_dnt)


def compute_glossary_version(terms: dict[str, str], do_not_translate: list[str]) -> str:
    """Deterministic short hash of glossary contents for Translation Memory keying."""
    canonical = json.dumps(
        {
            "terms": dict(sorted(terms.items(), key=lambda kv: kv[0].lower())),
            "dnt": sorted({t.strip() for t in do_not_translate}, key=str.lower),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
