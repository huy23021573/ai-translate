"""Keep inline formulas intact while the sentence around them is translated.

PDF text extraction flattens `x` with subscript `l` into `xl`, which a model then misreads or
rewrites as LaTeX. Each formula is replaced by a `{{m1}}` token (template variables are already
preserved by the pipeline) and drawn again with its real subscripts and superscripts.
"""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

MATH_TOKEN_RE = re.compile(r"\{\{\s*m(\d+)\s*\}\}")
_ADJACENT_TOKENS_RE = re.compile(r"\{\{m(\d+)\}\}(\s*)\{\{m(\d+)\}\}")
_MATH_FONT_RE = re.compile(
    r"CMMI|CMSY|CMEX|CMBSY|CMMIB|MSAM|MSBM|EUFM|EUSM|RSFS|TXMI|TXSY|TXEX|PXMI|PXSY|MTMI|MTSY|"
    r"Math|Symbol",
    re.IGNORECASE,
)
# Digits and signs set in the text font still belong to the formula they touch
_MATH_FILLER_RE = re.compile(r"^[\d\s()\[\]{}=+\-−±×·.,;:/|<>≤≥ˆ˜¯^~*'′]+$")
_NOTE_MARK_RE = re.compile(r"^[\d,*†‡§()（）\[\]]+$")
_ACCENTS = {"ˆ": "\u0302", "˜": "\u0303", "¯": "\u0304", "˙": "\u0307"}


@dataclass(slots=True)
class InlineMath:
    markup: str
    plain: str


# TeX's extension and blackboard fonts store their glyphs under ordinary letters
_CMEX_GLYPHS = str.maketrans("PXQYRZpqrs", "∑∑∏∏∫∫√√√√")
_MSBM_GLYPHS = str.maketrans("RNZCQPH", "ℝℕℤℂℚℙℍ")
# Punctuation, numbers and citations beside a formula belong to the sentence
_AROUND_RE = re.compile(r"(?:[\s.,;:]|\[\d[\d,\s–-]*\])*")
_NEGATED = {"=": "≠", "∈": "∉", "≡": "≢", "⊂": "⊄", "∃": "∄"}


def _clean(text: str) -> str:
    # TeX draws "not equal" as a slash followed by the sign it crosses out
    text = re.sub(r"\u0338\s*(.)", lambda m: _NEGATED.get(m.group(1), m.group(1)), text)
    text = re.sub(r"[ℝℕℤℂℚℙℍ]", lambda m: chr(0xE100 + "ℝℕℤℂℚℙℍ".index(m.group())), text)
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text.replace("ˆ", "\ue000")
        .replace("˜", "\ue001").replace("¯", "\ue002").replace("˙", "\ue003")))
    for mark, accent in zip(("\ue000", "\ue001", "\ue002", "\ue003"), _ACCENTS.values()):
        text = re.sub(mark + r"\s*(\w)", lambda m, a=accent: m.group(1) + a, text)
        text = text.replace(mark, "")
    text = re.sub(r"[\ue100-\ue106]", lambda m: "ℝℕℤℂℚℙℍ"[ord(m.group()) - 0xE100], text)
    return unicodedata.normalize("NFC", text)


def _is_math_font(span: dict[str, Any]) -> bool:
    return bool(_MATH_FONT_RE.search(str(span.get("font") or "")))


def _baseline(span: dict[str, Any]) -> float:
    origin = span.get("origin")
    return float(origin[1]) if origin else float(span["bbox"][3])


def _build(pieces: list[tuple[str, dict[str, Any]]], size: float, baseline: float) -> InlineMath:
    """Render spans as markup, using size and height to find sub/superscripts."""
    levels: list[tuple[str, bool, str]] = []
    for text, span in pieces:
        font = str(span.get("font") or "")
        if "CMEX" in font:
            text = text.translate(_CMEX_GLYPHS)
        elif "MSBM" in font:
            text = text.translate(_MSBM_GLYPHS)
        level = ""
        if float(span.get("size") or size) < size * 0.82:
            level = "sub" if _baseline(span) > baseline + size * 0.03 else "sup"
        italic = bool(re.search(r"MI\d*$|MI7|Italic", str(span.get("font") or ""))) or any(
            0x1D434 <= ord(ch) <= 0x1D7FF for ch in text
        )
        if levels and levels[-1][:2] == (level, italic):
            levels[-1] = (level, italic, levels[-1][2] + text)
        else:
            levels.append((level, italic, text))

    # An accent and its letter come in different fonts: move the accent to the letter's piece
    for i in range(len(levels) - 1):
        level, italic, text = levels[i]
        if text.rstrip()[-1:] in _ACCENTS and levels[i + 1][2]:
            mark = text.rstrip()[-1]
            levels[i] = (level, italic, text.rstrip()[:-1])
            nxt = levels[i + 1]
            levels[i + 1] = (nxt[0], nxt[1], mark + nxt[2].lstrip())

    markup: list[str] = []
    plain: list[str] = []
    for level, italic, text in levels:
        cleaned = _clean(text)
        if not cleaned:
            continue
        if not level:
            cleaned = re.sub(r"\s*([∈∉=≠≤≥→])\s*", r" \1 ", cleaned)
        body = html.escape(cleaned)
        if italic:
            body = re.sub(r"([^\W\d_][\u0300-\u036f]*)", r"<i>\1</i>", re.sub(r"&\w+;", _entity, body))
            body = body.replace("\ue010", "&lt;").replace("\ue011", "&gt;").replace("\ue012", "&amp;")
        markup.append(f"<{level}>{body.strip()}</{level}>" if level else body)
        plain.append(cleaned.strip() if level else cleaned)
    joined = re.sub(r"\s+(?=<su[bp]>)", "", "".join(markup)).strip()
    return InlineMath(joined, "".join(plain).strip())


def _entity(match: re.Match[str]) -> str:
    return {"&lt;": "\ue010", "&gt;": "\ue011", "&amp;": "\ue012"}.get(match.group(0), match.group(0))


def tokenize_spans(
    pieces: list[tuple[str, dict[str, Any]]], store: list[InlineMath]
) -> str:
    """Join `(text, span)` pieces, replacing every formula by a token recorded in `store`."""
    if not pieces:
        return ""
    pieces = list(pieces)
    for i in range(1, len(pieces)):
        # An accent starts slightly right of its letter, so sorting by x puts it after the letter
        (before, letter), (mark, accent) = pieces[i - 1], pieces[i]
        if (
            mark.strip() in _ACCENTS
            and before.strip()
            and accent["bbox"][0] < (letter["bbox"][0] + letter["bbox"][2]) / 2 + 1.0
        ):
            pieces[i - 1], pieces[i] = pieces[i], pieces[i - 1]
    main = max(
        [p for p in pieces if p[0].strip()] or pieces,
        key=lambda p: (round(float(p[1].get("size") or 0)), not _is_math_font(p[1]), len(p[0])),
    )[1]
    size, baseline = float(main.get("size") or 10.0), _baseline(main)

    def _small(span: dict[str, Any]) -> bool:
        return float(span.get("size") or size) < size * 0.82

    kinds: list[str] = []
    for text, span in pieces:
        if _is_math_font(span) and text.strip():
            kinds.append("math")
        elif _small(span) and _NOTE_MARK_RE.match(text.strip() or " "):
            kinds.append("math")
        elif _MATH_FILLER_RE.match(text) or (_small(span) and len(text.strip()) <= 4):
            kinds.append("filler")
        else:
            kinds.append("text")

    # A word set as a subscript (`F` with `Vary-VIT-B`) belongs to the symbol before it
    for i in range(1, len(pieces)):
        text, span = pieces[i]
        symbol = pieces[i - 1][0].strip()
        if (
            kinds[i] != "math"
            and _small(span)
            and text.strip()
            and _baseline(span) > baseline + size * 0.08
            and (len(symbol) == 1 or kinds[i - 1] == "math")
        ):
            kinds[i] = "math"
            if symbol.isalpha():
                kinds[i - 1] = "math"

    out: list[str] = []
    i = 0
    while i < len(pieces):
        end = i
        while end < len(pieces) and kinds[end] != "text":
            end += 1
        run = list(range(i, end))
        if not any(kinds[k] == "math" for k in run):
            out.extend(pieces[k][0] for k in (run or [i]))
            i = max(end, i + 1)
            continue
        # Sentence punctuation and plain numbers beside the formula stay in the sentence
        while (
            run
            and kinds[run[0]] == "filler"
            and not _small(pieces[run[0]][1])
            and re.fullmatch(r"[\s.,;:\d]*", pieces[run[0]][0])
        ):
            out.append(pieces[run.pop(0)][0])
        tail: list[str] = []
        first = len(run)
        while first and kinds[run[first - 1]] == "filler" and not _small(pieces[run[first - 1]][1]):
            first -= 1
        while first < len(run):  # `[`, `3`, `].` may be separate pieces of one citation
            around = "".join(pieces[k][0] for k in run[first:])
            if _AROUND_RE.fullmatch(around):
                tail.append(around)
                run = run[:first]
                break
            first += 1
        last_text, last_span = pieces[run[-1]]
        if kinds[run[-1]] == "filler" and (end_mark := re.search(r"[.,;:]\s*$", last_text)):
            # `0.999).` ends the sentence: the full stop is not part of the formula
            tail.insert(0, end_mark.group(0))
            pieces[run[-1]] = (last_text[: end_mark.start()], last_span)
        raw = "".join(pieces[k][0] for k in run)
        store.append(_build([pieces[k] for k in run], size, baseline))
        out.append(raw[: len(raw) - len(raw.lstrip())])
        out.append(f"{{{{m{len(store)}}}}}")
        out.append(raw[len(raw.rstrip()) :])
        out.extend(tail)
        i = end
    return "".join(out)


def fraction(top: str, bottom: str, store: list[InlineMath]) -> str:
    """Token for a stacked fraction whose two halves were extracted as separate texts."""
    halves = []
    for text in (top.strip(), bottom.strip()):
        plain = restore(text, store, markup=False)
        markup = restore(html.escape(text), store, markup=True)
        wrap = "({})" if re.search(r"[\s+\-−=·]", plain) else "{}"
        halves.append((wrap.format(markup), wrap.format(plain)))
    store.append(InlineMath("/".join(h[0] for h in halves), "/".join(h[1] for h in halves)))
    return f"{{{{m{len(store)}}}}}"


def is_math_span(span: dict[str, Any]) -> bool:
    return _is_math_font(span)


def renumber(text: str, store: list[InlineMath]) -> tuple[str, list[InlineMath]]:
    """Merge neighbouring formulas and number the tokens of one text from 1."""
    items = list(store)
    while match := _ADJACENT_TOKENS_RE.search(text):
        left, right = items[int(match.group(1)) - 1], items[int(match.group(3)) - 1]
        gap = " " if match.group(2) else ""
        items.append(InlineMath(left.markup + gap + right.markup, left.plain + gap + right.plain))
        text = f"{text[: match.start()]}{{{{m{len(items)}}}}}{text[match.end() :]}"
    kept: list[InlineMath] = []

    def _next(match: re.Match[str]) -> str:
        kept.append(items[int(match.group(1)) - 1])
        return f"{{{{m{len(kept)}}}}}"

    return MATH_TOKEN_RE.sub(_next, text), kept


def shift_tokens(text: str, offset: int) -> str:
    return MATH_TOKEN_RE.sub(lambda m: f"{{{{m{int(m.group(1)) + offset}}}}}", text)


def restore(text: str, math: list[InlineMath], *, markup: bool) -> str:
    """Put formulas back, as HTML (`markup=True`, `text` already escaped) or plain text."""

    def _put(match: re.Match[str]) -> str:
        index = int(match.group(1)) - 1
        if not 0 <= index < len(math):
            return ""
        return math[index].markup if markup else math[index].plain

    return MATH_TOKEN_RE.sub(_put, text)


def same_tokens(source: str, translated: str) -> bool:
    return sorted(MATH_TOKEN_RE.findall(source)) == sorted(MATH_TOKEN_RE.findall(translated))
