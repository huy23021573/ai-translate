"""Giữ nguyên công thức nằm trong câu khi câu xung quanh được dịch.

Khi lấy chữ từ PDF, `x` có chỉ số dưới `l` bị dính thành `xl`, model sẽ đọc sai hoặc viết lại bằng
LaTeX. Vì vậy mỗi công thức được thay bằng mã `{{m1}}` (hệ thống vốn đã giữ nguyên các biến mẫu)
rồi được vẽ lại với chỉ số trên và dưới đúng như gốc.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any

from app.documents.math_pictures import picture_tag

MATH_TOKEN_RE = re.compile(r"\{\{\s*m(\d+)\s*\}\}")
_ADJACENT_TOKENS_RE = re.compile(r"\{\{m(\d+)\}\}(\s*)\{\{m(\d+)\}\}")
_MATH_FONT_RE = re.compile(
    r"CMMI|CMSY|CMEX|CMBSY|CMMIB|MSAM|MSBM|EUFM|EUSM|RSFS|TXMI|TXSY|TXEX|PXMI|PXSY|MTMI|MTSY|"
    r"Math|Symbol",
    re.IGNORECASE,
)
# Chữ số và dấu viết bằng font thường vẫn thuộc về công thức mà chúng chạm vào
_MATH_FILLER_RE = re.compile(r"^[\d\s()\[\]{}=+\-−±×·.,;:/|<>≤≥ˆ˜¯^~*'′]+$")
_NOTE_MARK_RE = re.compile(r"^[\d,*†‡§()（）\[\]]+$")
# Dấu đầu dòng thường lấy từ font ký hiệu, nhưng không phải công thức
_SHAPE_BULLET_RE = re.compile(r"^\s*[○◯■◆◇►▶‣➢➤✓✔]\s*$")
_VARIABLE_RE = re.compile(r"^[A-Za-zΑ-Ωα-ω]$")
_ACCENTS = {"ˆ": "\u0302", "˜": "\u0303", "¯": "\u0304", "˙": "\u0307"}


@dataclass(slots=True)
class InlineMath:
    markup: str
    plain: str


# Font ký hiệu lớn và font chữ rỗng của TeX lưu hình vẽ dưới các chữ cái thường
_CMEX_GLYPHS = str.maketrans("PXQYRZpqrs", "∑∑∏∏∫∫√√√√")
_MSBM_GLYPHS = str.maketrans("RNZCQPH", "ℝℕℤℂℚℙℍ")
# Dấu câu, số và trích dẫn đứng cạnh công thức là của câu văn
_AROUND_RE = re.compile(r"(?:[\s.,;:]|\[\d[\d,\s–-]*\])*")
_NEGATED = {"=": "≠", "∈": "∉", "≡": "≢", "⊂": "⊄", "∃": "∄"}


def _clean(text: str) -> str:
    # TeX vẽ dấu "khác" bằng một gạch chéo, theo sau là dấu bị gạch
    text = re.sub(r"\u0338\s*(.)", lambda m: _NEGATED.get(m.group(1), m.group(1)), text)
    text = re.sub(r"[ℝℕℤℂℚℙℍ]", lambda m: chr(0xE100 + "ℝℕℤℂℚℙℍ".index(m.group())), text)
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text.replace("ˆ", "\ue000")
        .replace("˜", "\ue001").replace("¯", "\ue002").replace("˙", "\ue003")))
    for mark, accent in zip(("\ue000", "\ue001", "\ue002", "\ue003"), _ACCENTS.values()):
        text = re.sub(mark + r"\s*(\w)", lambda m, a=accent: m.group(1) + a, text)
        text = text.replace(mark, "")
    text = re.sub(r"[\ue100-\ue106]", lambda m: "ℝℕℤℂℚℙℍ"[ord(m.group()) - 0xE100], text)
    return unicodedata.normalize("NFC", text)


def is_math_span(span: dict[str, Any]) -> bool:
    return bool(_MATH_FONT_RE.search(str(span.get("font") or "")))


def _baseline(span: dict[str, Any]) -> float:
    origin = span.get("origin")
    return float(origin[1]) if origin else float(span["bbox"][3])


def _is_script(span: dict[str, Any], size: float, baseline: float) -> bool:
    """Chỉ số trên/dưới: nhỏ hẳn, hoặc chỉ hơi nhỏ nhưng nằm lệch khỏi chân dòng (`<sup>` của trang web)."""
    own = float(span.get("size") or size)
    return own < size * 0.82 or (own < size * 0.9 and abs(_baseline(span) - baseline) > size * 0.1)


def _build(pieces: list[tuple[str, dict[str, Any]]], size: float, baseline: float) -> InlineMath:
    """Đổi các span thành HTML, dựa vào cỡ chữ và độ cao để tìm chỉ số trên/dưới."""
    levels: list[tuple[str, bool, str]] = []
    for text, span in pieces:
        font = str(span.get("font") or "")
        if "CMEX" in font:
            text = text.translate(_CMEX_GLYPHS)
        elif "MSBM" in font:
            text = text.translate(_MSBM_GLYPHS)
        level = ""
        if _is_script(span, size, baseline):
            level = "sub" if _baseline(span) > baseline + size * 0.03 else "sup"
        italic = bool(re.search(r"MI\d*$|MI7|Italic|Oblique", str(span.get("font") or ""))) or any(
            0x1D434 <= ord(ch) <= 0x1D7FF for ch in text
        )
        if levels and levels[-1][:2] == (level, italic):
            levels[-1] = (level, italic, levels[-1][2] + text)
        else:
            levels.append((level, italic, text))

    # Dấu mũ và chữ của nó nằm ở hai font khác nhau: chuyển dấu sang phần của chữ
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
        body = html.escape(cleaned, quote=False)
        if italic:
            body = re.sub(r"([^\W\d_][\u0300-\u036f]*)", r"<i>\1</i>", re.sub(r"&\w+;", _entity, body))
            body = body.replace("\ue010", "&lt;").replace("\ue011", "&gt;").replace("\ue012", "&amp;")
        markup.append(f"<{level}>{body.strip()}</{level}>" if level else body)
        plain.append(cleaned.strip() if level else cleaned)
    joined = re.sub(r"\s+(?=<su[bp]>)", "", "".join(markup)).strip()
    if any("unreadable_on" in span for _, span in pieces):
        joined = picture_tag([span for text, span in pieces if text.strip()], size, baseline)
    return InlineMath(joined, "".join(plain).strip())


def _entity(match: re.Match[str]) -> str:
    return {"&lt;": "\ue010", "&gt;": "\ue011", "&amp;": "\ue012"}.get(match.group(0), match.group(0))


def tokenize_spans(
    pieces: list[tuple[str, dict[str, Any]]], store: list[InlineMath]
) -> str:
    """Ghép các phần `(text, span)`, thay mỗi công thức bằng một mã lưu trong `store`."""
    if not pieces:
        return ""
    pieces = list(pieces)
    for i in range(1, len(pieces)):
        # Dấu mũ bắt đầu hơi lệch phải so với chữ, nên khi xếp theo x nó đứng sau chữ
        (before, letter), (mark, accent) = pieces[i - 1], pieces[i]
        if (
            mark.strip() in _ACCENTS
            and before.strip()
            and accent["bbox"][0] < (letter["bbox"][0] + letter["bbox"][2]) / 2 + 1.0
        ):
            pieces[i - 1], pieces[i] = pieces[i], pieces[i - 1]
    main = max(
        [p for p in pieces if p[0].strip()] or pieces,
        key=lambda p: (round(float(p[1].get("size") or 0)), not is_math_span(p[1]), len(p[0])),
    )[1]
    size, baseline = float(main.get("size") or 10.0), _baseline(main)

    def _small(span: dict[str, Any]) -> bool:
        return _is_script(span, size, baseline)

    kinds: list[str] = []
    for i, (text, span) in enumerate(pieces):
        words = text.strip()
        if i == 0 and len(pieces) > 1 and _SHAPE_BULLET_RE.match(text):
            kinds.append("text")
        elif words and (is_math_span(span) or (_small(span) and _NOTE_MARK_RE.match(words))):
            kinds.append("math")
        elif _MATH_FILLER_RE.match(text) or (_small(span) and len(text.strip()) <= 4):
            kinds.append("filler")
        else:
            kinds.append("text")

    # Từ viết làm chỉ số dưới (`F` với `Vary-VIT-B`) thuộc về ký hiệu đứng trước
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
        elif kinds[i] == "math" and _small(span) and _VARIABLE_RE.match(symbol):
            kinds[i - 1] = "math"  # Biến viết bằng font chữ nghiêng thường, như `b` trong `b²`
        elif (
            kinds[i - 1] == "math"
            and _VARIABLE_RE.match(text)
            and re.search(r"Italic|Oblique", str(span.get("font") or ""))
        ):
            kinds[i] = "math"  # `x` đứng liền sau `a₁`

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
        # Dấu câu và số thường cạnh công thức được để lại trong câu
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
        while first < len(run):  # `[`, `3`, `].` có thể là các mảnh rời của cùng một trích dẫn
            around = "".join(pieces[k][0] for k in run[first:])
            if _AROUND_RE.fullmatch(around):
                tail.append(around)
                run = run[:first]
                break
            first += 1
        last_text, last_span = pieces[run[-1]]
        if kinds[run[-1]] == "filler" and (end_mark := re.search(r"[.,;:]\s*$", last_text)):
            # `0.999).` kết thúc câu: dấu chấm không thuộc công thức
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
    """Mã cho phân số mà tử và mẫu bị tách thành hai phần chữ riêng."""
    halves = []
    for text in (top.strip(), bottom.strip()):
        plain = restore(text, store, markup=False)
        markup = restore(html.escape(text), store, markup=True)
        wrap = "({})" if re.search(r"[\s+\-−=·]", plain) else "{}"
        halves.append((wrap.format(markup), wrap.format(plain)))
    store.append(InlineMath("/".join(h[0] for h in halves), "/".join(h[1] for h in halves)))
    return f"{{{{m{len(store)}}}}}"


def renumber(text: str, store: list[InlineMath]) -> tuple[str, list[InlineMath]]:
    """Gộp các công thức kề nhau và đánh số lại mã của một đoạn từ 1."""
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
    """Đặt lại công thức, dạng HTML (`markup=True`, `text` đã escape) hoặc chữ thuần."""

    def _put(match: re.Match[str]) -> str:
        index = int(match.group(1)) - 1
        if not 0 <= index < len(math):
            return ""
        return math[index].markup if markup else math[index].plain

    return MATH_TOKEN_RE.sub(_put, text)


def _loose_pattern(item: InlineMath) -> str:
    """Biểu thức tìm công thức viết bằng chữ thường, kể cả khi model viết `d_{model}` hay `0,1`."""
    parts: list[str] = []
    for part in re.split(r"(</?su[bp]>)", re.sub(r"</?i>", "", item.markup)):
        if part.startswith("<su"):
            parts.append(r"\s*[_^]?\{?\s*")
        elif part.startswith("</su"):
            parts.append(r"(?:\s*\})?\s*")
        else:
            letters = [re.escape(ch) for ch in html.unescape(part) if not ch.isspace()]
            parts.append(r"\s*".join("[.,]" if ch == r"\." else ch for ch in letters))
    # Khoảng trắng ở cuối là của câu, không phải của công thức
    body = re.sub(r"(?:\\s\*)+$", "", "".join(parts))
    return rf"(?<![\w$])\$?{body}\$?(?!\w)"


def reattach(text: str, math: list[InlineMath]) -> str:
    """Thay công thức viết thẳng trong bản dịch bằng mã của nó, để vẽ lại đủ chỉ số trên/dưới."""
    waiting: dict[str, list[int]] = {}
    for index, item in enumerate(math, start=1):
        if "<su" in item.markup:
            waiting.setdefault(_loose_pattern(item), []).append(index)
    if not waiting:
        return text
    patterns = sorted(waiting, key=len, reverse=True)
    finder = re.compile("|".join(f"({pattern})" for pattern in patterns))
    found = Counter(match.lastindex for match in finder.finditer(text))
    left = {n: iter(waiting[pattern]) for n, pattern in enumerate(patterns, start=1)}

    def _token(match: re.Match[str]) -> str:
        which = match.lastindex or 0
        # Nhiều chỗ khớp hơn số công thức: có chỗ chỉ là chữ thường trông giống (`10⁶` và 106)
        if found[which] > len(waiting[patterns[which - 1]]):
            return match.group(0)
        return f"{{{{m{next(left[which])}}}}}"

    return finder.sub(_token, text)


def keep_note_marks(source: str, translated: str, math: list[InlineMath]) -> str:
    """Đặt lại dấu chú thích ở đầu (`¹ Nguồn...`) hoặc cuối đoạn (`…effect.¹`) nếu model bỏ mất."""
    kept = MATH_TOKEN_RE.findall(translated)

    def _lost(mark: re.Match[str] | None) -> bool:
        if mark is None or mark.group(1) in kept or int(mark.group(1)) > len(math):
            return False
        return re.fullmatch(r"<sup>[^<]*</sup>", math[int(mark.group(1)) - 1].markup) is not None

    first = re.match(r"\s*\{\{m(\d+)\}\}\s*", source)
    last = re.search(r"\{\{m(\d+)\}\}\s*$", source)
    if first is not None and _lost(first):
        translated = first.group(0).lstrip() + translated.lstrip()
    if last is not None and _lost(last) and (first is None or first.group(1) != last.group(1)):
        translated = translated.rstrip() + last.group(0).rstrip()
    return translated


def same_tokens(source: str, translated: str) -> bool:
    return sorted(MATH_TOKEN_RE.findall(source)) == sorted(MATH_TOKEN_RE.findall(translated))
