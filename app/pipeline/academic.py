"""Rules and deterministic checks for the "academic" tone (scientific papers into Vietnamese)."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from app.pipeline.glossary import Glossary

ACADEMIC_TONE = "academic"
ACADEMIC_TONE_LABEL = (
    'Văn bản khoa học tiếng Việt, trang trọng, rõ ràng, dùng ngôi "chúng tôi" cho tác giả'
)
# Chunk size for hosted models: CJK paragraphs of a paper stay whole
ACADEMIC_CJK_CHUNK_CHARS = 1200
_GLOSSARY_PATH = Path(__file__).resolve().parents[2] / "config" / "academic_glossary.yaml"

ACADEMIC_RULES_VI = """QUY TẮC DỊCH BÀI BÁO KHOA HỌC (ưu tiên hơn các quy tắc chung ở trên):
- Dịch sát nghĩa, đủ ý; không suy đoán, không bịa nội dung. Dùng thuật ngữ thống nhất trong toàn bài.
- "grounding": chỉ viết "grounding"; không dịch thành "gốc hóa", "gắn thẻ", "nối đất", "củng cố", "địa lý", "grout" và không tự thêm chú giải.
- 出現 (danh từ) = "lần xuất hiện". 見た目 khi nói về LaTeX = "hình thức hiển thị". Khi là tiêu đề mục: 概要 = "Tóm tắt", はじめに = "Mở đầu".
- 平均 = trung bình; 中央値 = trung vị; 加重平均 = trung bình có trọng số.
- Tên người: viết Tên + Họ theo email hoặc romaji có trong bài (ví dụ takuto@ -> Takuto Asakura). KHÔNG tự đoán cách đọc chữ Hán: nếu không có romaji, giữ nguyên chữ gốc và viết " [cần kiểm tra]" ngay sau tên.
- Giữ nguyên: tên riêng tiếng Anh (người, công cụ, dataset, tác vụ), tên bài báo tiếng Anh, URL, mã arXiv và danh mục arXiv (cs.CL, math.AG), mã tài trợ, công thức, mã LaTeX, ký hiệu toán (κ, 𝑥, 𝜃).
- Giữ CHÍNH XÁC mọi con số, phần trăm, số bảng, số hình. Trong câu văn viết số kiểu Việt (12.352; 89,5%); trong ô bảng giữ nguyên định dạng gốc.
- Ký hiệu chú thích 1), 2) là số chú thích, khác với trích dẫn [1], [2]; giữ nguyên cả hai. Nhãn A, B, C trong bảng là tên nhãn, không dịch.

"""

_REF_HEADING_RE = re.compile(
    r"^\W*(?:\d+[.．]?\s*)?(?:tài liệu tham khảo|参考文献|參考文獻|참고\s*문헌|references|bibliography)\s*[:：]?\s*$",
    re.IGNORECASE,
)
_AFTER_REF_HEADING_RE = re.compile(
    r"^\W*(?:[A-Z0-9][.．]?\s*)?(?:phụ lục|lời cảm ơn|付録|附録|附录|附錄|부록|謝辞|appendix|appendices|acknowledge?ments?)"
    r"(?:\s*[A-Z0-9])?(?:\s*[:：.].*)?\s*$",
    re.IGNORECASE,
)
_CJK_RE = re.compile(r"[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]")
_VI_RE = re.compile(r"[ăâđêôơưĂÂĐÊÔƠƯ\u1EA0-\u1EF9]")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
# Units that change the digits themselves when written in Vietnamese (3万 -> 30.000)
_SCALE_AFTER_RE = re.compile(r"\s*(?:[万萬億亿兆千百만억조천백]|million|billion|thousand)", re.I)
_NO_NUMBER_STYLE_RE = re.compile(r"(`[^`]*`|\$[^$]*\$|https?://\S+|\{\{[^{}]*\}\})")
_GROUNDING_RE = re.compile(r"\bgrounding\b(?!\s*\()", re.IGNORECASE)


def is_academic(tone: str | None, target_lang: str = "vi") -> bool:
    return target_lang == "vi" and (tone or "").strip().lower() == ACADEMIC_TONE


_ABSTRACT_HEADING_RE = re.compile(r"^\W*(?:概要|要旨|摘要|초록|요약|abstract)\W*$", re.IGNORECASE)
_PAPER_SOURCE_RE = re.compile(r"arxiv|doi\.org|proceedings|論文集|予稿集|学会|학회|学报", re.IGNORECASE)


def resolve_document_tone(tone: str | None, target_lang: str, blocks: list[str]) -> str | None:
    """Use the academic rules for a scientific paper unless the user chose another tone."""
    if (tone or "").strip() or target_lang != "vi":
        return tone
    if not any(_REF_HEADING_RE.match(b.strip()) for b in blocks):
        return tone
    text = "\n".join(blocks)
    signs = (
        any(_ABSTRACT_HEADING_RE.match(b.strip()) for b in blocks),
        len(set(re.findall(r"\[\d{1,3}\]", text))) >= 3,
        bool(_PAPER_SOURCE_RE.search(text)),
    )
    return ACADEMIC_TONE if sum(signs) >= 2 else tone


@lru_cache(maxsize=1)
def academic_glossary() -> Glossary:
    return Glossary.from_file(_GLOSSARY_PATH)


def with_academic_terms(base: Glossary, tone: str | None, target_lang: str) -> Glossary:
    if not is_academic(tone, target_lang):
        return base
    extra = academic_glossary()
    return base.merge(extra_terms=extra.terms, extra_dnt=extra.do_not_translate)


def reference_flags(blocks: list[str]) -> list[bool]:
    """Flag the blocks that belong to a reference list (its heading is not flagged)."""
    flags: list[bool] = []
    inside = False
    for block in blocks:
        text = block.strip()
        if _REF_HEADING_RE.match(text):
            inside = True
            flags.append(False)
            continue
        if inside and len(text) <= 60 and _AFTER_REF_HEADING_RE.match(text):
            inside = False
        flags.append(inside)
    return flags


def split_reference_sections(text: str) -> list[tuple[bool, str]]:
    """Split text into `(is_reference_list, part)`; the parts join back to `text`."""
    lines = text.splitlines(keepends=True)
    parts: list[tuple[bool, str]] = []
    for flag, line in zip(reference_flags(lines), lines):
        if parts and parts[-1][0] == flag:
            parts[-1] = (flag, parts[-1][1] + line)
        else:
            parts.append((flag, line))
    return parts


def find_cjk_reference_titles(text: str) -> list[str]:
    """Return the Japanese/Korean/Chinese titles in `[n] authors. title. venue` entries."""
    titles: list[str] = []
    for entry in re.split(r"(?=\[\d+\])", text):
        if not re.match(r"\[\d+\]", entry):
            continue
        fields = re.split(r"[.．。](?!\d)\s*|[「」『』]", entry)
        for field in fields[1:3]:
            title = field.strip()
            if len(_CJK_RE.findall(title)) >= 5:
                titles.append(title)
                break
    return titles


def missing_numbers(source: str, translated: str) -> list[str]:
    """Return source numbers absent from the translation, ignoring separator style."""

    def _digits(value: str) -> str:
        return re.sub(r"[.,]", "", value)

    src = unicodedata.normalize("NFKC", source)
    out = unicodedata.normalize("NFKC", translated)
    present = {_digits(m.group(0)) for m in _NUMBER_RE.finditer(out)}
    missing: list[str] = []
    for match in _NUMBER_RE.finditer(src):
        value = match.group(0)
        # A lone digit is often spelled out (2つ -> hai)
        if len(value) == 1 or _SCALE_AFTER_RE.match(src, match.end()):
            continue
        if _digits(value) not in present and value not in missing:
            missing.append(value)
    return missing


def vietnamese_number_style(block: str) -> str:
    """Use `12.352` and `89,5%` in Vietnamese sentences, leaving table cells untouched.

    Only unambiguous forms change: thousands groups, percentages and values below one.
    Versions, section numbers and arXiv ids such as `3.5` or `2109.1234` are kept.
    """

    def _convert(line: str) -> str:
        if len(line.split()) < 8 or not _VI_RE.search(line) or "|" in line:
            return line
        parts = _NO_NUMBER_STYLE_RE.split(line)
        for i in range(0, len(parts), 2):
            part = re.sub(
                r"(?<![\d.,])[1-9]\d{0,2}(?:,\d{3})+(?![\d,])",
                lambda m: m.group(0).replace(",", "."),
                parts[i],
            )
            parts[i] = re.sub(
                r"(?<![\d.,])(?:0\.\d+(?![\d.])|\d+\.\d+(?=\s?%))",
                lambda m: m.group(0).replace(".", ","),
                part,
            )
        return "".join(parts)

    return "\n".join(_convert(line) for line in block.split("\n"))


def is_english_label(text: str) -> bool:
    """English titles, names and codes quoted in a CJK paper: kept as they are."""
    sample = text.strip()
    if _CJK_RE.search(sample) or _VI_RE.search(sample) or len(sample) > 200:
        return False
    return bool(re.search(r"[A-Za-z]", sample)) and (
        not re.search(r"[.!?:;]$", sample) or sample.endswith("et al.")
    )


def capitalize_heading(source: str, translated: str) -> str:
    """Start a translated heading or label with a capital letter."""
    if (
        len(source.strip()) <= 40
        and _CJK_RE.match(source.strip())
        and not re.search(r"[.。．]$", source.strip())
        and translated[:1].islower()
    ):
        return translated[0].upper() + translated[1:]
    return translated


def gloss_first_grounding(blocks: list[str]) -> list[str]:
    """Write `grounding (gắn nghĩa)` at the first use in the Vietnamese text only."""
    result = list(blocks)
    for idx, block in enumerate(result):
        if "grounding (gắn nghĩa)" in block:
            break
        if _VI_RE.search(block) and _GROUNDING_RE.search(block):
            result[idx] = _GROUNDING_RE.sub(
                lambda m: f"{m.group(0)} (gắn nghĩa)", block, count=1
            )
            break
    return result
