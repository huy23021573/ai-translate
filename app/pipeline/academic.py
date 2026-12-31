"""Luật và các bước kiểm tra cho văn phong "học thuật" (dịch bài báo khoa học sang tiếng Việt)."""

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
# Độ dài mỗi phần khi dùng model trên mạng: đoạn CJK của bài báo được giữ nguyên vẹn
ACADEMIC_CJK_CHUNK_CHARS = 1200
_GLOSSARY_PATH = Path(__file__).resolve().parents[2] / "config" / "academic_glossary.yaml"

ACADEMIC_RULES_VI = """QUY TẮC DỊCH BÀI BÁO KHOA HỌC (ưu tiên hơn các quy tắc chung ở trên):
- Dịch sát nghĩa, đủ ý; không suy đoán, không bịa nội dung. Dùng thuật ngữ thống nhất trong toàn bài.
- "grounding": chỉ viết "grounding"; không dịch thành "gốc hóa", "gắn thẻ", "nối đất", "củng cố", "địa lý", "grout" và không tự thêm chú giải.
- 出現 (danh từ) = "lần xuất hiện". 見た目 khi nói về LaTeX = "hình thức hiển thị". Khi là tiêu đề mục: 概要 = "Tóm tắt", はじめに = "Mở đầu".
- 平均 = trung bình; 中央値 = trung vị; 加重平均 = trung bình có trọng số.
- Tên người: viết Tên + Họ theo email hoặc romaji có trong bài (ví dụ takuto@ -> Takuto Asakura). KHÔNG tự đoán cách đọc chữ Hán: nếu không có romaji, giữ nguyên chữ gốc và viết " [cần kiểm tra]" ngay sau tên.
- Giữ nguyên: tên riêng tiếng Anh (người, công cụ, dataset, tác vụ), tên bài báo tiếng Anh được trích dẫn, URL, mã arXiv và danh mục arXiv (cs.CL, math.AG), mã tài trợ, công thức, mã LaTeX, ký hiệu toán (κ, 𝑥, 𝜃).
- Tiêu đề của chính bài đang dịch (dòng đầu tiên của bài) thì PHẢI dịch, dù viết hoa từng chữ. Ví dụ "Learning to Rank with Neural Networks" -> "Học xếp hạng bằng mạng nơ-ron".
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
_CITATION_RE = re.compile(r"\[\s*\d{1,3}(?:\s*[,–-]\s*\d{1,3})*\s*\]")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
# Đơn vị làm thay đổi chính con số khi viết bằng tiếng Việt (3万 -> 30.000)
_SCALE_AFTER_RE = re.compile(r"\s*(?:[万萬億亿兆千百만억조천백]|million|billion|thousand)", re.I)
_NO_NUMBER_STYLE_RE = re.compile(r"(`[^`]*`|\$[^$]*\$|https?://\S+|\{\{[^{}]*\}\})")
_GROUNDING_RE = re.compile(r"\bgrounding\b(?!\s*\()", re.IGNORECASE)


def is_academic(tone: str | None, target_lang: str = "vi") -> bool:
    return target_lang == "vi" and (tone or "").strip().lower() == ACADEMIC_TONE


_ABSTRACT_HEADING_RE = re.compile(r"^\W*(?:概要|要旨|摘要|초록|요약|abstract)\W*$", re.IGNORECASE)
_PAPER_SOURCE_RE = re.compile(r"arxiv|doi\.org|proceedings|論文集|予稿集|学会|학회|学报", re.IGNORECASE)


def resolve_document_tone(tone: str | None, target_lang: str, blocks: list[str]) -> str | None:
    """Dùng luật học thuật cho bài báo khoa học, trừ khi người dùng chọn văn phong khác."""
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
    """Đánh dấu các khối thuộc danh mục tham khảo (không đánh dấu tiêu đề của nó)."""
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
    """Tách văn bản thành `(là_tham_khảo, phần)`; nối các phần lại sẽ được đúng `text`."""
    lines = text.splitlines(keepends=True)
    parts: list[tuple[bool, str]] = []
    for flag, line in zip(reference_flags(lines), lines):
        if parts and parts[-1][0] == flag:
            parts[-1] = (flag, parts[-1][1] + line)
        else:
            parts.append((flag, line))
    return parts


def find_cjk_reference_titles(text: str) -> list[str]:
    """Trả về các tên bài tiếng Nhật/Hàn/Trung trong mục `[n] tác giả. tên bài. nơi đăng`."""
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
    """Trả về các con số có ở bản gốc nhưng thiếu trong bản dịch, bỏ qua cách viết dấu phân cách."""

    def _digits(value: str) -> str:
        return re.sub(r"[.,]", "", value)

    src = unicodedata.normalize("NFKC", source)
    out = unicodedata.normalize("NFKC", translated)
    present = {_digits(m.group(0)) for m in _NUMBER_RE.finditer(out)}
    missing: list[str] = []
    for match in _NUMBER_RE.finditer(src):
        value = match.group(0)
        # Chữ số đứng một mình thường được viết bằng chữ (2つ -> hai)
        if len(value) == 1 or _SCALE_AFTER_RE.match(src, match.end()):
            continue
        if _digits(value) not in present and value not in missing:
            missing.append(value)
    # Số trích dẫn thường chỉ có một chữ số, nên phải so riêng phần trong ngoặc vuông
    cited = {n for group in _CITATION_RE.findall(out) for n in re.findall(r"\d+", group)}
    for group in _CITATION_RE.findall(src):
        if not set(re.findall(r"\d+", group)) <= cited and group not in missing:
            missing.append(group)
    return missing


# `45-B`, `XR-200`, `12B`; không tính `9AM`, `3D`, `Q3` vì bản dịch được phép viết khác
_CODE_RE = re.compile(
    r"(?<![\w.,/@-])(?:[A-Z]{1,5}-\d[A-Z\d-]*|\d+-[A-Z][A-Z\d-]*|[A-Z]{1,4}\d{2,}[A-Z\d]*|\d{2,4}(?!AM|PM|KM|KG|CM|MM)[A-Z]{1,2})"
    r"(?![\w@])"
)


def missing_codes(source: str, translated: str) -> list[str]:
    """Các mã có cả chữ lẫn số của bản gốc không còn trong bản dịch."""

    def _joined(value: str) -> str:
        return re.sub(r"[\s\u2010-\u2015-]", "", unicodedata.normalize("NFKC", value)).upper()

    out = _joined(translated)
    return [code for code in dict.fromkeys(_CODE_RE.findall(source)) if _joined(code) not in out]


def restore_citations(source: str, translated: str) -> str:
    """Vá trích dẫn mà model viết dở: `[3, Nhiệm vụ…` trở lại thành `[3, 4]. Nhiệm vụ…`."""
    src = unicodedata.normalize("NFKC", source)
    for match in _CITATION_RE.finditer(src):
        numbers = re.findall(r"\d+", match.group(0))
        if len(numbers) < 2 or match.group(0) in translated:
            continue
        for kept in range(len(numbers) - 1, 0, -1):
            start = r"\s*[,–-]\s*".join(numbers[:kept])
            broken = re.compile(rf"\[\s*{start}\s*[,–-]\s*(?![\d\s,–-])")
            if broken.search(translated):
                stop = ". " if src[match.end() : match.end() + 1] in {".", "。"} else " "
                translated = broken.sub(lambda _: match.group(0) + stop, translated, count=1).rstrip()  # noqa: B023
                break
    return translated


def vietnamese_number_style(block: str) -> str:
    """Viết `12.352` và `89,5%` trong câu tiếng Việt, không đụng đến ô bảng.

    Chỉ đổi các dạng rõ ràng: nhóm hàng nghìn, phần trăm và giá trị nhỏ hơn một.
    Số phiên bản, số mục và mã arXiv như `3.5` hay `2109.1234` được giữ nguyên.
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
    """Tên bài, tên riêng và mã tiếng Anh được trích trong bài báo CJK: giữ nguyên."""
    sample = text.strip()
    if _CJK_RE.search(sample) or _VI_RE.search(sample) or len(sample) > 200:
        return False
    return bool(re.search(r"[A-Za-z]", sample)) and (
        not re.search(r"[.!?:;]$", sample) or sample.endswith("et al.")
    )


def capitalize_heading(source: str, translated: str) -> str:
    """Viết hoa chữ đầu của tiêu đề hoặc nhãn đã dịch."""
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
