"""Định dạng riêng của Word cho chữ Thái, Lào, Khmer, Hindi, Ả Rập và Do Thái.

Với các hệ chữ này Word không đọc `b`, `i`, `sz` mà đọc `bCs`, `iCs`, `szCs`. Thiếu chúng thì chữ
đậm hiện thành chữ thường và cỡ chữ sai. Chữ viết từ phải sang trái còn cần `bidi` và `rtl`.
"""

from __future__ import annotations

import copy
import re
from typing import Any

from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from app.documents.word_breaks import mark_breaks
from app.pipeline.scripts import COMPLEX_LANGS, RTL_CHAR_RE, RTL_LANGS, UNSPACED_LANGS

_FONTS = {
    "th": "Leelawadee UI", "lo": "Leelawadee UI", "km": "Leelawadee UI", "hi": "Nirmala UI",
    "ar": "Arial", "he": "Arial",
}  # fmt: skip
_LOCALES = {"th": "th-TH", "lo": "lo-LA", "km": "km-KH", "hi": "hi-IN", "ar": "ar-SA", "he": "he-IL"}
_RPR_ORDER = (
    "rStyle rFonts b bCs i iCs caps smallCaps strike dstrike outline shadow emboss imprint noProof "
    "snapToGrid vanish webHidden color spacing w kern position sz szCs highlight u effect bdr shd "
    "fitText vertAlign rtl cs em lang eastAsianLayout specVanish oMath"
).split()
_AFTER_BIDI = (
    "adjustRightInd snapToGrid spacing ind contextualSpacing mirrorIndents suppressOverlap jc "
    "textDirection textAlignment textboxTightWrap outlineLvl divId cnfStyle rPr sectPr pPrChange"
).split()
_AFTER_JC = _AFTER_BIDI[_AFTER_BIDI.index("jc") + 1 :]


def _set(properties: Any, name: str, source: Any | None = None) -> Any:
    """Đặt thẻ `w:name` vào đúng thứ tự mà Word yêu cầu, chép giá trị từ `source`."""
    old = properties.find(qn(f"w:{name}"))
    if old is not None:
        properties.remove(old)
    element = OxmlElement(f"w:{name}")
    if source is not None:
        for key, value in source.attrib.items():
            element.set(key, value)
    later = {qn(f"w:{item}") for item in _RPR_ORDER[_RPR_ORDER.index(name) + 1 :]}
    place = next((child for child in properties if child.tag in later or child.tag == qn("w:rPrChange")), None)
    if place is None:
        properties.append(element)
    else:
        place.addprevious(element)
    return element


def _match_run_format(properties: Any, lang: str) -> None:
    for name in ("b", "i", "sz"):
        found = properties.find(qn(f"w:{name}"))
        if found is not None:
            _set(properties, f"{name}Cs", found)
        else:
            extra = properties.find(qn(f"w:{name}Cs"))
            if extra is not None:
                properties.remove(extra)
    fonts = properties.find(qn("w:rFonts"))
    if fonts is not None:
        _set_font(fonts, lang)


def _set_font(fonts: Any, lang: str) -> None:
    font = _FONTS[lang]
    latin = (fonts.get(qn("w:ascii")) or "").lower()
    if lang in RTL_LANGS and ("times" in latin or "courier" in latin):
        font = fonts.get(qn("w:ascii"))
    fonts.set(qn("w:cs"), font)
    fonts.attrib.pop(qn("w:cstheme"), None)


def prepare_styles(doc: Any, target_lang: str) -> None:
    """Sửa kiểu chữ chung của tài liệu, vì phần lớn chữ đậm và cỡ chữ của tiêu đề nằm ở đó."""
    roots = [doc.styles.element]
    roots += [
        rel.target_part.element for rel in doc.part.rels.values()
        if not rel.is_external and rel.reltype.endswith("/numbering")
    ]
    if target_lang not in RTL_LANGS:
        for root in roots:
            for bidi in list(root.iter(qn("w:bidi"))):
                bidi.getparent().remove(bidi)
    if target_lang not in COMPLEX_LANGS:
        return
    for root in roots:
        for properties in root.iter(qn("w:rPr")):
            _match_run_format(properties, target_lang)
    defaults = doc.styles.element.find(qn("w:docDefaults"))
    if defaults is None:
        return
    holder = defaults.find(qn("w:rPrDefault"))
    properties = holder.find(qn("w:rPr")) if holder is not None else None
    if properties is not None:
        fonts = properties.find(qn("w:rFonts"))
        _set_font(fonts if fonts is not None else _set(properties, "rFonts"), target_lang)
        language = properties.find(qn("w:lang"))
        language = language if language is not None else _set(properties, "lang")
        language.set(qn("w:bidi"), _LOCALES[target_lang])


def _run_text(run: Any) -> str:
    return "".join(item.text or "" for item in run.iter(qn("w:t")))


def _is_script(properties: Any) -> bool:
    return properties is not None and properties.find(qn("w:vertAlign")) is not None


def match_paragraph(paragraph: Any, target_lang: str) -> None:
    """Chỉnh một đoạn đã dịch cho đúng hệ chữ và chiều viết của `target_lang`."""
    p_el = paragraph._p
    if target_lang not in RTL_LANGS:
        _write_left_to_right(p_el)
    if target_lang not in COMPLEX_LANGS:
        return
    was_right = target_lang in RTL_LANGS and _is_right_aligned(paragraph)
    for run in p_el.iter(qn("w:r")):
        text = _run_text(run)
        if not text:
            continue
        properties = run.get_or_add_rPr()
        _match_run_format(properties, target_lang)
        if target_lang in UNSPACED_LANGS:
            language = properties.find(qn("w:lang"))
            language = language if language is not None else _set(properties, "lang")
            language.set(qn("w:bidi"), _LOCALES[target_lang])
            for item in run.iter(qn("w:t")):
                item.text = mark_breaks(item.text or "", target_lang)
        if target_lang in RTL_LANGS:
            latin = re.search(r"[A-Za-z]", text) or _is_script(properties)
            if RTL_CHAR_RE.search(text) or not latin:
                _set(properties, "rtl")
    if target_lang in RTL_LANGS:
        settings = p_el.get_or_add_pPr()
        if settings.find(qn("w:bidi")) is None:
            settings.insert_element_before(OxmlElement("w:bidi"), *(f"w:{name}" for name in _AFTER_BIDI))
        if was_right:
            # Trong đoạn viết từ phải sang, `left` nghĩa là bên phải: giữ chữ ở đúng chỗ cũ
            for old in settings.findall(qn("w:jc")):
                settings.remove(old)
            place = OxmlElement("w:jc")
            place.set(qn("w:val"), "left")
            settings.insert_element_before(place, *(f"w:{name}" for name in _AFTER_JC))


def _is_right_aligned(paragraph: Any) -> bool:
    """Căn phải trong đoạn vốn viết từ trái sang, kể cả khi do kiểu đoạn quy định."""
    settings = paragraph._p.pPr
    if settings is not None and settings.find(qn("w:bidi")) is not None:
        return False
    align, style = paragraph.alignment, paragraph.style
    while align is None and style is not None:
        align, style = style.paragraph_format.alignment, style.base_style
    return align is not None and "RIGHT" in str(align).upper()


def _write_left_to_right(p_el: Any) -> None:
    """Bỏ chiều viết từ phải sang trái của bản gốc Ả Rập, Do Thái."""
    settings = p_el.pPr
    for bidi in settings.findall(qn("w:bidi")) if settings is not None else []:
        settings.remove(bidi)
    for run in p_el.iter(qn("w:r")):
        properties = run.rPr
        rtl = properties.find(qn("w:rtl")) if properties is not None else None
        if rtl is None:
            continue
        properties.remove(rtl)
        for name in ("b", "i", "sz"):
            found = properties.find(qn(f"w:{name}Cs"))
            if found is not None:
                _set(properties, name, copy.copy(found))
