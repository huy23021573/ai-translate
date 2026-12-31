"""Tách một đoạn văn Word thành các phần cần dịch và ghi bản dịch trở lại đúng chỗ.

Chữ của một đoạn nằm rải trong nhiều thẻ, xen với những thứ không phải chữ: công thức, dấu chú
thích, số tham chiếu tự động, hình trong dòng. Những thứ đó được thay bằng mã `{{m1}}` khi gửi đi
dịch, rồi đặt lại vào đúng vị trí của mã trong bản dịch. Tab và ngắt trang chia đoạn thành các
phần dịch riêng, nên các cột căn bằng tab không bao giờ bị dồn vào nhau.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any

from app.documents.batch_translator import is_translatable_segment
from app.documents.inline_math import MATH_TOKEN_RE
from app.documents.inline_tags import BOLD_TAG_BASE

_RUN_TAG_TOKEN_RE = re.compile(r"<r(\d+)>([\s\S]*?)</r\1>")
_ANY_RUN_TAG_RE = re.compile(r"</?r\d+>")
# Chỉ số trên/dưới không cần dịch: số, dấu, hoặc một chữ cái (`10⁶`, `CO₂`, `xₙ`)
_SCRIPT_RE = re.compile(r"\s*(?:[\d+\-−–=(),.*†‡§′]+|[A-Za-zΑ-Ωα-ω])\s*")
# Phần đứng liền trước chỉ số và đi cùng nó: đơn vị, ký hiệu hóa học, biến, số
_SCRIPT_BASE_RE = re.compile(r"(?:(?<![A-Za-z])(?:[kcdmµ]?m|ft|[A-Za-zΑ-Ωα-ω]|[A-Z]{2})|\d+)$")
_ORDINAL_RE = re.compile(r"\s*(?:st|nd|rd|th)\s*", re.IGNORECASE)
# Đơn vị có số mũ mà model đã viết hẳn thành chữ (`mét vuông`)
_UNIT_RE = re.compile(r"(?:[kcdmµ]?m|ft)([23²³])")
_UNIT_WORDS = {
    "2": re.compile(r"vuông|square|平方|平米|제곱|carrée?s?\b|quadrat|cuadrad|quadrad|квадратн|persegi|ตารางเมตร|ຕາ[ລຣ]າງ|ແມັດກາ|ការ៉េ|वर्ग|مربع|מ.?ר\b|רבוע", re.IGNORECASE),
    "3": re.compile(r"khối|cubic|立方|立米|세제곱|\bcubes?\b|kubik|cúbic|\bcubi|кубич|kubik|ลูกบาศก์|ກ້ອນ|គូប|घन|مكعب|מעוקב", re.IGNORECASE),
}
# Thẻ con của `<w:r>` là chữ thường, `run.text` đọc và ghi được
_TEXT_TAGS = {"t", "noBreakHyphen", "softHyphen", "cr"}
# Thẻ bao không có ý nghĩa với người đọc: lấy phần bên trong ra
_WRAPPERS = {"smartTag", "ins", "moveTo", "customXml"}
# Những trường mà phần chữ hiện ra là nội dung, không phải số tự động
_TEXT_FIELDS = {"HYPERLINK", "TOC", "QUOTE", "FORMTEXT", "IF", "MERGEFIELD"}


def _local(element: Any) -> str:
    return element.tag.rsplit("}", 1)[-1] if isinstance(element.tag, str) else ""


def _run_of(element: Any, paragraph: Any) -> Any:
    from docx.text.run import Run

    return Run(element, paragraph)


def is_bold(run: Any) -> bool:
    """Chữ đậm đặt trên chính run, hoặc do kiểu ký tự như `Strong` của Word."""
    if run.bold is not None:
        return bool(run.bold)
    if run._r.style is None:
        return False
    return bool(run.style.font.bold)


def _run_style_signature(run: Any) -> tuple[Any, ...]:
    font = run.font
    color_rgb = str(font.color.rgb) if (font.color and font.color.rgb) else None
    size_pt = int(font.size) if font.size else None
    return (
        is_bold(run),
        bool(run.italic),
        bool(run.underline),
        font.name or "",
        size_pt,
        color_rgb,
        str(font.highlight_color) if font.highlight_color else None,
        bool(font.strike),
        bool(font.subscript),
        bool(font.superscript),
    )


@dataclass(slots=True)
class _Group:
    """Chữ liền nhau cùng kiểu; `text` có thể chứa mã của công thức, chú thích."""

    text: str
    bold: bool
    style: Any | None  # `<w:rPr>`
    signature: tuple[Any, ...]
    link: Any | None = None  # thẻ `<w:hyperlink>` bao ngoài


@dataclass(slots=True)
class _Part:
    """Phần chữ nằm giữa hai tab hoặc hai chỗ ngắt."""

    parent: Any
    groups: list[_Group] = field(default_factory=list)
    anchors: list[list[Any]] = field(default_factory=list)
    old: list[Any] = field(default_factory=list)  # các thẻ sẽ được thay

    @property
    def tagged(self) -> bool:
        most = 40 if any(group.link is not None for group in self.groups) else 16
        return 1 < len(self.groups) <= most

    @property
    def text(self) -> str:
        if not self.tagged:
            return "".join(group.text for group in self.groups)
        return "".join(
            f"<r{tag}>{group.text}</r{tag}>"
            for index, group in enumerate(self.groups)
            # Liên kết cũng được đánh dấu như chữ đậm, nếu không bản dịch mất chỗ bấm
            for tag in [index + BOLD_TAG_BASE if group.bold or group.link is not None else index]
        )


@dataclass(slots=True)
class ParagraphSlot:
    paragraph: Any
    parts: list[_Part]

    @property
    def segments(self) -> list[str]:
        return [part.text for part in self.parts]

    @property
    def serialized_text(self) -> str:
        return "\t".join(self.segments)

    @property
    def groups(self) -> list[_Group]:
        return [group for part in self.parts for group in part.groups]


def visible_runs(paragraph: Any) -> list[Any]:
    """Mọi run có chữ của đoạn, kể cả trong liên kết; không lấy phần đã xóa và text box."""
    found: list[Any] = []

    def _walk(element: Any) -> None:
        for child in element:
            kind = _local(child)
            if kind == "r":
                found.append(_run_of(child, paragraph))
            elif kind in _WRAPPERS | {"hyperlink", "sdt", "sdtContent", "fldSimple"}:
                _walk(child)

    _walk(paragraph._p)
    return found


def _unwrap(parent: Any) -> None:
    for child in list(parent):
        kind = _local(child)
        if kind in _WRAPPERS:
            _unwrap(child)
            for inner in list(child):
                if _local(inner) not in {"smartTagPr", "customXmlPr"}:
                    child.addprevious(inner)
            parent.remove(child)
        elif kind == "hyperlink":
            _unwrap(child)


def _split_mixed_runs(parent: Any) -> None:
    """Mỗi run chỉ còn chữ, hoặc chỉ còn đúng một thứ khác (tab, hình, dấu chú thích)."""
    for run in list(parent):
        kind = _local(run)
        if kind == "hyperlink":
            _split_mixed_runs(run)
        if kind != "r":
            continue
        body = [child for child in run if _local(child) != "rPr"]
        plain = [_is_text(child) for child in body]
        if len(body) < 2 or all(plain):
            continue
        style = run.find(run.tag.replace("}r", "}rPr"))
        previous_plain = False
        target = None
        for child, is_plain in zip(body, plain):
            if target is None or not (is_plain and previous_plain):
                target = run.makeelement(run.tag, dict(run.attrib))
                if style is not None:
                    target.append(copy.deepcopy(style))
                run.addprevious(target)
            target.append(child)
            previous_plain = is_plain
        parent.remove(run)


def _is_text(child: Any) -> bool:
    return _local(child) in _TEXT_TAGS or (
        _local(child) == "br" and not any(key.endswith("}type") for key in child.attrib)
    )


def _is_floating(run: Any) -> bool:
    """Hình đặt tự do trên trang: vị trí của nó không phụ thuộc vào chữ."""
    inside = {_local(element) for element in run.iter()}
    if "inline" in inside:
        return False
    return "anchor" in inside or "pict" in inside


def _kind_of(element: Any) -> str:
    """`text`, `break` (chia phần), `anchor` (đi theo câu) hoặc `skip` (đứng yên)."""
    kind = _local(element)
    if kind == "oMath":
        return "anchor"
    if kind in {"oMathPara", "sdt"}:
        return "break"
    if kind != "r":
        return "skip"
    body = {_local(child) for child in element if _local(child) != "rPr"}
    if not body or body <= {"lastRenderedPageBreak", "fldChar", "instrText", "annotationRef", "commentReference"}:
        return "skip"
    if all(_is_text(child) for child in element if _local(child) != "rPr"):
        return "text"
    if body & {"tab", "ptab", "br"}:
        return "break"
    return "skip" if _is_floating(element) else "anchor"


def _automatic_fields(children: list[Any]) -> dict[int, list[Any]]:
    """Các trường tự động nằm trọn trong đoạn (`Hình 1`, `mục 2.1`, số trang).

    Trả về vị trí bắt đầu và toàn bộ các thẻ của trường đó.
    """
    result: dict[int, list[Any]] = {}
    opened: list[tuple[int, list[str]]] = []
    for index, child in enumerate(children):
        for element in child.iter() if _local(child) == "r" else ():
            kind = _local(element)
            if kind == "instrText" and opened:
                opened[-1][1].append(element.text or "")
            elif kind == "fldChar":
                state = next((v for k, v in element.attrib.items() if k.endswith("fldCharType")), "")
                if state == "begin":
                    opened.append((index, []))
                elif state == "end" and opened:
                    start, code = opened.pop()
                    name = "".join(code).split()
                    if name and name[0].upper() not in _TEXT_FIELDS:
                        for inner in [i for i in result if start < i <= index]:
                            del result[inner]
                        result[start] = children[start : index + 1]
    return result


def _read_parts(parent: Any, paragraph: Any) -> list[_Part]:
    parts: list[_Part] = []
    current = _Part(parent)

    def _close() -> None:
        nonlocal current
        if current.old:
            parts.append(current)
        current = _Part(parent)

    def _add_text(run_el: Any, link: Any | None) -> None:
        run = _run_of(run_el, paragraph)
        if not run.text:
            return
        if (run.font.superscript or run.font.subscript) and _SCRIPT_RE.fullmatch(run.text):
            _add_anchor([*_take_base(link), run_el], link)
            return
        signature = _run_style_signature(run)
        last = current.groups[-1] if current.groups else None
        if last is not None and last.link is link and run.font.superscript and _ORDINAL_RE.fullmatch(run.text):
            last.text += run.text  # `1st`: đuôi thứ tự được dịch cùng với số, không còn là số mũ
            return
        if last is not None and last.link is link and last.signature in ((), signature):
            last.text += run.text
            if last.signature == ():
                last.signature, last.bold, last.style = signature, is_bold(run), _style_of(run_el)
        else:
            current.groups.append(_Group(run.text, is_bold(run), _style_of(run_el), signature, link))

    def _take_base(link: Any | None) -> list[Any]:
        """Lấy `m` của `m²` ra khỏi câu, để model không dịch riêng nó rồi bỏ rơi số mũ."""
        last = current.groups[-1] if current.groups else None
        base = _SCRIPT_BASE_RE.search(last.text) if last is not None and last.link is link else None
        if base is None:
            return []
        element = paragraph._p.makeelement(paragraph._p.tag.rsplit("}", 1)[0] + "}r", {})
        if last.style is not None:
            element.append(copy.deepcopy(last.style))
        _run_of(element, paragraph).text = base.group()
        last.text = last.text[: base.start()]
        if not last.text:
            current.groups.pop()
        return [element]

    def _add_anchor(elements: list[Any], link: Any | None) -> None:
        current.anchors.append(elements)
        token = f"{{{{m{len(current.anchors)}}}}}"
        if current.groups and current.groups[-1].link is link:
            current.groups[-1].text += token
        else:
            current.groups.append(_Group(token, False, None, (), link))

    children = list(parent)
    fields = _automatic_fields(children)
    index = 0
    while index < len(children):
        child = children[index]
        if index in fields:
            _add_anchor(fields[index], None)
            current.old.extend(fields[index])
            index += len(fields[index])
            continue
        index += 1
        kind = _local(child)
        if kind == "fldSimple":
            _add_anchor([child], None)
            current.old.append(child)
        elif kind == "hyperlink":
            inner = [_kind_of(item) for item in child]
            has_field = any(_local(item) == "fldChar" for item in child.iter())
            if "break" in inner or has_field:
                # Dòng mục lục: cả tên mục, tab và số trang đều nằm trong liên kết
                _close()
                parts.extend(_read_parts(child, paragraph))
                continue
            for item, item_kind in zip(list(child), inner):
                if item_kind == "text":
                    _add_text(item, child)
                elif item_kind == "anchor":
                    _add_anchor([item], child)
            current.old.append(child)
        else:
            what = _kind_of(child)
            if what == "text":
                _add_text(child, None)
                current.old.append(child)
            elif what == "anchor":
                _add_anchor([child], None)
                current.old.append(child)
            elif any(_local(item) == "fldChar" for item in child):
                # Ranh giới của trường liên kết kiểu cũ: chữ hai bên không được trộn vào nhau
                _close()
            elif what == "break":
                _close()
                content = next((item for item in child if _local(item) == "sdtContent"), None)
                if content is not None:
                    parts.extend(_read_parts(content, paragraph))
    _close()
    return parts


def _style_of(run_el: Any) -> Any | None:
    return copy.deepcopy(run_el.rPr) if run_el.rPr is not None else None


def _merge_by_weight(groups: list[_Group]) -> list[_Group]:
    """Gộp các nhóm kề nhau cùng đậm hoặc cùng thường, theo kiểu của nhóm dài nhất."""
    merged: list[_Group] = []
    longest = 0
    for group in groups:
        last = merged[-1] if merged else None
        if last is not None and last.bold == group.bold and last.link is group.link:
            if len(group.text) > longest:
                last.style, longest = group.style, len(group.text)
            last.text += group.text
        else:
            merged.append(copy.copy(group))
            longest = len(group.text)
    return merged


def read_paragraph(paragraph: Any) -> ParagraphSlot | None:
    """Chuẩn bị một đoạn để dịch, None nếu không có chữ nào cần dịch."""
    text = "".join(run.text for run in visible_runs(paragraph))
    if not is_translatable_segment(text):
        return None
    p_el = paragraph._p
    _unwrap(p_el)
    _split_mixed_runs(p_el)
    parts = [part for part in _read_parts(p_el, paragraph) if is_translatable_segment(part.text)]
    if not parts:
        return None
    for part in parts:
        if len(part.groups) > 8:
            # Quá nhiều thẻ làm model rối: chữ đậm quan trọng hơn font và màu
            part.groups = _merge_by_weight(part.groups)
    return ParagraphSlot(paragraph, parts)


def _pieces_of(part: _Part, translated: str) -> list[tuple[int, str]]:
    """Các cặp `(nhóm, chữ)` theo thứ tự của bản dịch."""
    longest = max(range(len(part.groups)), key=lambda i: len(part.groups[i].text))
    if not part.tagged or not _RUN_TAG_TOKEN_RE.search(translated):
        return [(longest, _ANY_RUN_TAG_RE.sub("", translated))]
    # Chữ nằm ngoài thẻ là chữ thường
    regular = [i for i, group in enumerate(part.groups) if not group.bold and group.link is None]
    default = max(regular or range(len(part.groups)), key=lambda i: len(part.groups[i].text))
    pieces: list[tuple[int, str]] = []
    position = 0
    for match in _RUN_TAG_TOKEN_RE.finditer(translated):
        pieces.append((default, translated[position : match.start()]))
        index = int(match.group(1)) % BOLD_TAG_BASE
        pieces.append((index if index < len(part.groups) else default, match.group(2)))
        position = match.end()
    pieces.append((default, translated[position:]))
    cleaned = [(index, _ANY_RUN_TAG_RE.sub("", text)) for index, text in pieces]
    return [(index, text) for index, text in cleaned if text]


def _anchor_text(elements: list[Any]) -> str:
    return "".join(el.text or "" for item in elements for el in item.iter() if _local(el) == "t")


def _written_out(elements: list[Any], translated: str) -> bool:
    """Model đã viết đơn vị thành chữ; đặt thêm `m²` ở cuối câu thì thành thừa."""
    unit = _UNIT_RE.fullmatch(_anchor_text(elements).strip())
    return unit is not None and bool(
        _UNIT_WORDS[unit.group(1).translate(str.maketrans("²³", "23"))].search(translated)
    )


def _with_every_anchor(part: _Part, translated: str) -> str:
    """Model làm rơi mã nào thì đặt lại mã đó: đầu câu nếu vốn ở đầu, còn lại ở cuối."""
    seen: set[int] = set()

    def _once(match: re.Match[str]) -> str:
        number = int(match.group(1))
        if number in seen or not 1 <= number <= len(part.anchors):
            return ""
        seen.add(number)
        return match.group(0)

    translated = MATH_TOKEN_RE.sub(_once, translated)
    source = _ANY_RUN_TAG_RE.sub("", part.text).lstrip()
    before = after = ""
    for number in range(1, len(part.anchors) + 1):
        if number in seen or _written_out(part.anchors[number - 1], translated):
            continue
        token = f"{{{{m{number}}}}}"
        if number == 1 and source.startswith(token):
            before = token
        else:
            after += token
    return before + translated.rstrip() + after if after else before + translated


def _write_part(part: _Part, translated: str, paragraph: Any) -> None:
    translated = _with_every_anchor(part, translated)
    marker = part.old[0]
    link_shells: dict[int, Any] = {}

    def _put(element: Any, link: Any | None) -> None:
        if link is None:
            marker.addprevious(element)
            return
        last = marker.getprevious()
        shell = link_shells.get(id(link))
        if shell is None or last is not shell:
            shell = link.makeelement(link.tag, dict(link.attrib))
            marker.addprevious(shell)
            link_shells[id(link)] = shell
        shell.append(element)

    r_tag = paragraph._p.tag.rsplit("}", 1)[0] + "}r"
    for index, text in _pieces_of(part, translated):
        group = part.groups[index]
        position = 0
        for match in [*MATH_TOKEN_RE.finditer(text), None]:
            words = text[position : match.start() if match else len(text)]
            if words:
                element = paragraph._p.makeelement(r_tag, {})
                if group.style is not None:
                    element.append(copy.deepcopy(group.style))
                _put(element, group.link)
                _run_of(element, paragraph).text = words
            if match:
                position = match.end()
                for anchor in part.anchors[int(match.group(1)) - 1]:
                    _put(copy.deepcopy(anchor), group.link)
    for element in part.old:
        if _local(element) == "hyperlink":
            # Dấu trang nằm trong liên kết vẫn là đích đến của mục lục và tham chiếu
            for child in list(element):
                if _local(child) in {"bookmarkStart", "bookmarkEnd"}:
                    marker.addprevious(child)
    for element in part.old:
        element.getparent().remove(element)


def write_paragraph(slot: ParagraphSlot, translated: str | list[str]) -> None:
    """Ghi bản dịch của từng phần vào đoạn văn, giữ định dạng và những thứ nằm xen trong câu."""
    texts = translated.split("\t") if isinstance(translated, str) else translated
    if len(texts) != len(slot.parts):
        texts = [" ".join(texts), *[""] * (len(slot.parts) - 1)]
    for part, text in zip(slot.parts, texts):
        _write_part(part, text, slot.paragraph)
