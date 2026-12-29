"""Font và kiểu chữ khi dịch PDF: chọn file font, đọc đậm/nghiêng/màu, bảng mã của font xuất ra."""

from __future__ import annotations

import re
import sys
import unicodedata
from functools import (
    lru_cache,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

_CJK_CHAR_RE = re.compile(
    r"[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]"
)


# Mỗi loại dùng một họ font thật: `(thường, đậm, nghiêng, đậm nghiêng)` theo thứ tự ưu tiên.
# Nếu không chỉ rõ file, MuPDF ghép font chính với một font thứ hai cho dấu tiếng Việt,
# và một số phần mềm đọc PDF không vẽ được.
_FONT_FILES: dict[str, tuple[tuple[str, str, str, str], ...]] = {
    "sans": (
        ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"),
        (
            "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf",
            "LiberationSans-Italic.ttf", "LiberationSans-BoldItalic.ttf",
        ),
        (
            "DejaVuSans.ttf", "DejaVuSans-Bold.ttf",
            "DejaVuSans-Oblique.ttf", "DejaVuSans-BoldOblique.ttf",
        ),
    ),
    "serif": (
        ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"),
        (
            "LiberationSerif-Regular.ttf", "LiberationSerif-Bold.ttf",
            "LiberationSerif-Italic.ttf", "LiberationSerif-BoldItalic.ttf",
        ),
    ),
    "mono": (
        ("consola.ttf", "consolab.ttf", "consolai.ttf", "consolaz.ttf"),
        (
            "LiberationMono-Regular.ttf", "LiberationMono-Bold.ttf",
            "LiberationMono-Italic.ttf", "LiberationMono-BoldItalic.ttf",
        ),
    ),
}


@lru_cache(maxsize=1)
def _find_font_files() -> dict[str, tuple[Path, ...]]:
    """Tìm họ font đầy đủ đầu tiên của mỗi loại trên máy này."""
    if sys.platform == "win32":
        roots = [Path(r"C:\Windows\Fonts")]
    elif sys.platform == "darwin":
        roots = [Path("/System/Library/Fonts"), Path("/Library/Fonts")]
    else:
        roots = [Path("/usr/share/fonts"), Path("/usr/local/share/fonts")]
    available = {
        f.name.lower(): f for root in roots if root.is_dir() for f in root.rglob("*.tt[fF]")
    }
    found: dict[str, tuple[Path, ...]] = {}
    for category, families in _FONT_FILES.items():
        for family in families:
            paths = [available.get(name.lower()) for name in family]
            if all(paths):
                found[category] = tuple(path for path in paths if path is not None)
                break
    return found


def _build_font_archive() -> Any:
    """Tạo `Archive` của PyMuPDF chỉ chứa các file font mà `_font_face_css` dùng."""
    import pymupdf

    archive = pymupdf.Archive()
    for paths in _find_font_files().values():
        for path in paths:
            archive.add((path.read_bytes(), path.name))
    return archive


def _font_face_css(target_lang: str, category: str) -> str:
    """Trả về luật `@font-face` cho ngôn ngữ chữ Latin; ngôn ngữ CJK dùng font có sẵn."""
    paths = _find_font_files().get(category)
    if target_lang not in {"vi", "en"} or not paths:
        return ""
    styles = ("", "font-weight:bold;", "font-style:italic;", "font-weight:bold;font-style:italic;")
    return "".join(
        f"@font-face {{ font-family: doc-{category}; src: url({path.name}); {style} }} "
        for path, style in zip(paths, styles)
    )


_MONO_FONT_RE = re.compile(r"mono|courier|consolas|menlo|code|fixed|typewriter|cmtt|nimbusmon", re.I)


_SANS_FONT_RE = re.compile(
    r"sans|arial|helvet|calibri|verdana|tahoma|segoe|roboto|gothic|franklin|myriad|lato|trebuchet|avenir|futura|frutiger|univers|cmss"
    r"|hei\b|simhei|yahei|dotum|gulim|malgun",
    re.I,
)


_SERIF_FONT_RE = re.compile(
    r"times|serif|georgia|garamond|cambria|palatino|mincho|song|simsun|ming|batang|century|minion"
    r"|bookman|baskerville|caslon|didot|nimbusrom|roman|^(?:[A-Z]{6}\+)?(?:cm|sf)(?:r|bx|ti|sl|csc)\w*\d",
    re.I,
)


def _detect_font_category(font_name: str, flags: int = 0) -> str:
    """Tên font là chính; tên lạ thì dựa vào cờ có chân/đơn cách ghi trong file."""
    name = font_name or ""
    if _MONO_FONT_RE.search(name):
        return "mono"
    if _SERIF_FONT_RE.search(name) and not re.search(r"sans|arial|helvet", name, re.I):
        return "serif"
    if _SANS_FONT_RE.search(name):
        return "sans"
    if flags & 8:
        return "mono"
    return "serif" if flags & 4 else "sans"


def _css_font_family(target_lang: str, category: str) -> str:
    if target_lang == "ja":
        return '"Yu Gothic", "MS Gothic", "Hiragino Sans", "Noto Sans CJK JP", sans-serif'
    if target_lang == "ko":
        return '"Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", sans-serif'
    if target_lang == "zh-TW":
        return '"Microsoft JhengHei", "Microsoft YaHei", "PingFang TC", "Noto Sans CJK TC", sans-serif'
    if target_lang == "zh-CN":
        return '"Microsoft YaHei", SimSun, "PingFang SC", "Noto Sans CJK SC", sans-serif'

    if category in _find_font_files():
        return f"doc-{category}"
    if category == "mono":
        return 'Consolas, "Courier New", "Liberation Mono", monospace'
    if category == "serif":
        return '"Times New Roman", Georgia, Cambria, "Liberation Serif", serif'
    return '"Segoe UI", Arial, Calibri, "Liberation Sans", sans-serif'


def _int_color_to_hex(color_int: int) -> str:
    r = (color_int >> 16) & 0xFF
    g = (color_int >> 8) & 0xFF
    b = color_int & 0xFF
    return f"#{r:02x}{g:02x}{b:02x}"


def _join_lines_smart(line_texts: list[str]) -> str:
    """Nối các dòng bị ngắt của PDF, không chèn khoảng trắng vào giữa từ CJK."""
    if not line_texts:
        return ""
    out = line_texts[0].strip()
    for nxt in line_texts[1:]:
        nxt_s = nxt.strip()
        if not nxt_s:
            continue
        if not out:
            out = nxt_s
            continue
        if out.endswith("-") and len(out) > 1 and out[-2].isalpha() and nxt_s[0].islower():
            out = out[:-1] + nxt_s
        elif _CJK_CHAR_RE.search(out[-1]) and _CJK_CHAR_RE.search(nxt_s[0]):
            out = out + nxt_s
        else:
            out = f"{out} {nxt_s}"
    return out


# Nhiều hãng font viết tắt độ đậm: `-Bd`, `-Blk`, `-Dem`, `-Medi`; LaTeX dùng `CMBX`
_BOLD_FONT_RE = re.compile(
    r"bold|black|heavy|demi|[-_,](?:Bd|Blk|Hv|Dem|Medi|Xbd|Eb|Sb)(?![a-z])|[-_,]Medi(?=Ital)|(?:cm|sf)s?s?bx|^(?:\w{6}\+)?Adv\w+\.BI?(?!\w)",
    re.I,
)


_ITALIC_FONT_RE = re.compile(r"ital|obliq|slant|[-_,](?:\w*[a-z])?It$|^(?:\w{6}\+)?Adv\w+\.B?I(?!\w)")


def _span_style(sp: dict[str, Any]) -> tuple[float, bool, bool, str, int]:
    size = float(sp.get("size") or 11.0)
    flags = int(sp.get("flags") or 0)
    font_name = str(sp.get("font") or "")
    is_bold = bool(flags & 16) or bool(_BOLD_FONT_RE.search(font_name))
    is_italic = bool(flags & 2) or bool(_ITALIC_FONT_RE.search(font_name))
    cat = _detect_font_category(font_name, flags)
    color = int(sp.get("color") or 0)
    return size, is_bold, is_italic, cat, color


_CMAP_RANGE_RE = re.compile(r"^<([0-9a-f]{4})>\s*<([0-9a-f]{4})>\s*<([0-9a-f]{4})>\s*$", re.I | re.M)


_CMAP_CHAR_RE = re.compile(r"^<([0-9a-f]{4})>\s*<((?:[0-9a-f]{4})+)>\s*$", re.I | re.M)


# Các font như Arial vẽ những cặp này bằng cùng một hình, và MuPDF ghi lại ký tự hiếm hơn
_SHARED_GLYPHS = {"\u00a0": " ", "\u00ad": "-"}


def _compact_character_maps(doc: Any) -> None:
    """Viết lại bảng tra hình vẽ sang chữ của mỗi font, chỉ giữ các ký tự có trong `doc`.

    MuPDF ghi một dòng cho mọi hình của cả font. Microsoft Word không đọc được bảng đó
    khi mở PDF và hiện ra số hiệu hình (`Takuto` thành `7DNXWR`).
    """
    used = {
        _SHARED_GLYPHS.get(ch, ch) for page in doc for ch in page.get_text() if ch not in "\r\n"
    }
    for xref in range(1, doc.xref_length()):
        kind, value = doc.xref_get_key(xref, "ToUnicode")
        if kind != "xref" or doc.xref_get_key(xref, "Subtype")[1] != "/Type0":
            continue
        cmap_xref = int(value.split()[0])
        source = doc.xref_stream(cmap_xref).decode("latin-1")
        source = source.partition("endcodespacerange")[2]
        glyphs: dict[int, str] = {}
        for first, last, start in _CMAP_RANGE_RE.findall(source):
            for offset in range(int(last, 16) - int(first, 16) + 1):
                glyphs[int(first, 16) + offset] = chr(int(start, 16) + offset)
        for glyph, text in _CMAP_CHAR_RE.findall(source):
            glyphs[int(glyph, 16)] = bytes.fromhex(text).decode("utf-16-be", "replace")

        entries: list[str] = []
        for glyph, text in sorted(glyphs.items()):
            text = _SHARED_GLYPHS.get(text, text)
            # Chữ ghép (`fi`) được đọc lại thành từng chữ rời
            if set(text) <= used or set(unicodedata.normalize("NFKC", text)) <= used:
                encoded = text.encode("utf-16-be", "surrogatepass").hex().upper()
                entries.append(f"<{glyph:04X}> <{encoded}>")
        if not entries:
            continue
        blocks = [entries[k : k + 100] for k in range(0, len(entries), 100)]
        body = "\n".join(
            f"{len(block)} beginbfchar\n" + "\n".join(block) + "\nendbfchar" for block in blocks
        )
        doc.update_stream(
            cmap_xref,
            (
                "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
                "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
                "/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
                "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
                f"{body}\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend"
            ).encode("ascii"),
        )
