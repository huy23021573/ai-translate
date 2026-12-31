"""Font và kiểu chữ khi dịch PDF: chọn file font, đọc đậm/nghiêng/màu, bảng mã của font xuất ra."""

from __future__ import annotations

import re
import struct
import sys
import unicodedata
from functools import (
    cache,
    lru_cache,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

from app.pipeline.postprocess import CJK_LANGS
from app.pipeline.scripts import COMPLEX_LANGS, RTL_LANGS, UNSPACED_CHAR_RE, plain_arabic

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


# Font của các hệ chữ riêng: `(thường, đậm)`. Các chữ này không có kiểu nghiêng.
# Trung, Nhật, Hàn cũng cần: font có sẵn của MuPDF không có kiểu đậm nên tiêu đề hiện thành chữ thường.
_NOTO_CJK = ("NotoSansCJK-Regular.ttc", "NotoSansCJK-Bold.ttc")
_LEELAWADEE = ("leelawui.ttf", "leelauib.ttf")
_SCRIPT_FONT_FILES: dict[str, tuple[tuple[str, str], ...]] = {
    "th": (_LEELAWADEE, ("NotoSansThai-Regular.ttf", "NotoSansThai-Bold.ttf")),
    "lo": (_LEELAWADEE, ("NotoSansLao-Regular.ttf", "NotoSansLao-Bold.ttf")),
    "km": (_LEELAWADEE, ("NotoSansKhmer-Regular.ttf", "NotoSansKhmer-Bold.ttf")),
    "hi": (("nirmala.ttc", "nirmala.ttc"), ("nirmala.ttf", "nirmalab.ttf"),
           ("NotoSansDevanagari-Regular.ttf", "NotoSansDevanagari-Bold.ttf")),
    "ar": (("arial.ttf", "arialbd.ttf"), ("NotoSansArabic-Regular.ttf", "NotoSansArabic-Bold.ttf"),
           ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")),
    "he": (("arial.ttf", "arialbd.ttf"), ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"),
           ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")),
    "zh-CN": (("msyh.ttc", "msyhbd.ttc"), _NOTO_CJK),
    "zh-TW": (("msjh.ttc", "msjhbd.ttc"), _NOTO_CJK),
    "ja": (("YuGothM.ttc", "YuGothB.ttc"), ("YuGothR.ttc", "YuGothB.ttc"), _NOTO_CJK),
    "ko": (("malgun.ttf", "malgunbd.ttf"), _NOTO_CJK),
}  # fmt: skip
_RTL_CATEGORY_FILES = {"serif": ("times.ttf", "timesbd.ttf"), "mono": ("cour.ttf", "courbd.ttf")}
# Khoảng cách dòng `(thường, khi thiếu chỗ)`: các chữ có dấu chồng lên trên và xuống dưới cần cao hơn
_LINE_HEIGHTS = {
    "th": (1.35, 1.22), "lo": (1.35, 1.22), "km": (1.5, 1.38), "hi": (1.38, 1.28), "ar": (1.25, 1.16),
}  # fmt: skip


def line_heights(target_lang: str) -> tuple[float, float]:
    return _LINE_HEIGHTS.get(target_lang, (1.16, 1.08))


def _face_from_collection(data: bytes, weight: int) -> bytes:
    """Lấy một kiểu ra khỏi file `.ttc`, vì MuPDF chỉ đọc kiểu đầu tiên nên chữ đậm bị mất."""
    if data[:4] != b"ttcf":
        return data
    count = struct.unpack(">I", data[8:12])[0]
    best: tuple[int, list[tuple[bytes, int, int, int]], bytes] | None = None
    for at in struct.unpack(f">{count}I", data[12 : 12 + 4 * count]):
        tables = [
            struct.unpack(">4sIII", data[at + 12 + 16 * n : at + 28 + 16 * n])
            for n in range(struct.unpack(">H", data[at + 4 : at + 6])[0])
        ]
        os2 = next((offset for tag, _, offset, _ in tables if tag == b"OS/2"), None)
        actual = struct.unpack(">H", data[os2 + 4 : os2 + 6])[0] if os2 is not None else 400
        if best is None or abs(actual - weight) < best[0]:
            best = (abs(actual - weight), tables, data[at : at + 12])
    if best is None:
        return data
    _, tables, header = best
    directory, body = b"", b""
    start = 12 + 16 * len(tables)
    for tag, checksum, offset, length in tables:
        directory += struct.pack(">4sIII", tag, checksum, start + len(body), length)
        body += data[offset : offset + length] + b"\0" * (-length % 4)
    return header + directory + body


@cache
def _script_fonts(target_lang: str, category: str) -> tuple[tuple[str, bytes], ...]:
    """`(tên, nội dung)` của font thường và font đậm cho ngôn ngữ có hệ chữ riêng."""
    if target_lang not in _SCRIPT_FONT_FILES:
        return ()
    families = list(_SCRIPT_FONT_FILES[target_lang])
    if target_lang in RTL_LANGS and category in _RTL_CATEGORY_FILES:
        families.insert(0, _RTL_CATEGORY_FILES[category])
    available = _available_fonts()
    for family in families:
        paths = [available.get(name.lower()) for name in family]
        if all(paths):
            return tuple(
                (f"{target_lang}-{category}-{weight}.ttf", _face_from_collection(path.read_bytes(), weight))
                for path, weight in zip(paths, (400, 700))
            )
    return ()


@cache
def _measuring_font(target_lang: str, category: str, bold: bool) -> Any | None:
    import pymupdf

    fonts = _script_fonts(target_lang, category)
    return pymupdf.Font(fontbuffer=fonts[bool(bold)][1]) if fonts else None


@lru_cache(maxsize=1)
def _available_fonts() -> dict[str, Path]:
    if sys.platform == "win32":
        roots = [Path(r"C:\Windows\Fonts")]
    elif sys.platform == "darwin":
        roots = [Path("/System/Library/Fonts"), Path("/Library/Fonts")]
    else:
        roots = [Path("/usr/share/fonts"), Path("/usr/local/share/fonts")]
    return {
        f.name.lower(): f for root in roots if root.is_dir()
        for f in root.rglob("*") if f.suffix.lower() in {".ttf", ".ttc"}
    }


@lru_cache(maxsize=1)
def _find_font_files() -> dict[str, tuple[Path, ...]]:
    """Tìm họ font đầy đủ đầu tiên của mỗi loại trên máy này."""
    available = _available_fonts()
    found: dict[str, tuple[Path, ...]] = {}
    for category, families in _FONT_FILES.items():
        for family in families:
            paths = [available.get(name.lower()) for name in family]
            if all(paths):
                found[category] = tuple(path for path in paths if path is not None)
                break
    return found


def _build_font_archive(target_lang: str) -> Any:
    """Tạo `Archive` của PyMuPDF chỉ chứa các file font mà `_font_face_css` dùng."""
    import pymupdf

    archive = pymupdf.Archive()
    for paths in _find_font_files().values():
        for path in paths:
            archive.add((path.read_bytes(), path.name))
    for category in _FONT_FILES:
        for name, content in _script_fonts(target_lang, category):
            archive.add((content, name))
    return archive


def _font_face_css(target_lang: str, category: str) -> str:
    """Trả về luật `@font-face` cho ngôn ngữ chữ Latin và Kirin; các hệ chữ khác dùng một họ font riêng."""
    if target_lang in _SCRIPT_FONT_FILES:
        return "".join(
            f"@font-face {{ font-family: doc-{target_lang}; src: url({name}); font-weight:{weight};font-style:{style}; }} "
            for (name, _), weight in zip(_script_fonts(target_lang, category), ("normal", "bold"))
            for style in ("normal", "italic")
        )
    paths = _find_font_files().get(category)
    if not paths:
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
    if target_lang in COMPLEX_LANGS:
        return f"doc-{target_lang}, sans-serif" if _script_fonts(target_lang, category) else "sans-serif"
    if target_lang in CJK_LANGS and _script_fonts(target_lang, category):
        return f"doc-{target_lang}, sans-serif"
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
    """Nối các dòng bị ngắt của PDF, không chèn khoảng trắng vào giữa từ CJK, Thái, Lào, Khmer."""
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
        elif UNSPACED_CHAR_RE.search(out[-1]) and UNSPACED_CHAR_RE.search(nxt_s[0]):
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
_SHARED_GLYPHS = {"\u00a0": " ", "\u00ad": "-", "\u2011": "-"}


def _compact_character_maps(doc: Any, written: str = "") -> None:
    """Viết lại bảng tra hình vẽ sang chữ của mỗi font, chỉ giữ các ký tự có trong `doc`.

    MuPDF ghi một dòng cho mọi hình của cả font. Microsoft Word không đọc được bảng đó
    khi mở PDF và hiện ra số hiệu hình (`Takuto` thành `7DNXWR`).
    `written` là chữ đã đưa vào `doc`: hình ghép của chữ Hindi, Khmer bị MuPDF ghi thành ký tự lạ.
    """
    used = {
        _SHARED_GLYPHS.get(ch, ch) for ch in written or "".join(page.get_text() for page in doc)
        if ch not in "\r\n"
    }
    used |= {" "}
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
            text = plain_arabic(_SHARED_GLYPHS.get(text, text))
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
