"""Làm sạch bản dịch, kiểm tra định dạng và phát hiện chữ gốc còn sót theo ngôn ngữ đích."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable

from app.pipeline.chunker import extract_protected_fragments
from app.pipeline.scripts import COMPLEX_LANGS, SCRIPT_RES, lao_letters, main_script, western_digits

# Lời mở đầu thừa mà AI hay viết, bằng tiếng Việt, Anh, Nhật, Hàn và Trung.
_PREAMBLE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"^(?:dưới\s+đây\s+là|đây\s+là|sau\s+đây\s+là)\s+bản\s+dịch(?:\s+tiếng\s+việt)?(?:\s+của\s+đoạn\s+văn(?:\s+bản)?)?\s*[:\-–]\s*",
        re.IGNORECASE,
    ),
    re.compile(r"^bản\s+dịch(?:\s+tiếng\s+việt)?\s*[:\-–]\s*", re.IGNORECASE),
    re.compile(
        r"^(?:here\s+is\s+the\s+(?:vietnamese|english|japanese|korean|chinese|french|german|spanish|portuguese|italian|russian|indonesian|thai|lao|khmer|hindi|arabic|hebrew)?\s*translation|"
        r"(?:vietnamese|english|japanese|korean|chinese|french|german|spanish|portuguese|italian|russian|indonesian|thai|lao|khmer|hindi|arabic|hebrew)?\s*translation)\s*[:\-–]\s*",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:voici\s+la\s+traduction|traduction|(?:hier\s+ist\s+die\s+)?übersetzung|aquí\s+está\s+la\s+traducción"
        r"|traducción|aqui\s+está\s+a\s+tradução|tradução|ecco\s+la\s+traduzione|traduzione|вот\s+перевод|перевод"
        r"|คำแปล|ຄຳແປ|ការបកប្រែ|अनुवाद|الترجمة|תרגום|berikut\s+(?:adalah\s+)?terjemahan(?:nya)?|terjemahan)\s*[:៖]\s*",
        re.IGNORECASE,
    ),
    re.compile(r"^(?:以下は翻訳です|翻訳結果|翻訳)\s*[:：]\s*"),
    re.compile(r"^(?:以下是翻译|翻译结果|翻译|翻譯結果|翻譯)\s*[:：]\s*"),
    re.compile(r"^(?:번역\s*결과|번역)\s*[:：]\s*"),
]

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>\s*", re.IGNORECASE)

_TAG_WRAP_RE = re.compile(
    r"^\s*<(?:translation|source_text|output)>\s*([\s\S]*?)\s*</(?:translation|source_text|output)>\s*$",
    re.IGNORECASE,
)

CJK_LANGS = frozenset({"ja", "ko", "zh-CN", "zh-TW"})

# Mọi chữ Hán, Hiragana/Katakana hoặc Hangul
_CJK_LEAK_RE = re.compile(
    r"[\u3040-\u309F\u30A0-\u30FF\u31F0-\u31FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]+"
)
# Words containing Vietnamese-exclusive diacritics (ă, đ, ơ, ư, stacked tone marks)
_VI_WORD_LEAK_RE = re.compile(
    r"\b[^\W\d_]*[ăđơưĂĐƠƯ\u1EA0-\u1EF9\u0128\u0129\u0168\u0169][^\W\d_]*\b"
)
_CODE_AND_URL_RE = re.compile(r"```[\s\S]*?```|`[^`\n]+`|https?://[^\s<>)\]]+")
_KEPT_NAME_RE = re.compile(
    r"[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF々]+"
    r"(?:[ \u3000][\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF々]+)?\s*\[cần kiểm tra\]"
)


def clean_translation_output(translated: str, *, source_text: str) -> str:
    """Bỏ khối suy nghĩ `<think>`, lời mở đầu của AI, thẻ XML bị lọt và dấu khối code thừa."""
    cleaned = _THINK_BLOCK_RE.sub("", translated).strip()
    if not cleaned:
        return ""

    tag_match = _TAG_WRAP_RE.match(cleaned)
    if tag_match:
        cleaned = tag_match.group(1).strip()

    if (
        not source_text.strip().startswith("```")
        and cleaned.startswith("```")
        and cleaned.endswith("```")
    ):
        inner = re.sub(r"^```[a-zA-Z0-9_\-]*\n?", "", cleaned)
        inner = re.sub(r"\n?```$", "", inner)
        cleaned = inner.strip()

    for _ in range(2):
        before = cleaned
        for pattern in _PREAMBLE_PATTERNS:
            cleaned = pattern.sub("", cleaned, count=1).strip()
        if cleaned == before:
            break

    source = source_text.strip()
    if _ASKS_FOR_TEXT_RE.search(cleaned) and len(source) < 200 and not _ASKS_FOR_TEXT_RE.search(source):
        return source_text  # Model hỏi lại vì đoạn quá ngắn hoặc khó hiểu
    if _PLACEHOLDER_RE.fullmatch(source) or (
        len(source) <= 12 and "\n" not in source and len(cleaned) > max(48, len(source) * 8)
    ):
        return source_text  # Nhãn quá ngắn, model trả lời thay vì dịch
    cleaned = _match_bullet(source_text, _match_punctuation(source_text, cleaned))
    cleaned = _match_item_number(source_text, cleaned)
    cleaned = _match_clause_letters(source_text, _match_months(source_text, cleaned))
    cleaned = _match_amounts(source_text, _match_thai_years(source_text, cleaned))
    cleaned = _match_currency(source_text, cleaned)
    cleaned = _match_script_weekdays(source_text, cleaned)
    return _match_weekdays(source_text, cleaned)


_THAI_POLITE_RE = re.compile(r"\s*(?:ค่ะ\s*/\s*ครับ|ครับ\s*/\s*ค่ะ|นะคะ|นะครับ)\s*(?=$|</r)")
_LATIN_GLOSS_RE = re.compile(r"\s*[(（]([A-Za-z][A-Za-z ,'-]*)[)）]")


_ASKS_FOR_TEXT_RE = re.compile(
    r"(?:vui lòng|hãy|xin)\s+(?:cung cấp|gửi|nhập)[^.]{0,40}(?:văn bản|đoạn văn|ngữ cảnh)[^.]{0,30}dịch"
    r"|không (?:có )?đủ ngữ cảnh"
    r"|không (?:có|thể|đủ)[^.]{0,30}(?:để dịch|dịch (?:văn bản|chính xác|đoạn))|không có văn bản"
    r"|please (?:provide|enter|send)[^.]{0,40}text|(?:no|empty) text (?:to translate|provided|was)"
    r"|(?:can(?:no|')t|unable to) translate"
    r"|अनुवाद करने के लिए कोई|कृपया[^।]{0,30}पाठ|ບໍ່ມີຂໍ້ຄວາມ|ไม่มีข้อความ(?:ที่จะ|ให้)แปล|មិនអាចបកប្រែ"
    r"|لا يوجد نص|يرجى (?:تقديم|إدخال) النص|אין טקסט",
    re.IGNORECASE,
)
_PLACEHOLDER_RE = re.compile(r"n\s*/\s*a|n\.a\.|tb[acd]", re.I)
_BULLET_RE = re.compile(r"^\s*([•●▪◦○◯■□◆◇►▶‣➢➤✓✔])")


def _match_bullet(source: str, translated: str) -> str:
    """Giữ đúng dấu đầu dòng của bản gốc: model hay đổi `○` thành `●`."""
    wanted, got = _BULLET_RE.match(source), _BULLET_RE.match(translated)
    if wanted and got and wanted.group(1) != got.group(1):
        return translated[: got.start(1)] + wanted.group(1) + translated[got.end(1) :]
    return translated


_ITEM_NUMBER_RE = re.compile(r"^((?:<r\d+>|\*\*)*)(\d{1,2}(?:\.\d{1,2})*[.)])\s+(?=[^\W\d_])")


def _match_item_number(source: str, translated: str) -> str:
    """Đặt lại số mục ở đầu (`1. Giới thiệu`) nếu model bỏ mất."""
    wanted = _ITEM_NUMBER_RE.match(source.lstrip())
    if wanted is None or not translated:
        return translated
    number = wanted.group(2)
    if re.search(rf"(?<!\d){re.escape(number[:-1])}(?!\d)", western_digits(translated)):
        return translated
    opening = re.match(r"(?:<r\d+>|\*\*)*", translated)
    at = opening.end() if opening else 0
    return f"{translated[:at]}{number} {translated[at:]}"


def _match_years(source: str, translated: str) -> str:
    """Trả năm Phật lịch model tự đổi (`2570`) về đúng năm ghi trong bản gốc (`2027`)."""
    years = list(dict.fromkeys(re.findall(r"(?<!\d)(?:1[89]|20)\d\d(?!\d)", source)))
    for year in years:
        thai_year = str(int(year) + 543)
        # Model hay cộng sai (2027 thành 2560): chỉ có một năm thì vẫn biết chắc là năm nào
        others = set(re.findall(r"(?<![\d.,])2[45]\d\d(?![\d.,]\d|\d)", translated)) - set(re.findall(r"\d+", source))
        if len(years) == 1 and len(others) == 1:
            thai_year = others.pop()
        if year not in translated and thai_year not in source:
            translated = re.sub(rf"(?:พ\.?\s*ศ\.?\s*)?(?<!\d){thai_year}(?!\d)", year, translated)
    return translated


_GROUPED_RE = re.compile(r"(?<![\d.,])\d{1,3}(?:([.,])\d{3})(?:\1\d{3})*(?![\d]|[.,]\d)")
_SCALED_RE = re.compile(r"(?<![\d.,])(\d[\d,]*(?:\.\d+)?)\s*([万萬만億亿억])(?:000)?(?![\d万萬만億亿억])")
_INDIAN_RE = re.compile(r"(?<![\d.,])\d{1,2}(?:,\d{2})+,\d{3}(?![\d]|[.,]\d)")


# Tên tiền nước khác mà model hay viết thay cho đồng Việt Nam: won, kip, đô la, baht
_WRONG_CURRENCY_RE = re.compile(r"(\d\s*)(?:וונג|וון|דונג|វ៉ុន|រៀល|ដុល្លារ|ກີບ|ໂດລາ(?:\s?ສະຫະລັດ)?|ໂດລ|ບາດ)(?!\w)")


def _match_currency(source: str, translated: str) -> str:
    """Số tiền của bản gốc chỉ tính bằng đồng thì bản dịch Lào, Khmer, Do Thái ghi `VND`."""
    if not re.search(r"\d\s?(?:(?:nghìn|ngàn|triệu|tỷ|tỉ)\s)?(?:đồng\b|VND|VNĐ)", source):
        return translated
    if re.search(r"[$€¥₩]|\b(?:đô|won|kip|baht|riel|USD|EUR)\b", source, re.I):
        return translated
    return _WRONG_CURRENCY_RE.sub(r"\1VND", translated)


def _match_amounts(source: str, translated: str) -> str:
    """Sửa số tiền lệch 10, 100 lần khi model đổi cách viết: `12.600.000` là `1260万`, không phải `126万`."""

    def _off_by_zeros(value: float, amount: int) -> bool:
        return any(round(value * 10**n) == amount or round(value) == amount * 10**n for n in (1, 2, 3))

    amounts = {int(re.sub(r"\D", "", m.group())) for m in _GROUPED_RE.finditer(source)}
    amounts = {n for n in amounts if n >= 10_000}
    if not amounts:
        return translated

    def _fix_scaled(match: re.Match[str]) -> str:
        unit = match.group(2)
        value = float(match.group(1).replace(",", "")) * (10**8 if unit in "億亿억" else 10**4)
        right = [n for n in amounts if _off_by_zeros(value, n)]
        if round(value) in amounts or len(right) != 1:
            return match.group()
        if right[0] % 10_000 or unit in "億亿억":
            return f"{right[0]:,}"
        return f"{right[0] // 10_000}{unit}"

    def _fix_indian(match: re.Match[str]) -> str:
        value = int(match.group().replace(",", ""))
        right = [n for n in amounts if _off_by_zeros(value, n)]
        return f"{right[0]:,}" if value not in amounts and len(right) == 1 else match.group()

    return _INDIAN_RE.sub(_fix_indian, _SCALED_RE.sub(_fix_scaled, translated))


_THAI_YEAR_RE = re.compile(r"(?:พ\.?\s*ศ\.?|ปี|คม|ยน|พันธ์|\d/\d{1,2}/)\s*(2[45]\d\d)(?!\d)")
_YEAR_RE = re.compile(r"(?<!\d)(?:1[89]|2[0-5])\d\d(?!\d)")


def _match_thai_years(source: str, translated: str) -> str:
    """Đổi năm Phật lịch của bản gốc tiếng Thái (`2571`) ra dương lịch (`2028`); model hay trừ sai."""
    if main_script(source) != "th" or main_script(translated) in {"th", "lo", "km"}:
        return translated
    years = list(dict.fromkeys(_THAI_YEAR_RE.findall(western_digits(source))))
    for year in years:
        western = str(int(year) - 543)
        if western in translated:
            continue
        if year in translated:
            translated = translated.replace(year, western)
        elif len(years) == 1 and len(found := set(_YEAR_RE.findall(translated)) - set(_YEAR_RE.findall(source))) == 1:
            translated = translated.replace(found.pop(), western)
    return translated


_MONTHS = {
    "th": "มกราคม กุมภาพันธ์ มีนาคม เมษายน พฤษภาคม มิถุนายน กรกฎาคม สิงหาคม กันยายน ตุลาคม พฤศจิกายน ธันวาคม".split(),
    "lo": "ມັງກອນ ກຸມພາ ມີນາ ເມສາ ພຶດສະພາ ມິຖຸນາ ກໍລະກົດ ສິງຫາ ກັນຍາ ຕຸລາ ພະຈິກ ທັນວາ".split(),
    "he": "ינואר פברואר מרץ אפריל מאי יוני יולי אוגוסט ספטמבר אוקטובר נובמבר דצמבר".split(),
    "km": "មករា កុម្ភៈ មីនា មេសា ឧសភា មិថុនា កក្កដា សីហា កញ្ញា តុលា វិច្ឆិកា ធ្នូ".split(),
}
_MONTHS_EN = "January February March April May June July August September October November December".split()
_MONTH_EN_RE = re.compile(rf"\d (?P<a>{'|'.join(_MONTHS_EN)})\b|\b(?P<b>{'|'.join(_MONTHS_EN)}) \d")
_MONTH_NUMBER_RE = re.compile(r"\b[Tt]háng (1[0-2]|0?[1-9])\b|(?<!\d)(1[0-2]|0?[1-9])月")


def _match_months(source: str, translated: str) -> str:
    """Sửa tên tháng bị nhầm trong bản dịch Thái, Lào, Khmer, Do Thái khi cả hai bên chỉ nói tới một tháng."""
    script = main_script(translated) or ""
    names = _MONTHS.get(script)
    # `tháng 3/2027` không có ngày, nhưng model viết "ngày 3 tháng 2027"
    if script in {"km", "lo"}:
        for month, year in re.findall(r"\b[Tt]háng (1[0-2]|0?[1-9])(?:/| năm )((?:19|20)\d\d)", source):
            name = names[int(month) - 1] if names else ""
            if script == "km":
                translated = re.sub(rf"ថ្ងៃទី\s*{month}\s*ខែ\s*(?:ឆ្នាំ\s*)?{year}", f"ខែ{name} ឆ្នាំ {year}", translated)
            else:
                translated = re.sub(rf"(?<!ເດືອນ )(?<![\d/]){month}\s*ປີ\s*{year}", f"ເດືອນ {name} ປີ {year}", translated)
    if script == "he" and not any(name in translated for name in names or ()):
        for month, year in re.findall(r"\b[Tt]háng (1[0-2]|0?[1-9])(?:/| năm )((?:19|20)\d\d)", source):
            # Model bỏ mất tháng: "từ đầu năm 2027"
            translated = re.sub(
                rf"מ(?:תחילת |חודש |שנת |-)?{year}|מ-{month}[/.]{year}", f"מ{names[int(month) - 1]} {year}", translated, count=1
            )
    if names is None:
        return translated
    wanted = {_MONTHS_EN.index(m["a"] or m["b"]) for m in _MONTH_EN_RE.finditer(source)}
    wanted |= {int(m.group(1) or m.group(2)) - 1 for m in _MONTH_NUMBER_RE.finditer(source)}
    found = {i for i, name in enumerate(names) if name in translated}
    if len(wanted) != 1 or len(found) != 1 or wanted == found:
        return translated
    return translated.replace(names[found.pop()], names[wanted.pop()])


def _match_clause_letters(source: str, translated: str) -> str:
    """Giữ ký hiệu khoản mục và mã số: `4.2(b)` không được thành `4.2(ب)`, `45-B` không thành `45-बी`."""
    for number, letter in re.findall(r"(\d)\(([A-Za-z])\)", source):
        translated = re.sub(rf"{number}\s?\([^\W\d_a-zA-Z]\)", f"{number}({letter})", translated, count=1)
    if main_script(translated) in COMPLEX_LANGS:
        for number, letter in re.findall(r"(?<![\w-])(\d+)-([A-Z])(?!\w)", source):
            code = rf"(?<!\d){number}-(?=[^\W\d_a-zA-Z])[^\s.,;:()]{{1,3}}(?![^\s.,;:()])"
            translated = re.sub(code, f"{number}-{letter}", translated)
    return translated


# Chữ Armenia, Bengal, Tamil, Telugu, Tạng, Miến Điện, Gruzia, Ethiopia...
_STRAY_SCRIPT_RE = re.compile(r"[\u0530-\u058F\u0980-\u0DFF\u0F00-\u10FF\u1200-\u137F]+")


def find_stray_scripts(source: str, translated: str) -> list[str]:
    """Chữ của một hệ chữ không liên quan mà model viết lẫn vào bản dịch."""
    return [run for run in dict.fromkeys(_STRAY_SCRIPT_RE.findall(translated)) if run not in source]


def _drop_glosses(source: str, translated: str) -> str:
    """Bỏ phần model chép kèm từ gốc trong ngoặc: `คะแนน (supplier scores)`."""
    known = _TAG_RE.sub("", source).replace("**", "").casefold()

    def _keep(match: re.Match[str]) -> str:
        words = match.group(1).casefold()
        added = words in known and f"({words})" not in known and match.start() > 0
        return "" if added else match.group()

    return _LATIN_GLOSS_RE.sub(_keep, translated)


# Dấu chấm đơn ở cuối, không tính chữ viết tắt như `v.v.` hay `Co.`
_ADDED_STOP_RE = re.compile(r"(?<![.\s])(?<!\.\w)(?<!\.\w\w)[.。।។]((?:</r\d+>)*)$")
_ABBREVIATION_RE = re.compile(r"(?:^|\W)(?:[^\W\d_]|co|ltd|inc|corp|etc|no|st|jr|sr|dr|mr|ms|vs|tp|usw|др|г|руб)\.$", re.I)
_TAG_RE = re.compile(r"</?r\d+>")


def _match_punctuation(source: str, translated: str) -> str:
    """Bỏ phần model tự thêm: dấu chấm hoặc "..." ở cuối, các phương án dịch khác, khoảng trắng trong ngoặc."""
    plain = _TAG_RE.sub("", source).strip()
    if source.isascii() or western_digits(source) == source:
        translated = western_digits(translated)
    script = main_script(translated)
    if script is not None:
        translated = translated.replace("。", ".")
    if any(SCRIPT_RES[lang].search(translated) for lang in COMPLEX_LANGS):
        translated = _drop_glosses(source, translated)
    if script in {"th", "lo", "km"}:
        translated = _match_years(source, translated)
    if script == "th":
        translated = re.sub(r"(?<=[\u0E00-\u0E7F])\.(?=\s|$|</r)", "", translated)  # tiếng Thái không có dấu chấm câu
        if main_script(source) != "th":
            translated = _THAI_POLITE_RE.sub("", translated)
    if script == "lo" and not SCRIPT_RES["th"].search(source):
        translated = lao_letters(translated)
    # Nguyên âm viết trên, dưới phụ âm (Thái, Hindi...) là dấu kết hợp nhưng vẫn là chữ
    if plain and (unicodedata.category(plain[-1])[0] in "LNM" or plain[-1] in ")）"):
        if len(plain) <= 40 and "\n" not in plain and "\n" in translated and "<r" not in translated:
            # Nhãn ngắn mà ra nhiều dòng là model liệt kê nhiều cách dịch
            translated = translated.split("\n", 1)[0].strip()
        if script in {"th", "lo", "km", "hi"} or not _ABBREVIATION_RE.search(_TAG_RE.sub("", translated)):
            translated = _ADDED_STOP_RE.sub(r"\1", translated)
    if not re.search(r"(?:\.{2,}|…|⋯)\W*(?:</r\d+>\W*)*$", source):
        translated = re.sub(r"(?<=[^\W_])\s*(?:\.{3,}|…)((?:</r\d+>)*)$", r"\1", translated)
    if not re.search(r"[(（]\s", source):
        translated = re.sub(r"(?<=\w)\([ \t]+(?=\w)", " (", translated)
        translated = re.sub(r"\([ \t]+(?=\w)", "(", translated)
    return translated


# Thứ hai đến chủ nhật trong các ngôn ngữ nguồn; cột `other` là chữ viết liền hoặc không phải chữ Latin
_WEEKDAYS = tuple(
    re.compile(
        rf"\b(?:{words})\b|{ja}曜|{ko}요일|(?:星期|礼拜|禮拜){zh}|[周週]{zh}(?!\w)|{other}", re.IGNORECASE
    )
    for words, ja, ko, zh, other in (
        (r"monday|montag|lundi|lunes|lunedì|segunda-feira|понедельник\w*|senin", "月", "월", "一",
         "วันจันทร์|ວັນຈັນ|ថ្ងៃច័?ន្ទ|सोमवार|يوم ال[اإ]ثنين|יום שני"),
        (r"tuesday|dienstag|mardi|martes|martedì|terça-feira|вторник\w*|selasa", "火", "화", "二",
         "วันอังคาร|ວັນອັງຄານ|ថ្ងៃអង្គារ|मंगलवार|يوم الثلاثاء|יום שלישי"),
        (r"wednesday|mittwoch|mercredi|miércoles|mercoledì|quarta-feira|rabu", "水", "수", "三",
         "วันพุธ|ວັນພຸດ|ថ្ងៃពុធ|बुधवार|يوم الأربعاء|יום רביעי"),
        (r"thursday|donnerstag|jeudi|jueves|giovedì|quinta-feira|четверг\w*|kamis", "木", "목", "四",
         "วันพฤหัส|ວັນພະຫັດ|ថ្ងៃព្រហស្បតិ៍|गुरुवार|बृहस्पतिवार|يوم الخميس|יום חמישי"),
        (r"friday|freitag|vendredi|viernes|venerdì|sexta-feira|пятниц\w*|jumat", "金", "금", "五",
         "วันศุกร์|ວັນສຸກ|ថ្ងៃសុក្រ|शुक्रवार|يوم الجمعة|יום שישי"),
        (r"saturday|samstag|sonnabend|samedi|sábado|sabato|суббот\w*|sabtu", "土", "토", "六",
         "วันเสาร์|ວັນເສົາ|ថ្ងៃសៅរ៍|शनिवार|يوم السبت|יום שבת"),
        (r"sunday|sonntag|dimanche|domingo|domenica|воскресень\w*|hari minggu", "日", "일", "[日天]",
         "วันอาทิตย์|ວັນອາທິດ|ថ្ងៃអាទិត្យ|रविवार|يوم الأحد|יום ראשון"),
    )
)
_WEEKDAYS_VI = ("Hai", "Ba", "Tư", "Năm", "Sáu", "Bảy")
# "thứ ba" còn nghĩa là "hạng ba", nên chỉ tính khi viết hoa hoặc đứng ngay trước ngày tháng
_WEEKDAY_VI_RE = re.compile(
    r"(?:\b[Tt]hứ (?:(?=Hai|Ba|Tư|Năm|Sáu|Bảy)|(?=\w+,? (?:ngày )?\d))|(?<=\b[Nn]gày )thứ )"
    r"(?P<day>[Hh]ai|[Bb]a|[Tt]ư|[Nn]ăm|[Ss]áu|[Bb]ảy)\b|\b[Cc]hủ [Nn]hật\b"
)


# Tên thứ đầy đủ của từng bộ chữ, từ thứ hai đến chủ nhật. Khmer hay bị model viết cụt thành `អង្គ`
_SCRIPT_WEEKDAYS = (
    ("วันจันทร์", "วันอังคาร", "วันพุธ", "วันพฤหัสบดี", "วันศุกร์", "วันเสาร์", "วันอาทิตย์"),
    ("ວັນຈັນ", "ວັນອັງຄານ", "ວັນພຸດ", "ວັນພະຫັດ", "ວັນສຸກ", "ວັນເສົາ", "ວັນອາທິດ"),
    ("ថ្ងៃចន្ទ", "ថ្ងៃអង្គារ", "ថ្ងៃពុធ", "ថ្ងៃព្រហស្បតិ៍", "ថ្ងៃសុក្រ", "ថ្ងៃសៅរ៍", "ថ្ងៃអាទិត្យ"),
    ("सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"),
    ("يوم الاثنين", "يوم الثلاثاء", "يوم الأربعاء", "يوم الخميس", "يوم الجمعة", "يوم السبت", "يوم الأحد"),
    ("יום שני", "יום שלישי", "יום רביעי", "יום חמישי", "יום שישי", "יום שבת", "יום ראשון"),
)
_SHORT_WEEKDAYS = {"วันพฤหัสบดี": "วันพฤหัส(?:บดี)?", "ថ្ងៃអង្គារ": "ថ្ងៃអង្គ(?:ារ)?(?![\u1780-\u17d3])"}
_SCRIPT_WEEKDAY_RES = tuple(
    re.compile("|".join(f"({_SHORT_WEEKDAYS.get(name, name)})" for name in names)) for names in _SCRIPT_WEEKDAYS
)
_ANY_WEEKDAY_VI_RE = re.compile(r"\bthứ (hai|ba|tư|năm|sáu|bảy)\b|\bchủ nhật\b", re.IGNORECASE)


_SHORT_DAY_RE = re.compile(
    r"\b(?:mon|tues?|wed|thur?s?|fri|sat|sun|t[2-7]|cn|thứ [2-7])\b|[(（][月火水木金土日一二三四五六][)）]", re.IGNORECASE
)
# "ngày thường" được viết thành "thứ hai đến thứ sáu", "cuối tuần" thành "thứ bảy, chủ nhật"
_DAY_GROUPS = ({0, 4}, {0, 1, 2, 3, 4}, {5, 6}, {0, 5}, {0, 6})


def has_added_weekday(source: str, translated: str) -> bool:
    """Bản dịch nêu một thứ trong tuần mà bản gốc không nói: `on weekdays` thành "thứ sáu và thứ bảy"."""

    def _days(text: str, vietnamese: re.Pattern[str]) -> set[int]:
        days = {i for i, name in enumerate(_WEEKDAYS) if name.search(text)}
        for match in vietnamese.finditer(text):
            word = match.group().split()[-1].capitalize()
            days.add(_WEEKDAYS_VI.index(word) if word in _WEEKDAYS_VI else 6)
        return days

    added = _days(translated, _WEEKDAY_VI_RE) - _days(source, _ANY_WEEKDAY_VI_RE)
    return bool(added) and added not in _DAY_GROUPS and not _SHORT_DAY_RE.search(source)


def _match_script_weekdays(source: str, translated: str) -> str:
    """Như `_match_weekdays`, cho bản dịch sang tiếng có bộ chữ riêng."""
    for names, pattern in zip(_SCRIPT_WEEKDAYS, _SCRIPT_WEEKDAY_RES, strict=True):
        found = [(m.lastindex - 1, m) for m in pattern.finditer(translated) if m.lastindex]
        if not found:
            continue
        wanted = Counter(i for i, name in enumerate(_WEEKDAYS) for _ in name.finditer(source))
        wanted.update(
            _WEEKDAYS_VI.index(m[1].capitalize()) if m[1] else 6 for m in _ANY_WEEKDAY_VI_RE.finditer(source)
        )
        have = Counter(day for day, _ in found)
        missing, extra = wanted - have, have - wanted
        if len(found) != wanted.total() or missing.total() > 1:
            return translated
        if missing:
            right, wrong = next(iter(missing)), next(iter(extra))
            if have[wrong] != 1:
                return translated
            found = [(right if day == wrong else day, m) for day, m in found]
        for day, m in reversed(found):
            if missing or len(m.group()) < len(names[day]):
                translated = translated[: m.start()] + names[day] + translated[m.end() :]
        return translated
    return translated


def _match_weekdays(source: str, translated: str) -> str:
    """Sửa thứ trong tuần bị dịch nhầm khi chỉ có đúng một thứ lệch so với bản gốc."""
    wanted = Counter(i for i, name in enumerate(_WEEKDAYS) for _ in name.finditer(source))
    if not wanted:
        return translated
    if wanted[0] and not re.search(r"\b[Tt]hứ [Hh]ai\b", translated):
        # `星期一` có chữ "nhất"
        translated = re.sub(r"\b(?:ngày )?thứ nhất\b", "thứ Hai", translated, count=1)
    found = [
        (_WEEKDAYS_VI.index(m["day"].capitalize()) if m["day"] else 6, m)
        for m in _WEEKDAY_VI_RE.finditer(translated)
    ]
    have = Counter(day for day, _ in found)
    missing, extra = wanted - have, have - wanted
    if len(found) != wanted.total() or missing.total() != 1:
        return translated
    right, wrong = next(iter(missing)), next(iter(extra))
    if have[wrong] != 1:
        return translated
    match = next(m for day, m in found if day == wrong)
    name = "chủ nhật" if right == 6 else f"thứ {_WEEKDAYS_VI[right]}"
    if match.group()[0].isupper():
        name = name[0].upper() + name[1:]
    return translated[: match.start()] + name + translated[match.end() :]


def _scrub_protected_and_allowed(text: str, allowed_terms: Iterable[str]) -> str:
    scrubbed = _CODE_AND_URL_RE.sub(" ", text)
    # Tên riêng cố ý giữ chữ gốc vì không biết cách đọc
    scrubbed = _KEPT_NAME_RE.sub(" ", scrubbed)
    for term in sorted(
        {t.strip() for t in allowed_terms if t and t.strip()}, key=len, reverse=True
    ):
        scrubbed = scrubbed.replace(term, " ")
    return scrubbed


def find_leaked_cjk_segments(
    translated_text: str,
    *,
    allowed_terms: Iterable[str] = (),
) -> list[str]:
    """Trả về các cụm CJK còn sót trong bản dịch chữ Latin, không trùng nhau."""
    if not translated_text:
        return []
    scrubbed = _scrub_protected_and_allowed(translated_text, allowed_terms)
    leaks: list[str] = []
    seen: set[str] = set()
    for match in _CJK_LEAK_RE.finditer(scrubbed):
        segment = match.group(0)
        if segment not in seen:
            seen.add(segment)
            leaks.append(segment)
    return leaks


def find_leaked_vietnamese_words(
    translated_text: str,
    *,
    allowed_terms: Iterable[str] = (),
) -> list[str]:
    """Trả về các từ có dấu tiếng Việt còn sót trong bản dịch sang ngôn ngữ khác, không trùng nhau."""
    if not translated_text:
        return []
    scrubbed = _scrub_protected_and_allowed(translated_text, allowed_terms)
    leaks: list[str] = []
    seen: set[str] = set()
    for match in _VI_WORD_LEAK_RE.finditer(scrubbed):
        word = match.group(0)
        if word not in seen:
            seen.add(word)
            leaks.append(word)
    return leaks


def _foreign_words(text: str, target_lang: str, source_text: str) -> list[str]:
    """Từ của tiếng khác mà model viết lẫn vào bản dịch Lào, Khmer, Hindi...; bản gốc có sẵn thì bỏ qua."""
    if target_lang not in COMPLEX_LANGS:
        return []
    words: list[str] = []
    for lang in sorted(set(SCRIPT_RES) - {target_lang}):
        words += re.findall(f"(?:{SCRIPT_RES[lang].pattern})+", text)
    words += _STRAY_SCRIPT_RE.findall(text)
    # Từ Latin thường không có trong bản gốc, như `pertemuan` của tiếng Indonesia
    known = source_text.casefold()
    if known:
        latin = re.findall(r"(?<![A-Za-z0-9@./_-])[a-z]{4,}(?![A-Za-z0-9@./_-])", text)
        words += [word for word in latin if word not in known]
    # Các từ tiếng Việt đứng liền nhau được dịch chung thành một cụm
    vietnamese = _VI_WORD_LEAK_RE.pattern
    words += [m.group() for m in re.finditer(rf"(?:{vietnamese})(?:\s+(?:{vietnamese}))*", text)]
    return [word for word in dict.fromkeys(words) if word not in source_text]


def find_leaked_source_segments(
    translated_text: str,
    *,
    source_lang: str,
    target_lang: str,
    allowed_terms: Iterable[str] = (),
    source_text: str = "",
) -> list[str]:
    """Kiểm tra chữ gốc còn sót theo ngôn ngữ đích.

    - Dịch sang tiếng không dùng chữ Hán, Nhật, Hàn -> tìm cụm CJK còn sót.
    - Dịch từ `vi` sang ngôn ngữ khác -> tìm từ tiếng Việt còn sót.
    - Dịch sang tiếng Lào, Khmer, Hindi... -> tìm từ của thứ tiếng khác model viết lẫn vào.
    """
    if not translated_text or source_lang == target_lang:
        return []
    leaks: list[str] = []
    if target_lang not in CJK_LANGS:
        leaks.extend(find_leaked_cjk_segments(translated_text, allowed_terms=allowed_terms))
    if source_lang == "vi" and target_lang != "vi":
        for word in find_leaked_vietnamese_words(
            translated_text, allowed_terms=allowed_terms
        ):
            if word not in leaks:
                leaks.append(word)
    scrubbed = _scrub_protected_and_allowed(translated_text, allowed_terms)
    leaks.extend(w for w in _foreign_words(scrubbed, target_lang, source_text) if w not in leaks)
    return leaks


def build_leak_retry_note(leaked_segments: list[str], *, target_lang: str = "vi") -> str:
    """Viết lời dặn sửa đúng các từ gốc còn sót."""
    from app.prompts.translation_prompt import LANG_LABELS

    target_label = LANG_LABELS.get(target_lang, target_lang)
    joined = ", ".join(f'"{seg}"' for seg in leaked_segments[:8])
    return (
        f"Câu trong thẻ <source_text> bị sót các từ ngôn ngữ nguồn chưa dịch: {joined}. "
        f"Hãy CHỈ thay thế/dịch các cụm bị sót đó sang {target_label} tự nhiên cho mượt câu, "
        f"giữ nguyên phần đã dịch đúng và định dạng. TUYỆT ĐỐI không để sót từ ngôn ngữ gốc."
    )


# Các từ hiếm khi có trong tên riêng, nên tiêu đề viết hoa từng chữ mà chứa chúng là câu cần dịch
_TITLE_SENTENCE_RE = re.compile(
    r"\b(?:is|are|be|can|do|does|you|your|we|our|it|how|what|why|when|with|without|from|using|via|"
    r"towards?|need|to)\b",
    re.IGNORECASE,
)


def find_untranslated_lines(
    source_text: str, translated_text: str, *, allowed_terms: Iterable[str] = ()
) -> list[str]:
    """Trả về các dòng văn thường của bản gốc xuất hiện y nguyên trong bản dịch."""
    terms = list(allowed_terms)
    output_lines = {" ".join(ln.split()) for ln in translated_text.splitlines()}
    source_prose = re.sub(r"```[\s\S]*?```", " ", source_text)
    unchanged: list[str] = []
    for raw_line in source_prose.splitlines():
        line = " ".join(raw_line.split())
        if not line or line not in output_lines:
            continue
        scrubbed = _scrub_protected_and_allowed(line, terms)
        # Từ viết thường giúp phân biệt câu văn với tên riêng, tựa đề và danh sách sản phẩm.
        is_title = len(scrubbed.split()) >= 4 and _TITLE_SENTENCE_RE.search(scrubbed)
        if is_title or len(re.findall(r"\b[^\W\d_A-Z][^\W\d_]+\b", scrubbed)) >= 4:
            unchanged.append(line)
    return unchanged


def looks_truncated(source_text: str, translated_text: str, *, target_lang: str) -> bool:
    """Phát hiện bản dịch quá ngắn, không thể chứa đủ nội dung gốc (chữ CJK ngắn hơn nhiều nên không xét)."""
    source_len = len(source_text.strip())
    if target_lang in CJK_LANGS or source_len < 120:
        return False
    return len(translated_text.strip()) < source_len * 0.4


_VARIABLE_RE = re.compile(r"\{\{[^{}]+\}\}")
_LATEX_RE = re.compile(r"\$[^$\n]*[\\_^][^$\n]*\$|\\(?:tau|in|theta|alpha|beta|hat|frac|text)\b")


def has_broken_formulas(source_text: str, translated_text: str) -> bool:
    """True khi mã `{{...}}` bị mất hoặc lặp lại, hoặc model tự bịa ra LaTeX."""
    if sorted(_VARIABLE_RE.findall(source_text)) != sorted(_VARIABLE_RE.findall(translated_text)):
        return True
    return bool(_LATEX_RE.search(translated_text)) and not _LATEX_RE.search(source_text)


def build_fidelity_retry_note(
    target_lang: str, lost_numbers: Iterable[str] = (), untranslated: Iterable[str] = ()
) -> str:
    from app.prompts.translation_prompt import LANG_LABELS

    label = LANG_LABELS.get(target_lang, target_lang)
    numbers = ", ".join(lost_numbers)
    number_note = f" Các con số sau phải xuất hiện chính xác: {numbers}." if numbers else ""
    lines = "; ".join(f'"{line[:200]}"' for line in untranslated)
    line_note = (
        f" Các dòng sau bị để nguyên, PHẢI dịch nghĩa sang {label}, kể cả khi đó là tiêu đề nổi tiếng: {lines}."
        if lines
        else ""
    )
    return (
        "Bản dịch trước bị thiếu nội dung hoặc còn câu chưa dịch. "
        f"Hãy dịch lại ĐẦY ĐỦ từng câu, từng dòng sang {label}, không lược bỏ, không tóm tắt."
        + number_note
        + line_note
    )


def replace_leaked_segment_cleanly(
    text: str, leaked: str, replacement: str, *, target_lang: str = "vi"
) -> str:
    """Thay cụm chữ còn sót trong câu đã dịch, chỉnh lại khoảng trắng và chữ hoa."""
    clean_repl = replacement.strip().strip("\"'.,;:。、")
    if not clean_repl:
        return text

    is_cjk_target = target_lang in {"ja", "zh-CN", "zh-TW"}

    def _repl(match: re.Match[str]) -> str:
        before = match.group(1) or ""
        after = match.group(2) or ""
        repl_val = clean_repl
        if (
            not is_cjk_target
            and before
            and before not in ".!?\n"
            and len(repl_val) > 1
            and repl_val[0].isupper()
            and repl_val[1].islower()
        ):
            repl_val = repl_val[0].lower() + repl_val[1:]
        left_space = "" if is_cjk_target else (" " if before and before.isalnum() else "")
        right_space = "" if is_cjk_target else (" " if after and after.isalnum() else "")
        return f"{before}{left_space}{repl_val}{right_space}{after}"

    pattern = re.compile(rf"(.?){re.escape(leaked)}(.?)")
    return pattern.sub(_repl, text)


def find_sentences_with_leaks(
    translated_text: str,
    *,
    source_lang: str,
    target_lang: str,
    allowed_terms: Iterable[str] = (),
    source_text: str = "",
) -> list[tuple[str, list[str]]]:
    """Trả về `(câu, các_cụm_còn_sót)` cho mỗi câu còn chữ gốc."""
    raw_sentences = re.split(r"(?<=[.!?。！？\n])\s+|(?<=[。！？])(?=\S)", translated_text)
    results: list[tuple[str, list[str]]] = []
    seen: set[str] = set()
    for sent in raw_sentences:
        cleaned_sent = sent.strip()
        if not cleaned_sent or cleaned_sent in seen:
            continue
        leaks = find_leaked_source_segments(
            cleaned_sent,
            source_lang=source_lang,
            target_lang=target_lang,
            allowed_terms=allowed_terms,
            source_text=source_text,
        )
        if leaks:
            seen.add(cleaned_sent)
            results.append((cleaned_sent, leaks))
    return results


def check_format_integrity(source_text: str, translated_text: str) -> list[str]:
    """Kiểm tra khối code, biến mẫu, URL và thẻ HTML còn nguyên sau khi dịch."""
    warnings: list[str] = []
    source_fragments = extract_protected_fragments(source_text)
    if not source_fragments:
        return warnings

    seen: set[str] = set()
    for fragment in source_fragments:
        if fragment in seen:
            continue
        seen.add(fragment)
        if fragment not in translated_text:
            label = fragment if len(fragment) <= 40 else f"{fragment[:37]}..."
            warnings.append(f"missing_preserved_fragment:{label}")
    return warnings
