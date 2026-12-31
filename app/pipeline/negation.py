"""Phát hiện câu cấm bị dịch ngược nghĩa sang tiếng Việt.

Model nhỏ hay lỗi ở câu pháp lý: `darf weder ... noch` thành "có quyền", hoặc vế thứ hai của
"không được A cũng không được B" thành "phải B". Chỉ báo khi dấu hiệu rõ ràng.
"""

from __future__ import annotations

import re

from app.pipeline.chunker import split_sentences

# Ý cấm trong bản gốc
_PROHIBITED = {
    "en": r"\b(?:must|shall|may|can|should) ?not\b|\b(?:mustn|can|shouldn)['’]t\b|\bdo not\b|\bdon['’]t\b"
          r"|\bnot (?:be )?(?:allowed|permitted|entitled)\b|\bprohibited\b|\bforbidden\b",
    "zh": r"不得|不可以?|不能|不准|不許|不许|禁止|严禁|嚴禁|请勿|請勿|切勿|无权|無權",
    "ja": r"てはならな?[いず]|てはいけな[いく]|ではならな?[いず]|ことはできな[いく]|禁止|禁じ|ないでください",
    "ko": r"수 없|서는 안|면 안|금지|마십시오|마세요|아니 ?된다|안 ?된다",
    "fr": r"\bne (?:peu\w+|doi\w+|pourr\w+|devr\w+)\b[^.;]*?\b(?:pas|ni|aucune?|jamais)\b|\binterdit\w*|\bil est défendu\b",
    "de": r"\b(?:darf|dürfen|kann|können)\b[^.;]*?\b(?:nicht|kein\w*|weder)\b|\bverboten\b|\buntersagt\b"
          r"|\bnicht (?:gestattet|zulässig|erlaubt|berechtigt)\b",
    "es": r"\bno (?:podrán?|puede\w*|deberán?|debe\w*|se permite)\b|\bprohib\w+",
    "pt": r"\bnão (?:poder\w+|pode\w*|dever\w+|deve\w*|é permitido)\b|\bproibi\w+|\bvedad\w+",
    "it": r"\bnon (?:può|possono|potr\w+|deve|devono|dovr\w+|è consentito)\b|\bvietat\w+|\bproibit\w+",
    "ru": r"\bне (?:вправе|долж\w+|допускается|разрешается|мо[жг]\w+|име\w+ права)|\bнельзя\b|\bзапрещ\w+",
    "id": r"\b(?:tidak (?:boleh|dapat|diperbolehkan|berhak)|dilarang|jangan)\b",
    "th": r"ห้าม|ต้องไม่|ไม่สามารถ|ไม่ได้รับอนุญาต|ไม่มีสิทธิ",
    "lo": r"ຫ້າມ|ຕ້ອງບໍ່|ບໍ່ສາມາດ|ບໍ່ອະນຸຍາດ|ບໍ່ມີສິດ",
    "km": r"មិនត្រូវ|ហាម|មិនអាច|មិនអនុញ្ញាត|គ្មានសិទ្ធិ",
    "hi": r"नहीं (?:कर|दे|हटा|कि)\S*(?: सक\S*)?|वर्जित|निषिद्ध|अनुमति नहीं",
    "ar": r"لا يجوز|لا يحق|لا يمكن|يُ?حظر|يُ?منع|ممنوع",
    "he": r"אסור|אינו רשאי|אינם רשאים|לא רשאי|לא יכול|אין ל",
}  # fmt: skip
# Bản gốc còn có ý bắt buộc hoặc cho phép thì "phải", "có quyền" trong bản dịch là bình thường
_ALLOWED_OR_REQUIRED = {
    "en": r"\b(?:must|shall|should|may|has to|have to|ha(?:s|ve) the right|required?|requires|entitled|allowed|permitted|obliged|needs? to)\b",
    "zh": r"必须|必須|应|應|须|須|需|有权|有權|可以?|义务|義務|要",
    "ja": r"なければなら|べき|必要|義務|できる|てもよい|ものとする|こと",
    "ko": r"해야|하여야|어야|아야|필요|의무|수 있|권리",
    "fr": r"\b(?:doi\w+|devr\w+|faut|tenue?s?|oblig\w+|peu\w+|pourr\w+|droit)\b",
    "de": r"\b(?:muss|müssen|soll\w*|verpflichtet|darf|dürfen|berechtigt|Recht|kann|können|hat|haben|ist|sind)\b",
    "es": r"\b(?:deb\w+|tien\w+ que|obliga\w+|pued\w+|podr\w+|derecho)\b",
    "pt": r"\b(?:dev\w+|tem que|tem de|obriga\w+|pod\w+|direito)\b",
    "it": r"\b(?:dev\w+|dovr\w+|obbliga\w+|può|possono|potr\w+|diritto|tenut\w)\b",
    "ru": r"долж|обязан|необходимо|следует|нужно|вправе|может|могут|имеет право|разреш",
    "id": r"\b(?:harus|wajib|perlu|boleh|dapat|berhak)\b",
    "th": r"ต้อง|จำเป็น|ควร|สามารถ|มีสิทธิ|ได้รับอนุญาต",
    "lo": r"ຕ້ອງ|ຄວນ|ສາມາດ|ມີສິດ",
    "km": r"ត្រូវ|គួរ|អាច|មានសិទ្ធិ",
    "hi": r"चाहिए|होगा|होगी|अनिवार्य|ज़रूरी|सकता|सकते|अधिकार",
    "ar": r"يجب|يلزم|ينبغي|يجوز|يحق|يمكن|على ال",
    "he": r"חייב|יש ל|צריך|רשאי|מותר|זכאי|יכול",
}  # fmt: skip
_CONDITION_VI_RE = re.compile(r"\b(?:nếu|trừ khi|trừ phi)\b[^,;]*[,;]", re.I)
_NEGATIVE_VI_RE = re.compile(r"\b(?:không|chưa|chẳng|chớ|đừng|cấm|tránh|miễn|chỉ|vô|bất|tối đa|ngừng|cứ)\b", re.I)
_REQUIRED_VI_RE = re.compile(
    r"(?<!không )(?<!chưa )(?<!bên )(?<!chẳng )\bphải (?!không\b|là\b|chịu\b|trái\b)"
    r"|(?<!không )(?<!không có )(?<!chưa )(?<!chỉ )\b(?:có quyền|được quyền|được phép)\b(?! không)",
    re.I,
)


def _is_reversed(source: str, translated: str, lang: str) -> bool:
    prohibited = re.compile(_PROHIBITED[lang], re.I)
    if not prohibited.search(source):
        return False
    main = _CONDITION_VI_RE.sub(" ", translated)
    if not _NEGATIVE_VI_RE.search(main):
        return True
    others = re.search(_ALLOWED_OR_REQUIRED[lang], prohibited.sub(" ", source), re.I)
    return others is None and _REQUIRED_VI_RE.search(main) is not None


def has_reversed_prohibition(source: str, translated: str, *, source_lang: str, target_lang: str) -> bool:
    """True nếu một câu cấm của `source` thành cho phép hoặc bắt buộc trong bản dịch tiếng Việt."""
    lang = source_lang.split("-")[0]
    if target_lang != "vi" or lang not in _PROHIBITED or not translated.strip():
        return False
    before, after = split_sentences(source), split_sentences(translated)
    if len(before) != len(after):
        before, after = [source], [translated]
    return any(_is_reversed(a, b, lang) for a, b in zip(before, after))
