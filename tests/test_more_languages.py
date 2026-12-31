"""Tiếng Pháp, Đức, Tây Ban Nha, Bồ Đào Nha, Ý, Nga và Indonesia: nhận diện, prompt, font và nhãn mật."""

import asyncio
import io
import re
from pathlib import Path
from typing import get_args

import docx
import pymupdf
import pytest
from docx.oxml.ns import qn

from app.documents.batch_translator import BatchTranslationStats
from app.documents.docx_paragraph import read_paragraph, write_paragraph
from app.documents.docx_translator import translate_docx_bytes
from app.documents.inline_tags import BOLD_TAG_BASE, bold_phrases, from_quotes, mark_phrases, to_quotes
from app.documents.options import TranslationOptions
from app.documents.page_reflow import TextBox, plan_page
from app.documents.pdf_lines import _join_rtl_rows
from app.documents.pdf_translator import translate_pdf_bytes
from app.documents.word_breaks import BREAK, mark_breaks
from app.models.schemas import TargetLang
from app.pipeline.lang_detect import (
    detect_actual_language,
    is_already_in_target,
    resolve_segment_language,
    resolve_source_language,
)
from app.pipeline.postprocess import clean_translation_output, find_leaked_source_segments
from app.pipeline.scripts import lao_letters
from app.prompts.translation_prompt import (
    LANG_LABELS,
    SCRIPT_PURITY_RULES,
    TARGET_LANG_RULES,
    TRANSLATEGEMMA_LANG_SPECS,
    build_system_prompt,
)
from app.routing.pii_guard import PIIGuard

SENTENCES = {
    "fr": [
        "Le contrat est renouvelé automatiquement pour un an, sauf si l’une des parties le résilie par écrit au moins trois mois avant son terme.",
        "Le contrôle doit être effectué avant chaque utilisation de la grue.",
        "Même les hôtels du côté de la forêt sont fermés.",
        "Bonjour, je voudrais réserver une table pour deux personnes.",
        "Merci beaucoup pour votre aide",
        "La réunion est reportée à lundi.",
    ],
    "de": [
        "Der Vertrag verlängert sich automatisch um ein Jahr, sofern er nicht spätestens drei Monate vor Ablauf schriftlich gekündigt wird.",
        "Der Kran muss vor jeder Schicht überprüft werden.",
        "Die Rechnung ist innerhalb von 30 Tagen zu bezahlen.",
        "Guten Morgen, wie geht es Ihnen?",
        "Das Lager war im März geschlossen.",
    ],
    "es": [
        "El contrato se renueva automáticamente por un año, salvo que una de las partes lo rescinda por escrito al menos tres meses antes de su vencimiento.",
        "La grúa debe inspeccionarse antes de cada turno.",
        "¿Dónde está la oficina del director?",
        "El pago debe realizarse en un plazo de 30 días.",
        "Muchas gracias por su ayuda",
    ],
    "pt": [
        "O contrato é renovado automaticamente por um ano, salvo se uma das partes o rescindir por escrito pelo menos três meses antes do vencimento.",
        "O guindaste deve ser inspecionado antes de cada turno.",
        "Você não pode entrar sem autorização.",
        "O pagamento deve ser feito em até 30 dias.",
        "Três avós têm você como médico.",
    ],
    "it": [
        "Il contratto si rinnova automaticamente per un anno, salvo disdetta scritta di una delle parti almeno tre mesi prima della scadenza.",
        "La gru deve essere controllata prima di ogni turno.",
        "Il pagamento deve essere effettuato entro 30 giorni.",
        "Buongiorno, vorrei prenotare un tavolo per due persone.",
        "Il magazzino è rimasto chiuso nel mese di marzo.",
    ],
    "ru": [
        "Договор автоматически продлевается на один год, если ни одна из сторон не расторгнет его в письменной форме не позднее чем за три месяца до окончания срока.","Кран необходимо проверять перед каждой сменой.", "Спасибо", "Откройте файл Microsoft Word на компьютере."],
    "id": [
        "Kontrak ini diperpanjang secara otomatis selama satu tahun, kecuali salah satu pihak mengakhirinya secara tertulis paling lambat tiga bulan sebelum berakhir.",
        "Derek harus diperiksa sebelum setiap giliran kerja.",
        "Pembayaran harus dilakukan dalam 30 hari.",
        "Terima kasih atas bantuan Anda",
    ],
    "en": [
        "The crane must be inspected before every shift.",
        "Please visit Los Angeles and Rio de Janeiro in March.",
        "Total amount", "Leonardo da Vinci", "Click Save", "Hello team, see the file.",
        "The restaurant La Table de Pierre is closed.",
        "Quarterly revenue report",
    ],
    "vi": [
        "Cần kiểm tra cần cẩu trước mỗi ca làm việc.", "Xin chào các bạn", "Tôi không nói",
        "Con em không la to", "Cho tôi xem báo cáo", "Cảm ơn",
        "Hôm nay trời không mưa", "Nhà hàng Le Petit de la Gare rất ngon",
    ],
}  # fmt: skip


@pytest.mark.parametrize("lang, text", [(lang, t) for lang, texts in SENTENCES.items() for t in texts])
def test_language_is_recognised(lang, text) -> None:
    assert detect_actual_language(text) == lang


def test_short_heading_follows_its_document() -> None:
    assert resolve_segment_language("Änderungen in Kapitel", "de") == "de"
    assert resolve_segment_language("Données techniques", "fr") == "fr"
    assert resolve_segment_language("Please open the door", "fr") == "en"
    assert resolve_segment_language("Quarterly report", "en") == "en"
    assert resolve_segment_language("Anh là ai", "vi") == "vi"


def test_wrong_choice_is_corrected() -> None:
    text = "Der Kran muss vor jeder Schicht überprüft werden."
    assert resolve_source_language(text, "fr") == ("de", "de", True)
    assert resolve_source_language(text, "de") == ("de", "de", False)


def test_text_already_in_the_target_language() -> None:
    assert is_already_in_target(SENTENCES["fr"][0], "fr")
    assert not is_already_in_target(SENTENCES["es"][0], "pt")


def test_every_language_is_complete() -> None:
    page = Path("app/static/index.html").read_text(encoding="utf8")
    script = Path("app/static/app.js").read_text(encoding="utf8")
    for lang in get_args(TargetLang):
        assert lang in LANG_LABELS and lang in TRANSLATEGEMMA_LANG_SPECS
        assert lang == "vi" or lang in TARGET_LANG_RULES
        assert page.count(f'<option value="{lang}"') == 2
        assert re.search(rf'^\s+"?{lang}"?: "', script, re.M)
        assert LANG_LABELS[lang] in build_system_prompt(source_lang="en", target_lang=lang)
    assert set(SCRIPT_PURITY_RULES) <= set(get_args(TargetLang))


@pytest.mark.parametrize("lang", ["fr", "ru", "id"])
def test_leaked_source_text_is_found(lang) -> None:
    assert find_leaked_source_segments("Total 会议 2027", source_lang="zh-CN", target_lang=lang) == ["会议"]
    assert find_leaked_source_segments("Total được 2027", source_lang="vi", target_lang=lang) == ["được"]


def test_preamble_is_removed_but_real_text_stays() -> None:
    assert clean_translation_output("Voici la traduction : Bonjour", source_text="Hello") == "Bonjour"
    assert clean_translation_output("Übersetzung: Hallo", source_text="Hello") == "Hallo"
    assert clean_translation_output("Traduction du contrat", source_text="Contract") == "Traduction du contrat"


@pytest.mark.parametrize("source, answer, wanted", [
    ("Equipment", "Équipement.", "Équipement"),
    ("<r0>Equipment</r0>", "<r0>Équipement.</r0>", "<r0>Équipement</r0>"),
    ("設備", "Thiết bị.", "Thiết bị"),
    ("Vehicle workshop", "Автосервис.\nМастерская.\nАвтомастерская.", "Автосервис"),
    ("The door is open.", "La porte est ouverte.", "La porte est ouverte."),
    ("Pumps, valves and so on", "Bơm, van, v.v.", "Bơm, van, v.v."),
    ("Nakheel company", "Nakheel Co.", "Nakheel Co."),
    ("Loading", "Đang tải...", "Đang tải"),
    ("One line\nTwo lines", "Một dòng\nHai dòng", "Một dòng\nHai dòng"),
])  # fmt: skip
def test_what_the_model_added_to_a_label_is_removed(source, answer, wanted) -> None:
    assert clean_translation_output(answer, source_text=source) == wanted


@pytest.mark.parametrize("words", [
    "40 mètres carrés", "40 Quadratmeter", "40 metros cuadrados", "40 metros quadrados",
    "40 metri quadrati", "40 квадратных метров", "40 meter persegi",
])  # fmt: skip
def test_unit_in_words_is_not_repeated(words) -> None:
    paragraph = docx.Document().add_paragraph("The area is 40 m")
    paragraph.add_run("2").font.superscript = True
    write_paragraph(read_paragraph(paragraph), words)
    assert paragraph.text == words


@pytest.mark.parametrize("text", [
    "Document strictement confidentiel", "Streng vertraulich", "Estrictamente confidencial",
    "Documento estritamente confidencial", "Strettamente riservato", "Строго конфиденциально",
    "Dokumen ini sangat rahasia",
])  # fmt: skip
def test_confidential_marks_stay_inside(text) -> None:
    assert PIIGuard().scan(text).pii_types == ("confidential_marker",)


@pytest.mark.parametrize("lang, text", [
    ("fr", "Cœur, garçon, où, naïf, Élève à l’hôtel « Été »"), ("de", "Größe, Übung, Äpfel, Öl, Fuß"),
    ("es", "¿Cuándo? ¡Mañana! El niño pingüino"), ("pt", "Não há solução, três irmãos"),
    ("it", "È così, perché però più"), ("ru", "Объём, подъезд, щётка, эхо, Ёлка, юг"), ("id", "Kesehatan dan keselamatan"),
])  # fmt: skip
@pytest.mark.parametrize("font", ["helv", "tiro", "cour"])
def test_pdf_keeps_every_letter(lang, text, font) -> None:
    doc = pymupdf.open()
    doc.new_page(width=500, height=300).insert_text((40, 60), "The safety rules of the harbour", fontname=font)

    class _Fake:
        async def translate_segments(self, segments, **_):
            return [text for _ in segments], None

    out = asyncio.run(
        translate_pdf_bytes(
            doc.tobytes(), batch_translator=_Fake(), options=TranslationOptions(target_lang=lang)
        )
    )[0]
    page = pymupdf.open(stream=out)[0]
    assert " ".join(page.get_text().split()) == text
    # Một họ font cho mọi chữ: chữ lấy từ font khác nhìn sẽ lệch
    assert len(page.get_fonts(full=True)) == 1


# Thái, Lào, Khmer, Hindi, Ả Rập, Do Thái
SCRIPT_SENTENCES = {
    "th": "ต้องตรวจสอบเครนก่อนเริ่มงานทุกกะ",
    "lo": "ຕ້ອງກວດສອບລົດເຄນກ່ອນເລີ່ມວຽກທຸກກະ",
    "km": "ត្រូវពិនិត្យស្ទូចមុនពេលចាប់ផ្តើមវេនការងារនីមួយៗ",
    "hi": "प्रत्येक पाली से पहले क्रेन की जाँच करनी होगी",
    "ar": "يجب فحص الرافعة قبل بداية كل نوبة عمل",
    "he": "יש לבדוק את העגורן לפני תחילת כל משמרת",
}


def _translate_page(doc, answer, lang):
    """Dịch PDF với `answer(câu gốc)`; trả về trang đầu của kết quả."""

    class _Fake:
        async def translate_segments(self, segments, **_):
            return [answer(segment) for segment in segments], None

    options = TranslationOptions(target_lang=lang)
    out = asyncio.run(translate_pdf_bytes(doc.tobytes(), batch_translator=_Fake(), options=options))[0]
    return pymupdf.open(stream=out)[0]


def _ink(page, inside) -> pymupdf.Rect:
    """Khung bao phần mực thật sự nhìn thấy trong vùng `inside`."""
    pixels = page.get_pixmap(clip=inside, dpi=144, colorspace=pymupdf.csGRAY)
    rows = [pixels.samples[y * pixels.stride : y * pixels.stride + pixels.width] for y in range(pixels.height)]
    ys = [y for y, row in enumerate(rows) if min(row) < 128]
    xs = [x for x in range(pixels.width) if any(rows[y][x] < 128 for y in ys)]
    assert ys and xs
    return pymupdf.Rect(
        inside.x0 + xs[0] / 2, inside.y0 + ys[0] / 2, inside.x0 + xs[-1] / 2, inside.y0 + ys[-1] / 2
    )


@pytest.mark.parametrize("lang", SCRIPT_SENTENCES)
def test_script_language_is_recognised(lang) -> None:
    assert detect_actual_language(SCRIPT_SENTENCES[lang]) == lang
    assert is_already_in_target(SCRIPT_SENTENCES[lang], lang)


@pytest.mark.parametrize("lang", ["th", "lo", "km"])
def test_break_marks_do_not_change_the_words(lang) -> None:
    text = SCRIPT_SENTENCES[lang]
    marked = mark_breaks(text, lang)
    assert marked.count(BREAK) >= 3
    assert marked.replace(BREAK, "") == text
    assert mark_breaks("Excel 2027", lang) == "Excel 2027"


@pytest.mark.parametrize("lang", SCRIPT_SENTENCES)
def test_pdf_line_stays_in_place_and_on_the_page(lang) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=500, height=300)
    page.insert_text((40, 60), "The crane must be checked before every shift of the day starts", fontsize=11)
    page.insert_text((40, 160), "The second paragraph is found quite far below the first one", fontsize=11)
    out = _translate_page(doc, lambda _: SCRIPT_SENTENCES[lang], lang)
    assert out.rect == page.rect
    first, second = (_ink(out, pymupdf.Rect(0, y, 500, y + 90)) for y in (20, 120))
    assert 40 <= first.y0 and first.y1 <= 85 and 140 <= second.y0 and second.y1 <= 185
    assert first.x0 >= 38 and first.x1 <= 462


@pytest.mark.parametrize("lang, side", [("ar", "right"), ("he", "right"), ("th", "left"), ("hi", "left")])
def test_paragraph_starts_on_the_side_its_language_reads_from(lang, side) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=500, height=300)
    for n in range(4):
        page.insert_text((40, 60 + 14 * n), "The crane must be checked before every shift of the day by its driver", fontsize=11)
    ink = _ink(_translate_page(doc, lambda _: SCRIPT_SENTENCES[lang], lang), pymupdf.Rect(0, 30, 500, 200))
    assert (ink.x0 < 60) == (side == "left")
    assert (ink.x1 > 330) == (side == "right")


def test_label_does_not_run_over_the_picture_beside_it() -> None:
    drawn = pymupdf.open().new_page(width=100, height=40)
    drawn.draw_rect(drawn.rect, color=None, fill=(0.3, 0.6, 0.9))
    doc = pymupdf.open()
    page = doc.new_page(width=500, height=300)
    page.insert_text((40, 120), "Picture here:", fontsize=11)
    page.insert_image((112, 90, 212, 130), stream=drawn.get_pixmap(dpi=150).tobytes("png"))
    page.insert_text((40, 220), "The crane must be checked before every shift of the day", fontsize=11)
    out = _translate_page(doc, lambda _: "Hình ảnh minh họa bản vẽ thiết kế", "vi")
    words = [w for w in out.get_text("words") if w[3] < 170]
    assert words and all(w[2] <= 113 for w in words)


def test_rule_is_not_printed_twice_when_the_page_grows() -> None:
    """Khung của nét kẻ trong PDF không gồm độ dày của nét."""
    page = pymupdf.open().new_page(width=400, height=300)
    page.draw_line((30, 63), (370, 63), width=2.0)
    page.insert_text((40, 58), "Label", fontsize=10)
    plan = plan_page(page, [TextBox(pymupdf.Rect(40, 48, 100, 66), 60.0)], [], [])
    assert plan.inserts and all(at < 62 for at, _ in plan.inserts)


def _word_paragraph(lang, answer):
    doc = docx.Document()
    paragraph = doc.add_paragraph("The crane must be ")
    paragraph.add_run("checked").bold = True
    data = io.BytesIO()
    doc.save(data)

    class _Fake:
        async def translate_segments(self, segments, **_):
            return [answer for _ in segments], BatchTranslationStats("en", "en", False, lang, "public", False)

    out = asyncio.run(translate_docx_bytes(
        data.getvalue(), filename="a.docx", batch_translator=_Fake(), options=TranslationOptions(target_lang=lang)
    ))[0]
    return docx.Document(io.BytesIO(out)).paragraphs[0]


@pytest.mark.parametrize("lang", SCRIPT_SENTENCES)
def test_word_gets_bold_and_direction_of_the_script(lang) -> None:
    first, last = SCRIPT_SENTENCES[lang][:12], SCRIPT_SENTENCES[lang][12:]
    paragraph = _word_paragraph(lang, f"{first}<r{BOLD_TAG_BASE + 1}>{last}</r{BOLD_TAG_BASE + 1}>")
    assert paragraph.text.replace(BREAK, "") == first + last
    right_to_left = lang in ("ar", "he")
    assert (paragraph._p.pPr is not None and paragraph._p.pPr.find(qn("w:bidi")) is not None) == right_to_left
    for run in paragraph.runs:
        assert (run._r.rPr.find(qn("w:rtl")) is not None) == right_to_left
        # Word đọc `bCs` thay cho `b` với các hệ chữ này
        assert (run._r.rPr.find(qn("w:bCs")) is not None) == bool(run.bold)
    assert "".join(run.text for run in paragraph.runs if run.bold).replace(BREAK, "") == last


def test_bold_is_recovered_from_quotes() -> None:
    source = "The **receiving team** must check **25 pallets** first."
    assert bold_phrases(source) == ["receiving team", "25 pallets"]
    assert to_quotes(source) == "The “receiving team” must check “25 pallets” first."
    assert to_quotes('He said "no" to **him**') is None
    # Bản dịch đảo thứ tự hai cụm: con số cho biết cụm nào là cụm nào
    answer = from_quotes("“25 พาเลท” โดย “ทีมรับ”", [101, 102], bold_phrases(source))
    assert answer == "<r102>25 พาเลท</r102> โดย <r101>ทีมรับ</r101>"
    assert from_quotes("“25 พาเลท”", [101, 102], bold_phrases(source)) == ""
    assert mark_phrases("ทีมรับ ตรวจ", ["ทีมรับ"], [101]) == "<r101>ทีมรับ</r101> ตรวจ"


@pytest.mark.parametrize("source, answer, wanted", [
    ("○ Check the lights", "● ตรวจสอบไฟ", "○ ตรวจสอบไฟ"),
    ("1. Receiving goods", "การรับสินค้า", "1. การรับสินค้า"),
    ("N/A", "ไม่มีข้อมูล", "N/A"),
    ("Report for 2027", "รายงานปี 2570", "รายงานปี 2027"),
    ("مسودة", "Vui lòng cung cấp văn bản cần dịch.", "مسودة"),
])  # fmt: skip
def test_answer_keeps_what_the_source_had(source, answer, wanted) -> None:
    assert clean_translation_output(answer, source_text=source) == wanted


def test_words_of_another_language_are_found() -> None:
    def _found(text, source=""):
        return find_leaked_source_segments(text, source_lang="en", target_lang="km", source_text=source)

    assert _found("ត្រូវពិនិត្យ проверка មុនពេល") == ["проверка"]
    assert _found("ត្រូវពិនិត្យ проверка មុនពេល", "The word проверка") == []
    assert _found("ត្រូវពិនិត្យ Excel 2027") == []


def test_thai_letters_in_lao_are_rewritten() -> None:
    assert lao_letters("ກิน") == "ກິນ"
    assert not re.search(r"[\u0E00-\u0E7F]", lao_letters("ตรวจสอบ"))


def test_right_to_left_cells_are_not_joined_across_a_rule() -> None:
    def _frag(x0, x1, text):
        return {
            "rect": pymupdf.Rect(x0, 100, x1, 112), "text": text, "rtl": True, "cell_idx": None,
            "block_idx": 0, "size": 11.0, "weights": [],
        }

    row = [_frag(60, 95, "عنصر"), _frag(105, 140, "الكمية")]
    assert [f["text"] for f in _join_rtl_rows(row, [])] == ["الكمية عنصر"]
    assert len(_join_rtl_rows(row, [(100.0, 90.0, 120.0)])) == 2
    # Mép vệt tô màu nằm sát chữ, không phải ranh giới giữa hai ô
    assert len(_join_rtl_rows([_frag(60, 95, "عنصر"), _frag(98, 140, "الكمية")], [(96.0, 90.0, 120.0)])) == 1
    # Đường kẻ của hàng khác không liên quan
    assert len(_join_rtl_rows(row, [(100.0, 200.0, 220.0)])) == 1


@pytest.mark.parametrize("lang, text", [
    ("zh-CN", "提高仓库的配送速度，编号 45-B"), ("zh-TW", "提高倉庫的配送速度，編號 45-B"),
    ("ja", "倉庫の配送を速くする、番号 45-B"), ("ko", "창고 배송 속도 높이기, 번호 45-B"),
])  # fmt: skip
def test_bold_title_stays_bold_in_chinese_japanese_korean(lang, text) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=500, height=300)
    page.insert_text((40, 60), "Improving the delivery speed of our warehouse", fontname="hebo", fontsize=14)
    page.insert_text((40, 160), "Improving the delivery speed of our warehouse", fontname="helv", fontsize=14)
    out = _translate_page(doc, lambda _: text, lang)
    assert out.rect == page.rect
    assert "".join(out.get_text().split()) == "".join((text * 2).split())

    def _pixels(top: int) -> int:
        shown = out.get_pixmap(clip=(0, top, 500, top + 60), dpi=200, colorspace=pymupdf.csGRAY)
        return sum(255 - value for value in shown.samples)

    assert _pixels(25) > _pixels(125) * 1.15
