'''Kiểm tra nghĩa câu cấm, ngày tháng và cách chia câu dài trên nhiều ngôn ngữ.'''

import asyncio
import json
import re

import httpx
import pytest

from app.core.config import InternalLLMSettings, Settings
from app.core.observability import MetricsCollector
from app.documents.batch_translator import BatchSegmentTranslator, label_runs
from app.documents.options import TranslationOptions
from app.models.schemas import TranslateRequest
from app.pipeline.academic import missing_codes
from app.pipeline.added_only import has_added_only
from app.pipeline.cache import InMemoryTranslationCache
from app.pipeline.chunker import smart_chunk_text
from app.pipeline.glossary import Glossary
from app.pipeline.negation import has_reversed_prohibition
from app.pipeline.postprocess import (
    clean_translation_output,
    find_leaked_source_segments,
    find_stray_scripts,
    has_added_weekday,
)
from app.pipeline.service import TranslationService
from app.prompts.translation_prompt import build_translategemma_prompt
from app.providers.base import ProviderRequest, ProviderResult
from app.providers.internal_llm import InternalLLMProvider
from app.providers.script_guard import _kept_words, numeric_dates, read_answer, response_format, split_lines
from app.routing.router import TranslationRouter
from tests.fakes import FakeProvider

GERMAN = "Der Mieter darf die Einheit 12B weder untervermieten noch Einbauten entfernen."


@pytest.mark.parametrize("lang, source, good, bad", [
    ("de", GERMAN, "Người thuê không được cho thuê lại căn 12B hoặc tháo dỡ thiết bị.",
     "Nếu không có thỏa thuận khác, người thuê có quyền cho thuê lại căn 12B hoặc tháo dỡ thiết bị."),
    ("ja", "賃借人は12B号室を転貸してはならず、設備を撤去してはならない。",
     "Người thuê không được cho thuê lại phòng 12B và không được tháo dỡ thiết bị.",
     "Người thuê không được cho thuê lại phòng 12B và phải tháo dỡ thiết bị."),
    ("ru", "Арендатор не вправе сдавать помещение и демонтировать оборудование.",
     "Người thuê không được cho thuê lại và không được tháo dỡ thiết bị.",
     "Người thuê không được cho thuê lại và phải tháo dỡ thiết bị."),
    ("zh-CN", "不得进入。", "Cấm vào.", "Được phép vào."),
    ("en", "Staff must not open the box.", "Nhân viên không được mở hộp.", "Nhân viên phải mở hộp."),
])  # fmt: skip
def test_reversed_prohibition_is_found(lang, source, good, bad) -> None:
    assert not has_reversed_prohibition(source, good, source_lang=lang, target_lang="vi")
    assert has_reversed_prohibition(source, bad, source_lang=lang, target_lang="vi")


@pytest.mark.parametrize("source, translated", [
    ("You must sign here and must not leave early.", "Bạn phải ký vào đây và không được về sớm."),
    ("Do not turn right.", "Không rẽ phải."),
    ("The room may not hold more than 5 people.", "Phòng chứa tối đa 5 người."),
    ("The tool must not be used unless the guard is closed.", "Chỉ được phép dùng khi tấm chắn đã đóng."),
    ("The door is open.", "Bạn phải đóng cửa."),
])  # fmt: skip
def test_correct_sentences_are_not_reported(source, translated) -> None:
    assert not has_reversed_prohibition(source, translated, source_lang="en", target_lang="vi")


@pytest.mark.parametrize("source, answer, wanted", [
    ("报告星期一发给了客户。", "Báo cáo được gửi vào ngày thứ nhất.", "Báo cáo được gửi vào thứ Hai."),
    ("ສົ່ງໃນວັນຈັນ ແຕ່ຊ້າ", "Gửi vào thứ Ba nhưng muộn", "Gửi vào thứ Hai nhưng muộn"),
    ("一周三次", "Ba lần một tuần", "Ba lần một tuần"),
    ("ก่อนวันที่ 31 ธันวาคม 2571", "Trước ngày 31 tháng 12 năm 2071", "Trước ngày 31 tháng 12 năm 2028"),
    ("ก่อนวันที่ 31 ธันวาคม 2571", "Before 31 December 2571", "Before 31 December 2028"),
    ("มีสินค้า 2571 ชิ้น", "Có 2571 sản phẩm", "Có 2571 sản phẩm"),
    ("The meeting on 15 March", "ກອງປະຊຸມ 15 ມັງກອນ", "ກອງປະຊຸມ 15 ມີນາ"),
    ("Mở kiện 45-B trước", "45-बी नंबर की खेप", "45-B नंबर की खेप"),
    ("Giá 12.600.000 đồng", "租金126万越南盾", "租金1260万越南盾"),
    ("Giá 12.600.000 đồng", "月額126万000ドン", "月額1260万ドン"),
    ("Giá 12.600.000 đồng", "월 1,260만 동", "월 1,260만 동"),
    ("Giá 12.650.500 đồng", "租金126.505万越南盾", "租金12,650,500越南盾"),
    ("Giá 12.600.000 đồng", "यानी 12,60,000 VND", "यानी 12,600,000 VND"),
    ("Giá 12.600.000 đồng", "यानी 1,26,00,000 VND", "यानी 1,26,00,000 VND"),
    ("Từ 1.260.000 đến 12.600.000 đồng", "126万至1260万", "126万至1260万"),
    ("Từ tháng 3/2027 tăng giá", "ตั้งแต่วันที่ 1 มีนาคม 2560 ราคา", "ตั้งแต่วันที่ 1 มีนาคม 2027 ราคา"),
    ("Từ tháng 3/2027 tăng giá", "החל מאפריל 2027 המחיר", "החל ממרץ 2027 המחיר"),
    ("Từ tháng 3/2027 tăng", "החל מתחילת 2027, עלות", "החל ממרץ 2027, עלות"),
    ("Giá 5.000.000 đồng", "תשלום 5,000,000 וונג לחודש", "תשלום 5,000,000 VND לחודש"),
    ("Giá 5.000.000 đồng", "ລາຄາ 5,000,000 ກີບ", "ລາຄາ 5,000,000 VND"),
    ("Giá 500 đô la, tức 12.600.000 đồng", "ລາຄາ 500 ໂດລາ", "ລາຄາ 500 ໂດລາ"),
    ("See Clause 4.2(b) again", "انظر البند 4.2(ب) مرة أخرى", "انظر البند 4.2(b) مرة أخرى"),
])  # fmt: skip
def test_dates_and_clause_marks_follow_the_source(source, answer, wanted) -> None:
    assert clean_translation_output(answer, source_text=source) == wanted


def test_vietnamese_month_and_currency_are_written_out_for_the_model() -> None:
    prompt = build_translategemma_prompt("Tháng 3/2027 trả 5 triệu đồng, 3/4 số đồng nghiệp", source_lang="vi", target_lang="it")
    assert prompt.endswith("Tháng 3 năm 2027 trả 5 triệu VND, 3/4 số đồng nghiệp")


def test_letters_of_unrelated_scripts_are_found() -> None:
    assert find_stray_scripts("Red button", "ប៊ូតన్లుក្រហម") == ["న్లు"]
    assert find_stray_scripts("Telugu: న్లు", "ពាក្យ న్లు") == []
    found = find_leaked_source_segments(
        "ស pertemuan ថ្ងៃទី 15 support@example.com", source_lang="en", target_lang="km", source_text="The meeting on 15"
    )
    assert found == ["pertemuan"]


def test_long_sentence_is_not_cut_in_the_middle() -> None:
    sentence = "The supplier shall report every defect of the product to the safety office " * 5 + "within 14 days."
    assert len(smart_chunk_text(sentence, max_chars=250)) == 1


def test_very_long_sentence_is_cut_at_a_comma() -> None:
    sentence = ", ".join(["the supplier shall report the defect of 1,250 units"] * 30) + "."
    chunks = smart_chunk_text(sentence, max_chars=250)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 250 for chunk in chunks)
    assert all(chunk.text.endswith((",", ".")) for chunk in chunks)
    assert " ".join(chunk.text for chunk in chunks) == sentence


class _TwoModels(FakeProvider):
    """TranslateGemma luôn dịch ngược nghĩa; Qwen trả lời theo `second`."""

    available_models = ["translategemma:4b", "qwen3:14b"]

    def __init__(self, second: str) -> None:
        super().__init__(name="internal_llm", kind="internal_llm", is_internal=True)
        self.second, self.used = second, []

    def resolve_model(self, preferred: str | None = None) -> str:
        return preferred or "translategemma:4b"

    async def translate(self, request):
        model = self.resolve_model(request.preferred_model)
        self.used.append(model)
        text = self.second if model.startswith("qwen") else "Người thuê có quyền cho thuê lại căn 12B."
        return ProviderResult(translated_text=text, provider_name=self.name, model_name=model)


def _translate(provider, text):
    return asyncio.run(_service(provider).translate(TranslateRequest(text=text, target_lang="vi", mode="internal")))


def test_reversed_prohibition_is_translated_again_by_the_other_model() -> None:
    right = "Người thuê không được cho thuê lại căn 12B hoặc tháo dỡ thiết bị."
    provider = _TwoModels(right)
    answer = _translate(provider, GERMAN)
    assert answer.translated_text == right and not answer.format_warnings
    assert provider.used == ["translategemma:4b", "qwen3:14b"]


def test_user_is_warned_when_the_meaning_stays_reversed() -> None:
    answer = _translate(_TwoModels("Người thuê được phép cho thuê lại căn 12B."), GERMAN)
    assert "prohibition_may_be_reversed" in answer.format_warnings


def test_ordinary_sentence_is_translated_once() -> None:
    provider = _TwoModels("")
    _translate(provider, "Der Mieter hat das Recht, die Wohnung unterzuvermieten.")
    assert provider.used == ["translategemma:4b"]


def test_added_only_is_found() -> None:
    source = "The meeting was moved because 12 people could not attend."
    wrong = "参加者が12名しか来られなかったため、会議は延期されました。"
    assert has_added_only(source, wrong, source_lang="en", target_lang="ja")
    assert not has_added_only(source, "12名が参加できなかったため、会議は延期されました。", source_lang="en", target_lang="ja")
    assert not has_added_only("Only 12 people came.", "12名しか来なかった。", source_lang="en", target_lang="ja")
    assert has_added_only(source, "Chỉ có 12 người đến họp.", source_lang="en", target_lang="vi")


def test_month_without_a_day_is_written_for_each_language() -> None:
    def _text(lang: str, text: str = "Từ tháng 3/2027 tăng giá") -> str:
        return build_translategemma_prompt(text, source_lang="vi", target_lang=lang).rsplit("\n\n\n", 1)[-1]

    assert _text("he") == "Từ tháng Ba năm 2027 tăng giá"
    assert _text("hi") == "Từ March 2027 tăng giá"
    assert _text("hi", "Ngày 5 tháng 3 năm 2027") == "Ngày 5 tháng 3 năm 2027"
    answer = clean_translation_output("ចាប់ពីថ្ងៃទី 3 ខែ 2027 តម្លៃ", source_text="Từ tháng 3/2027 giá")
    assert answer == "ចាប់ពីខែមីនា ឆ្នាំ 2027 តម្លៃ"


def test_only_codes_and_names_may_stay_latin() -> None:
    text = "Open Microsoft Excel, model XR-200 (5.5 kW) and mail support@example.com about {{m1}}"
    assert set(_kept_words(text)) == {"Microsoft", "Excel", "XR-200", "200", "5.5", "5,5", "1", "kW", "support@example.com", "{{m1}}"}
    pattern = response_format(text, "lo")["json_schema"]["schema"]["pattern"]
    assert "Open" not in pattern and "XR-200" in pattern
    # Số khác với bản gốc thì không viết ra được
    allowed = re.compile(response_format("Giá tăng 7,5% từ 3/2027", "km")["json_schema"]["schema"]["pattern"])
    assert allowed.search("តម្លៃ 7.5% ពី 3/2027") and not allowed.search("តម្លៃ 2.5% ពី 3/2027")
    assert not allowed.search("តម្លៃ ២.៥%") and not allowed.search("ห้าม")
    assert split_lines("Hi!\n- Bring 3 boxes\n\n2. Go") == [("", "Hi!"), ("- ", "Bring 3 boxes"), ("", ""), ("2. ", "Go")]
    assert read_answer('"ສະບາຍດີ "') == "ສະບາຍດີ"
    assert read_answer('"ສະບາຍດີ ສະບາຍດີ') == ""


def test_word_with_an_accent_is_not_kept_in_half() -> None:
    assert _kept_words("giá 12.600.000 VND/tháng ở Thái") == ["12.600.000", "12,600,000", "VND"]


@pytest.mark.parametrize("source, translated, lost", [
    ("kiện hàng số 45-B", "ບໍ່ສາມາດເປີດ", ["45-B"]), ("Model XR-200, Unit 12B", "Mẫu XR 200, căn 12b", []),
    ("Unit 12B at 10AM, 3D, Q3", "căn hộ lúc 10 giờ, ba chiều, quý 3", ["12B"]),
    ("mail a@b12.com, 45-Bis", "thư", []),
])  # fmt: skip
def test_lost_codes_are_found(source, translated, lost) -> None:
    assert missing_codes(source, translated) == lost


def test_user_is_warned_when_a_code_is_lost() -> None:
    result = _translate(_TwoModels(""), "The tenant may sublet, see annex 45-B.")
    assert "number_mismatch:45-B" in result.format_warnings


@pytest.mark.parametrize("source, translated, added", [
    ("Two on weekdays", "周五和周六", True), ("Two on weekdays", "thứ Sáu và thứ Bảy", True),
    ("Two on weekdays", "周一至周五两人", False), ("Closed at weekends", "土曜日と日曜日は休み", False),
    ("Once a week", "每周一次", False), ("Họp thứ Hai", "Meeting on Monday", False),
    ("Fri 9:00", "金曜日 9:00", False), ("Lần thứ hai", "Lần thứ hai", False),
])  # fmt: skip
def test_added_weekday_is_found(source, translated, added) -> None:
    assert has_added_weekday(source, translated) is added


def test_only_neighbouring_short_labels_are_joined() -> None:
    group = [(0, "Region"), (1, "<r100>Minutes</r100>"), (2, "The crane must be checked today."), (3, "After"), (5, "Total")]
    assert label_runs(group, ["en"] * 6, set()) == [group[:2]]
    assert label_runs(group, ["en", "de", "en", "en", "en", "en"], set()) == []


class _Labels(_TwoModels):
    """Dịch riêng `Minutes` thì hiểu là biên bản họp, đi cùng nhãn khác thì hiểu là phút."""

    backend = "openai_compat"

    async def translate(self, request):
        self.calls.append(request)
        known = {"Error rate": "错误率", "Minutes": "分钟" if "\n" in request.text else "会议记录"}
        text = "\n".join(known.get(line, line) for line in request.text.split("\n"))
        return ProviderResult(translated_text=text, provider_name=self.name, model_name="translategemma:4b")


def _service(provider) -> TranslationService:
    settings = Settings()
    return TranslationService(
        settings=settings,
        router=TranslationRouter(
            providers={"internal_llm": provider},
            routing_settings=settings.routing,
            circuit_settings=settings.circuit_breaker,
        ),
        cache=InMemoryTranslationCache(max_items=10, ttl_seconds=60),
        base_glossary=Glossary(terms={}, do_not_translate=[], version="t"),
        metrics=MetricsCollector(),
    )


def test_table_labels_are_translated_together_and_keep_their_bold() -> None:
    provider = _Labels("")
    options = TranslationOptions(target_lang="zh-CN", mode="internal", internal_model="translategemma:4b", source_lang="en")
    out = asyncio.run(BatchSegmentTranslator(_service(provider)).translate_segments(
        ["<r100>Minutes</r100>", "<r100>Error rate</r100>"], options=options
    ))[0]
    assert out == ["<r100>分钟</r100>", "<r100>错误率</r100>"]
    assert len(provider.calls) == 1


def _lao_answers(reply, text: str) -> tuple[str, list[dict]]:
    """Dịch `text` sang tiếng Lào với máy chủ giả; `reply(payload)` là nội dung trả lời."""
    sent: list[dict] = []

    def _handle(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        sent.append(payload)
        content = reply(payload)
        if content is None:
            return httpx.Response(400, json={"error": "response_format is not supported"})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    async def _run() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handle)) as client:
            settings = InternalLLMSettings(backend="openai_compat", model="translategemma:4b")
            request = ProviderRequest(text=text, source_lang="en", target_lang="lo")
            return (await InternalLLMProvider(settings, client).translate(request)).translated_text

    return asyncio.run(_run()), sent


def test_lao_is_translated_line_by_line_with_only_lao_letters() -> None:
    text, sent = _lao_answers(lambda _: json.dumps("ຢ່າກົດປຸ່ມ"), "Hello\n\n- Do not press before 5 August")
    assert text == "ຢ່າກົດປຸ່ມ\n\n- ຢ່າກົດປຸ່ມ"
    assert len(sent) == 2 and all("response_format" in payload for payload in sent)
    assert sent[1]["messages"][0]["content"].endswith("Do not press before 5/8")


def test_only_the_line_that_never_ends_is_translated_the_plain_way() -> None:
    def _reply(payload):
        if "response_format" not in payload:
            return "ສະບາຍດີ"
        return '"ວັນ ວັນ ວັນ' if payload["messages"][0]["content"].endswith("Hello") else json.dumps("ຢ່າກົດປຸ່ມ")

    text, sent = _lao_answers(_reply, "Hello\nDo not press")
    assert text == "ສະບາຍດີ\nຢ່າກົດປຸ່ມ"
    assert ["response_format" in payload for payload in sent] == [True, False, True]


def test_server_without_pattern_support_still_translates_lao() -> None:
    plain = lambda payload: None if "response_format" in payload else "ສະບາຍດີ"  # noqa: E731
    text, sent = _lao_answers(plain, "Hello")
    assert text == "ສະບາຍດີ" and len(sent) == 2


@pytest.mark.parametrize("text, wanted", [
    ("trước ngày 20 tháng 11 năm 2026", "trước 20/11/2026"), ("từ tháng 3 năm 2027", "từ tháng 3/2027"),
    ("by November 20, 2026", "by 20/11/2026"), ("on 5 August", "on 5/8"), ("in March 2027", "in 3/2027"),
    ("You may 5 times", "You may 5 times"), ("trong 3 tháng", "trong 3 tháng"),
])  # fmt: skip
def test_dates_are_written_as_numbers(text, wanted) -> None:
    assert numeric_dates(text) == wanted


def test_pattern_has_no_escape_that_makes_the_server_ignore_it() -> None:
    text = numeric_dates("Từ tháng 3/2027, kiện hàng 45-B về trước ngày 20 tháng 11 năm 2026 (7,5%).")
    pattern = response_format(text, "lo")["json_schema"]["schema"]["pattern"]
    assert "20/11/2026" in pattern and "45-B" in pattern
    assert "\\/" not in pattern and "\\-" not in pattern
    assert re.fullmatch(pattern, "ກ່ອນວັນທີ 20/11/2026, 45-B 7.5%")
    assert not re.fullmatch(pattern, "ก่อนวันที่ 20/11/2026")


@pytest.mark.parametrize(
    ("source", "answer", "wanted"),
    [
        ("Gửi hôm thứ Hai, 7 người trả lời.", "ສົ່ງໃນວັນອັງຄານ, 7 ຄົນ", "ສົ່ງໃນວັນຈັນ, 7 ຄົນ"),
        ("Gửi hôm thứ Hai, 7 người trả lời.", "ផ្ញើ នាថ្ងៃអង្គ, 7 នាក់", "ផ្ញើ នាថ្ងៃចន្ទ, 7 នាក់"),
        ("Sent on Tuesday.", "ផ្ញើ នាថ្ងៃអង្គ។", "ផ្ញើ នាថ្ងៃអង្គារ។"),
        ("Họp từ thứ Tư đến chủ nhật.", "ประชุมวันพุธถึงวันเสาร์", "ประชุมวันพุธถึงวันอาทิตย์"),
        # Đúng sẵn, hoặc không chắc chữ nào sai thì để nguyên
        ("Closed on Thursday.", "ปิดวันพฤหัสบดี", "ปิดวันพฤหัสบดี"),
        ("Đây là lần thứ hai trong tuần.", "ນີ້ແມ່ນຄັ້ງທີສອງ", "ນີ້ແມ່ນຄັ້ງທີສອງ"),
        ("Họp hôm nay.", "ປະຊຸມວັນຈັນ", "ປະຊຸມວັນຈັນ"),
    ],
)
def test_weekday_follows_the_source_in_other_scripts(source, answer, wanted) -> None:
    assert clean_translation_output(answer, source_text=source) == wanted
