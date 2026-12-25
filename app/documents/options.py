"""Các lựa chọn của người dùng cho một lần dịch tài liệu."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.models.schemas import SourceLang, TargetLang, TranslationMode


@dataclass(frozen=True, slots=True)
class TranslationOptions:
    """Được truyền nguyên vẹn từ API xuống phần dịch từng đoạn.

    Bước nào cần giá trị khác thì dùng `dataclasses.replace`.
    """

    source_lang: SourceLang = "auto"
    target_lang: TargetLang = "vi"
    mode: TranslationMode = "public"
    internal_model: str | None = None
    tone: str | None = None
    is_confidential: bool = False
    glossary: dict[str, str] = field(default_factory=dict)
    do_not_translate: list[str] = field(default_factory=list)

    @property
    def is_private(self) -> bool:
        """Người dùng yêu cầu chỉ dùng model nội bộ. Tài liệu vẫn có thể bị phát hiện là riêng tư sau đó."""
        return self.mode == "internal" or self.is_confidential
