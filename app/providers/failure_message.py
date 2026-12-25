"""Turns provider failures into a Vietnamese message that says what happened and what to do.

Only reason codes and PII type labels are used, so no document text, key or server address leaks.
"""

from __future__ import annotations

from collections.abc import Iterable

import httpx

_PII_LABELS = {
    "email": "email",
    "phone": "số điện thoại",
    "national_id": "số CCCD/CMND",
    "api_key_or_secret": "API key hoặc mật khẩu",
    "credit_card": "số thẻ ngân hàng",
    "confidential_marker": "dấu hiệu tài liệu mật",
}

_INTERNAL_REASONS = {
    "connect": (
        "không kết nối được tới server model nội bộ. Hãy kiểm tra Ollama đang chạy, máy đang ở "
        "đúng mạng/VPN và INTERNAL_LLM_BASE_URL trong file .env"
    ),
    "timeout": (
        "model nội bộ trả lời quá lâu nên bị ngắt. Hãy tăng HTTP_TIMEOUT_SECONDS trong file .env "
        "hoặc dùng máy/model nhanh hơn"
    ),
    "auth": "server model nội bộ từ chối truy cập. Hãy kiểm tra INTERNAL_LLM_API_KEY trong file .env",
    "rate_limit": "server model nội bộ đang quá tải. Hãy thử lại sau ít phút",
    "not_found": (
        "server nội bộ không có model đã chọn. Hãy kiểm tra INTERNAL_LLM_MODEL trong file .env "
        "và tải model bằng lệnh ollama pull"
    ),
    "server": "server model nội bộ gặp lỗi. Hãy xem log của Ollama",
}

_PUBLIC_REASONS = {
    "connect": "không kết nối được tới dịch vụ Public. Hãy kiểm tra kết nối Internet",
    "timeout": "dịch vụ Public trả lời quá lâu. Hãy thử lại sau ít phút",
    "auth": "API key của dịch vụ Public bị thiếu hoặc không hợp lệ. Hãy kiểm tra PUBLIC_LLM_API_KEY trong file .env",
    "rate_limit": "dịch vụ Public đã hết hạn mức hoặc bị gọi quá nhanh. Hãy thử lại sau",
    "not_found": "không tìm thấy model Public. Hãy kiểm tra PUBLIC_LLM_MODEL trong file .env",
    "server": "dịch vụ Public đang gặp sự cố. Hãy thử lại sau ít phút",
}


def reason_from_http_error(exc: Exception) -> str:
    """Classify an httpx error raised while calling a provider."""
    if isinstance(exc, (httpx.ConnectTimeout, httpx.ConnectError)):
        return "connect"
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    return "unknown"


def reason_from_status(status_code: int, body: str = "") -> str:
    # Gemini answers 400, not 401, when the API key is wrong
    if status_code in (401, 403) or (status_code == 400 and "api key" in body.lower()):
        return "auth"
    if status_code == 404:
        return "not_found"
    if status_code == 429:
        return "rate_limit"
    return "server" if status_code >= 500 else "unknown"


def describe_failure(
    *, is_private: bool, causes: Iterable[tuple[str, str]], pii_types: Iterable[str] = ()
) -> str:
    """`causes` holds (provider_name, reason) pairs; empty means no provider could be tried."""
    sentences: list[str] = []
    if is_private:
        labels = [_PII_LABELS.get(p, p) for p in pii_types]
        sentences.append(
            f"Nội dung có {', '.join(labels)} nên chỉ được dịch bằng model nội bộ."
            if labels
            else "Bản dịch này đang ở chế độ nội bộ/bảo mật nên chỉ dùng model nội bộ."
        )

    details: list[str] = []
    for provider_name, reason in causes:
        internal = provider_name.startswith("internal")
        known = _INTERNAL_REASONS if internal else _PUBLIC_REASONS
        detail = known.get(
            reason,
            "model nội bộ gặp lỗi không xác định" if internal else "dịch vụ Public gặp lỗi không xác định",
        )
        if detail not in details:
            details.append(detail)
    if not details:
        details.append(
            "model dịch đang bị tắt hoặc tạm ngưng sau nhiều lần lỗi liên tiếp. "
            "Hãy đợi khoảng một phút rồi thử lại"
        )
    sentences.extend(f"{d[0].upper()}{d[1:]}." for d in details)
    return " ".join(sentences)
