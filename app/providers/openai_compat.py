"""Hàm gọi Chat Completions kiểu OpenAI qua HTTP/SSE, dùng chung.

Dùng được với:
- LLM tự chạy trong nội bộ: Ollama (`/v1`), vLLM, TGI (hỗ trợ `think: false` cho Qwen3)
- LLM trên mạng: Gemini qua endpoint kiểu OpenAI, OpenAI, v.v.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.providers.base import ProviderError, ProviderResult, StreamDelta
from app.providers.failure_message import reason_from_http_error, reason_from_status


def _headers(api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _endpoint(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/chat/completions"


class _ThinkTagFilter:
    """Lọc bỏ khối `<think>...</think>` khi stream, nếu model có phát ra."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        out: list[str] = []

        while self._buf:
            if self._in_think:
                end_idx = self._buf.find(self._CLOSE)
                if end_idx != -1:
                    self._buf = self._buf[end_idx + len(self._CLOSE) :].lstrip("\n")
                    self._in_think = False
                    continue
                # Giữ lại phần cuối phòng khi thẻ đóng bị cắt giữa hai mẩu
                if len(self._buf) > len(self._CLOSE):
                    self._buf = self._buf[-(len(self._CLOSE) - 1) :]
                break

            start_idx = self._buf.find(self._OPEN)
            if start_idx != -1:
                if start_idx > 0:
                    out.append(self._buf[:start_idx])
                self._buf = self._buf[start_idx + len(self._OPEN) :]
                self._in_think = True
                continue

            # Giữ lại phần đầu `<think>` có thể chưa trọn ở cuối bộ đệm
            keep = 0
            for k in range(1, min(len(self._OPEN), len(self._buf)) + 1):
                if self._OPEN.startswith(self._buf[-k:]):
                    keep = k
            if keep:
                out.append(self._buf[:-keep])
                self._buf = self._buf[-keep:]
            else:
                out.append(self._buf)
                self._buf = ""
            break

        return "".join(out)

    def flush(self) -> str:
        if self._in_think:
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        return rem


def _build_messages(system_prompt: str | None, user_prompt: str) -> list[dict[str, str]]:
    """Tạo danh sách tin nhắn kiểu OpenAI, bỏ vai `system` khi `system_prompt` trống.

    Các model như Google `TranslateGemma` (khuôn chat Gemma 3) cần đúng một lượt `user`,
    không có tin nhắn `system` riêng.
    """
    if system_prompt and system_prompt.strip():
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    return [{"role": "user", "content": user_prompt}]


async def openai_compat_complete(
    *,
    client: httpx.AsyncClient,
    provider_name: str,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str | None,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    extra_body: dict[str, Any] | None = None,
) -> ProviderResult:
    payload: dict[str, Any] = {
        "model": model,
        "messages": _build_messages(system_prompt, user_prompt),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if extra_body:
        payload.update(extra_body)

    try:
        response = await client.post(
            _endpoint(base_url), headers=_headers(api_key), json=payload
        )
        response.raise_for_status()
        data = response.json()
    except httpx.TimeoutException as exc:
        raise ProviderError(
            f"Timeout calling {provider_name}: {exc}",
            provider_name=provider_name,
            reason=reason_from_http_error(exc),
        ) from exc
    except httpx.HTTPStatusError as exc:
        body_hint = ""
        try:
            body_hint = f" ({exc.response.text[:160]})"
        except Exception:
            pass
        raise ProviderError(
            f"HTTP {exc.response.status_code} from {provider_name}{body_hint}",
            provider_name=provider_name,
            retryable=exc.response.status_code >= 500 or exc.response.status_code == 429,
            status_code=exc.response.status_code,
            reason=reason_from_status(exc.response.status_code, body_hint),
        ) from exc
    except Exception as exc:
        raise ProviderError(
            f"Request error on {provider_name}: {type(exc).__name__}",
            provider_name=provider_name,
            reason=reason_from_http_error(exc),
        ) from exc

    choices = data.get("choices") or []
    if not choices:
        raise ProviderError(
            f"Empty choices returned by {provider_name}", provider_name=provider_name
        )
    content = (choices[0].get("message") or {}).get("content") or ""
    usage = data.get("usage") or {}
    return ProviderResult(
        translated_text=content,
        provider_name=provider_name,
        model_name=model,
        input_tokens=int(usage.get("prompt_tokens") or 0),
        output_tokens=int(usage.get("completion_tokens") or 0),
    )


async def openai_compat_stream(
    *,
    client: httpx.AsyncClient,
    provider_name: str,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str | None,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    extra_body: dict[str, Any] | None = None,
    strip_think_tags: bool = False,
) -> AsyncIterator[StreamDelta]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": _build_messages(system_prompt, user_prompt),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        payload.update(extra_body)

    think_filter = _ThinkTagFilter() if strip_think_tags else None
    error_body = ""

    try:
        async with client.stream(
            "POST", _endpoint(base_url), headers=_headers(api_key), json=payload
        ) as response:
            if response.is_error:
                error_body = (await response.aread()).decode("utf-8", "replace")
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    if think_filter is not None:
                        tail = think_filter.flush()
                        if tail:
                            yield StreamDelta(text=tail, done=False)
                    yield StreamDelta(text="", done=True)
                    return
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                # Sự kiện cuối của một số máy chủ có số token nhưng không có choices
                choices = event.get("choices") or [{}]
                delta_text = (choices[0].get("delta") or {}).get("content") or ""
                if think_filter is not None and delta_text:
                    delta_text = think_filter.feed(delta_text)
                usage = event.get("usage") or {}
                if delta_text or usage:
                    yield StreamDelta(
                        text=delta_text,
                        input_tokens=int(usage.get("prompt_tokens") or 0),
                        output_tokens=int(usage.get("completion_tokens") or 0),
                        done=False,
                    )
            if think_filter is not None:
                tail = think_filter.flush()
                if tail:
                    yield StreamDelta(text=tail, done=False)
    except httpx.TimeoutException as exc:
        raise ProviderError(
            f"Stream timeout on {provider_name}: {exc}",
            provider_name=provider_name,
            reason=reason_from_http_error(exc),
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise ProviderError(
            f"Stream HTTP {exc.response.status_code} from {provider_name}",
            provider_name=provider_name,
            status_code=exc.response.status_code,
            reason=reason_from_status(exc.response.status_code, error_body),
        ) from exc
    except Exception as exc:
        raise ProviderError(
            f"Stream error on {provider_name}: {type(exc).__name__}",
            provider_name=provider_name,
            reason=reason_from_http_error(exc),
        ) from exc
