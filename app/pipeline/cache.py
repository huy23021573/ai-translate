"""Bộ nhớ dịch dùng Redis, tự chuyển sang cache LRU trong bộ nhớ khi cần.

Khóa cache gồm:
    sha256(văn bản + ngôn ngữ nguồn + ngôn ngữ đích + văn phong + phiên bản thuật ngữ + mức riêng tư)
nên các bản dịch không bao giờ lẫn giữa các văn phong, bảng thuật ngữ hay mức riêng tư.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import asdict, dataclass


@dataclass(slots=True)
class CachedTranslation:
    translated_text: str
    provider_used: str
    model_used: str
    detected_lang: str
    input_tokens: int = 0
    output_tokens: int = 0
    format_warnings: list[str] | None = None


def normalize_for_cache(text: str) -> str:
    """Thống nhất ký tự xuống dòng và bỏ khoảng trắng hai đầu, giữ định dạng bên trong."""
    return re.sub(r"\r\n?", "\n", text).strip()


# Tăng số này khi prompt hoặc cách xử lý ngôn ngữ thay đổi, để không dùng lại bản dịch cũ.
PIPELINE_VERSION = "3"


def build_cache_key(
    *,
    text: str,
    source_lang: str,
    target_lang: str,
    tone: str,
    glossary_version: str,
    privacy_level: str,
    model_hint: str = "",
) -> str:
    key_dict: dict[str, str] = {
        "pipeline_version": PIPELINE_VERSION,
        "text": normalize_for_cache(text),
        "source_lang": source_lang,
        "target_lang": target_lang,
        "tone": (tone or "").strip().lower(),
        "glossary_version": glossary_version,
        "privacy_level": privacy_level,
    }
    if model_hint:
        key_dict["model_hint"] = model_hint.strip().lower()
    payload = json.dumps(
        key_dict,
        ensure_ascii=False,
        sort_keys=True,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"tm:{privacy_level}:{digest}"


class TranslationCache(ABC):
    backend_name: str

    @abstractmethod
    async def get(self, key: str) -> CachedTranslation | None:
        """Lấy một mục trong cache nếu có và chưa hết hạn."""

    @abstractmethod
    async def set(self, key: str, value: CachedTranslation) -> None:
        """Lưu một mục vào bộ nhớ dịch."""

    async def close(self) -> None:
        return None


class InMemoryTranslationCache(TranslationCache):
    """Cache LRU + TTL dùng được từ nhiều luồng, cho máy cá nhân, test hoặc khi không có Redis."""

    backend_name = "memory"

    def __init__(self, *, max_items: int = 1000, ttl_seconds: int = 604800) -> None:
        self.max_items = max(1, max_items)
        self.ttl_seconds = max(1, ttl_seconds)
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, CachedTranslation]] = OrderedDict()

    async def get(self, key: str) -> CachedTranslation | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if expires_at <= now:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return value

    async def set(self, key: str, value: CachedTranslation) -> None:
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (expires_at, value)
            while len(self._store) > self.max_items:
                self._store.popitem(last=False)


class RedisTranslationCache(TranslationCache):
    """Bộ nhớ dịch chạy bất đồng bộ trên Redis, dùng `redis.asyncio`."""

    backend_name = "redis"

    def __init__(self, *, redis_url: str, ttl_seconds: int = 604800) -> None:
        import redis.asyncio as aioredis  # Thư viện không bắt buộc

        self.ttl_seconds = max(1, ttl_seconds)
        self._client = aioredis.from_url(redis_url, decode_responses=True)

    async def get(self, key: str) -> CachedTranslation | None:
        raw = await self._client.get(key)
        if not raw:
            return None
        data = json.loads(raw)
        return CachedTranslation(**data)

    async def set(self, key: str, value: CachedTranslation) -> None:
        await self._client.setex(
            key, self.ttl_seconds, json.dumps(asdict(value), ensure_ascii=False)
        )

    async def close(self) -> None:
        await self._client.aclose()


def create_cache(
    *,
    enabled: bool,
    redis_url: str,
    ttl_seconds: int,
    max_memory_items: int,
) -> TranslationCache:
    if not enabled:
        return NullTranslationCache()
    if redis_url:
        try:
            return RedisTranslationCache(redis_url=redis_url, ttl_seconds=ttl_seconds)
        except Exception:
            # Chuyển sang cache trong bộ nhớ nếu thiếu thư viện redis hoặc URL sai.
            return InMemoryTranslationCache(
                max_items=max_memory_items, ttl_seconds=ttl_seconds
            )
    return InMemoryTranslationCache(max_items=max_memory_items, ttl_seconds=ttl_seconds)


class NullTranslationCache(TranslationCache):
    backend_name = "disabled"

    async def get(self, key: str) -> CachedTranslation | None:
        return None

    async def set(self, key: str, value: CachedTranslation) -> None:
        return None
