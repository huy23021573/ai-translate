"""Translation Memory cache with Redis backend + automatic In-Memory LRU fallback.

Cache key includes:
  sha256(normalized_text + source_lang + target_lang + tone + glossary_version + privacy_level)
so entries never collide across tones, glossaries, or privacy boundaries.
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
    """Normalize line endings and trim outer whitespace while preserving internal formatting."""
    return re.sub(r"\r\n?", "\n", text).strip()


# Bump when prompts or language handling change so older translations are not reused.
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
        """Retrieve a cached entry if present and not expired."""

    @abstractmethod
    async def set(self, key: str, value: CachedTranslation) -> None:
        """Store an entry in Translation Memory."""

    async def close(self) -> None:
        return None


class InMemoryTranslationCache(TranslationCache):
    """Thread-safe LRU + TTL cache used in local dev, tests, or Redis fallback."""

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
    """Async Redis Translation Memory backed by `redis.asyncio`."""

    backend_name = "redis"

    def __init__(self, *, redis_url: str, ttl_seconds: int = 604800) -> None:
        import redis.asyncio as aioredis  # Optional dependency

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
            # Gracefully fall back to in-memory cache if redis package is missing or URL invalid.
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
