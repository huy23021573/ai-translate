"""Privacy-safe structured logging and lightweight in-memory metrics.

IMPORTANT: Never log raw source text, translated text, API keys, or PII values.
Only safe operational metadata is emitted.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

LOGGER_NAME = "hybrid_translate"


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON without leaking text payloads."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": round(time.time(), 3),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        metadata = getattr(record, "metadata", None)
        if isinstance(metadata, dict):
            payload.update(metadata)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def log_translation_event(event: str, **metadata: Any) -> None:
    """Emit a structured translation metadata log line.

    Explicitly strips forbidden content keys in case a caller passes them by mistake.
    """
    forbidden_keys = {
        "text",
        "source_text",
        "translated_text",
        "raw_text",
        "pii_values",
        "api_key",
        "prompt",
    }
    safe_metadata = {k: v for k, v in metadata.items() if k not in forbidden_keys}
    safe_metadata["event"] = event
    logger = logging.getLogger(LOGGER_NAME)
    logger.info(event, extra={"metadata": safe_metadata})


class MetricsCollector:
    """Thread-safe operational counters for `/v1/metrics`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total_requests = 0
        self.cache_hits = 0
        self.fallback_count = 0
        self.private_requests = 0
        self.pii_detected_requests = 0
        self.error_count = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.provider_usage: dict[str, int] = {}
        self.language_usage: dict[str, int] = {}

    def record_success(
        self,
        *,
        provider_used: str,
        detected_lang: str,
        cache_hit: bool,
        fallback_triggered: bool,
        is_private: bool,
        pii_detected: bool,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        with self._lock:
            self.total_requests += 1
            if cache_hit:
                self.cache_hits += 1
            if fallback_triggered:
                self.fallback_count += 1
            if is_private:
                self.private_requests += 1
            if pii_detected:
                self.pii_detected_requests += 1
            self.total_input_tokens += max(0, input_tokens)
            self.total_output_tokens += max(0, output_tokens)
            if provider_used:
                self.provider_usage[provider_used] = (
                    self.provider_usage.get(provider_used, 0) + 1
                )
            if detected_lang:
                self.language_usage[detected_lang] = (
                    self.language_usage.get(detected_lang, 0) + 1
                )

    def record_error(self, *, is_private: bool = False) -> None:
        with self._lock:
            self.total_requests += 1
            self.error_count += 1
            if is_private:
                self.private_requests += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_requests": self.total_requests,
                "cache_hits": self.cache_hits,
                "cache_hit_rate": round(
                    self.cache_hits / self.total_requests, 4
                )
                if self.total_requests
                else 0.0,
                "fallback_count": self.fallback_count,
                "private_requests": self.private_requests,
                "pii_detected_requests": self.pii_detected_requests,
                "error_count": self.error_count,
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "provider_usage": dict(self.provider_usage),
                "language_usage": dict(self.language_usage),
            }
