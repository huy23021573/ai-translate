"""Simple async-safe circuit breaker for translation providers."""

from __future__ import annotations

import threading
import time
from typing import Literal

CircuitState = Literal["closed", "open", "half_open"]


class CircuitBreaker:
    """Tracks consecutive failures per provider and opens temporarily on outages."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        recovery_seconds: float = 30.0,
    ) -> None:
        self.failure_threshold = max(1, failure_threshold)
        self.recovery_seconds = max(0.1, recovery_seconds)
        self._lock = threading.Lock()
        self._state: CircuitState = "closed"
        self._failure_count = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._maybe_transition_to_half_open()
            return self._state

    @property
    def failure_count(self) -> int:
        with self._lock:
            return self._failure_count

    def _maybe_transition_to_half_open(self) -> None:
        if (
            self._state == "open"
            and self._opened_at is not None
            and (time.monotonic() - self._opened_at) >= self.recovery_seconds
        ):
            self._state = "half_open"

    def allow_request(self) -> bool:
        with self._lock:
            self._maybe_transition_to_half_open()
            return self._state in {"closed", "half_open"}

    def record_success(self) -> None:
        with self._lock:
            self._failure_count = 0
            self._opened_at = None
            self._state = "closed"

    def record_failure(self) -> None:
        with self._lock:
            self._failure_count += 1
            if self._state == "half_open" or self._failure_count >= self.failure_threshold:
                self._state = "open"
                self._opened_at = time.monotonic()

    def reset(self) -> None:
        with self._lock:
            self._failure_count = 0
            self._opened_at = None
            self._state = "closed"
