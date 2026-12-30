"""Minimum-interval rate limiter with injectable clock and sleep."""

from __future__ import annotations

import time
from collections.abc import Callable


class RateLimiter:
    """Enforces a minimum interval between consecutive calls."""

    def __init__(
        self,
        requests_per_minute: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be > 0")
        self.requests_per_minute = requests_per_minute
        self.min_interval_s = 60.0 / requests_per_minute
        self._clock = clock
        self._sleep = sleep
        self._last_call: float | None = None

    def wait(self) -> float:
        """Sleep if needed to respect the minimum interval. Returns seconds slept."""
        slept = 0.0
        now = self._clock()
        if self._last_call is not None:
            remaining = self.min_interval_s - (now - self._last_call)
            if remaining > 0:
                self._sleep(remaining)
                slept = remaining
                now = self._clock()
        self._last_call = now
        return slept


class ModelCooldownTracker:
    """Tracks consecutive rate_limited errors per model and enforces a 90s cooldown."""

    def __init__(
        self,
        *,
        threshold: int = 3,
        cooldown_s: float = 90.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._consecutive: dict[str, int] = {}
        self._cooldown_until: dict[str, float] = {}

    def is_cooling_down(self, model: str) -> bool:
        until = self._cooldown_until.get(model)
        if until is None:
            return False
        if self._clock() < until:
            return True
        self._cooldown_until.pop(model, None)
        self._consecutive[model] = 0
        return False

    def record(self, model: str, is_rate_limited: bool) -> bool:
        """Record a call outcome. Returns True if ``model`` just entered cooldown."""
        if not is_rate_limited:
            self._consecutive[model] = 0
            return False
        count = self._consecutive.get(model, 0) + 1
        self._consecutive[model] = count
        if count >= self.threshold:
            self._cooldown_until[model] = self._clock() + self.cooldown_s
            return True
        return False
