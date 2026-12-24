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
