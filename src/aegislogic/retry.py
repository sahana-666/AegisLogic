"""Retry logic with exponential backoff, jitter, and total-wait cap."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass

from aegislogic.adapters.base import RETRYABLE_ERROR_KINDS, AdapterResult, ErrorKind, ModelAdapter
from aegislogic.ratelimit import RateLimiter


@dataclass(frozen=True)
class GenerateRequest:
    """Parameters for a single adapter generation call."""

    system_prompt: str
    user_prompt: str
    temperature: float
    max_output_tokens: int


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff policy with a hard cap on total wait time."""

    max_retries: int = 5
    base_delay_s: float = 4.0
    max_total_wait_s: float = 120.0
    jitter_fraction: float = 0.25
    rate_limit_min_wait_s: float = 0.0


def call_with_retry(
    adapter: ModelAdapter,
    request: GenerateRequest,
    policy: RetryPolicy,
    sleep: Callable[[float], None] = time.sleep,
    *,
    rng: random.Random | None = None,
    rate_limiter: RateLimiter | None = None,
) -> tuple[AdapterResult, int]:
    """Call ``adapter.generate`` with retries for retryable errors.

    Returns ``(final_result, attempt_count)``.
    """
    attempts = 0
    total_wait = 0.0
    rand = rng.random if rng is not None else random.random

    while True:
        attempts += 1
        if rate_limiter is not None:
            rate_limiter.wait()

        result = adapter.generate(
            request.system_prompt,
            request.user_prompt,
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
        )

        if result.error_kind is None or result.error_kind not in RETRYABLE_ERROR_KINDS:
            return result, attempts

        if attempts > policy.max_retries:
            return result, attempts

        remaining_budget = policy.max_total_wait_s - total_wait
        if remaining_budget <= 0:
            return result, attempts

        raw_delay = policy.base_delay_s * (2 ** (attempts - 1))
        jitter = raw_delay * policy.jitter_fraction * rand()
        candidate_delay = raw_delay + jitter
        if result.error_kind is ErrorKind.RATE_LIMITED:
            if result.retry_after_s is not None and result.retry_after_s > 0:
                candidate_delay = max(candidate_delay, result.retry_after_s)
            elif policy.rate_limit_min_wait_s > 0:
                candidate_delay = max(candidate_delay, policy.rate_limit_min_wait_s)
        delay = min(candidate_delay, remaining_budget)
        if delay > 0:
            sleep(delay)
            total_wait += delay
