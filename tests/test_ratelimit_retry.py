from __future__ import annotations

import random

from aegislogic.adapters.base import AdapterResult, ErrorKind
from aegislogic.adapters.fake import FakeAdapter
from aegislogic.ratelimit import RateLimiter
from aegislogic.retry import GenerateRequest, RetryPolicy, call_with_retry


def test_rate_limiter_spacing() -> None:
    now = 100.0
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    limiter = RateLimiter(requests_per_minute=5, clock=fake_clock, sleep=fake_sleep)
    assert limiter.min_interval_s == 12.0

    # First call does not sleep.
    assert limiter.wait() == 0.0
    assert sleeps == []

    # Advance clock by 3s; second call must sleep 9s.
    now += 3.0
    assert limiter.wait() == 9.0
    assert sleeps == [9.0]

    # Advance clock by 15s (> 12s); third call does not sleep.
    now += 15.0
    assert limiter.wait() == 0.0
    assert sleeps == [9.0]


def test_retry_on_unavailable_then_success() -> None:
    adapter = FakeAdapter(
        [
            AdapterResult(error_kind=ErrorKind.UNAVAILABLE, error_message="503"),
            AdapterResult(error_kind=ErrorKind.RATE_LIMITED, error_message="429"),
            AdapterResult(text='{"answer":"ok","decision":"yes"}'),
        ]
    )
    sleeps: list[float] = []
    policy = RetryPolicy(max_retries=5, base_delay_s=2.0, max_total_wait_s=60.0, jitter_fraction=0.0)
    req = GenerateRequest("sys", "user", temperature=0.0, max_output_tokens=1024)

    result, attempts = call_with_retry(adapter, req, policy, sleep=sleeps.append, rng=random.Random(0))
    assert result.ok
    assert result.text == '{"answer":"ok","decision":"yes"}'
    assert attempts == 3
    assert sleeps == [2.0, 4.0]
    assert len(adapter.calls) == 3


def test_non_retryable_not_retried() -> None:
    for kind in (ErrorKind.BAD_REQUEST, ErrorKind.AUTH, ErrorKind.EMPTY, ErrorKind.TRUNCATED):
        adapter = FakeAdapter([AdapterResult(error_kind=kind, error_message="nope")])
        sleeps: list[float] = []
        policy = RetryPolicy(max_retries=5, base_delay_s=4.0, max_total_wait_s=120.0)
        req = GenerateRequest("sys", "user", temperature=0.0, max_output_tokens=1024)

        result, attempts = call_with_retry(adapter, req, policy, sleep=sleeps.append)
        assert result.error_kind is kind
        assert attempts == 1
        assert sleeps == []


def test_total_wait_cap_respected() -> None:
    adapter = FakeAdapter(
        [AdapterResult(error_kind=ErrorKind.UNAVAILABLE, error_message="503") for _ in range(10)]
    )
    sleeps: list[float] = []
    policy = RetryPolicy(max_retries=5, base_delay_s=4.0, max_total_wait_s=10.0, jitter_fraction=0.0)
    req = GenerateRequest("sys", "user", temperature=0.0, max_output_tokens=1024)

    result, attempts = call_with_retry(adapter, req, policy, sleep=sleeps.append)
    assert result.error_kind is ErrorKind.UNAVAILABLE
    assert sum(sleeps) <= 10.0
    assert sleeps == [4.0, 6.0]
    assert attempts == 3
