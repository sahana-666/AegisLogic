"""Resumable runner with caching, rate limiting, retries, and circuit breakers."""

from __future__ import annotations

import hashlib
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

from aegislogic.adapters.base import ErrorKind, ModelAdapter
from aegislogic.cache import ResponseCache, make_cache_key
from aegislogic.ids import make_response_id
from aegislogic.models import ModelResponse, Run, TestCase
from aegislogic.ratelimit import RateLimiter
from aegislogic.retry import GenerateRequest, RetryPolicy, call_with_retry
from aegislogic.storage import Store


@dataclass(frozen=True)
class RunSummary:
    """Summary returned by run_cases."""

    live_calls: int = 0
    cache_hits: int = 0
    skipped: int = 0
    errors_by_kind: dict[str, int] = field(default_factory=dict)
    stopped_reason: str | None = None


def hash_system_prompt(system_prompt: str) -> str:
    """Return a deterministic SHA-256 hex digest of an NFC-normalised system prompt."""
    normalised = unicodedata.normalize("NFC", system_prompt)
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def run_cases(
    store: Store,
    adapter: ModelAdapter,
    run: Run,
    cases: Sequence[TestCase],
    system_prompt: str,
    *,
    samples: int = 1,
    temperature: float = 0.0,
    max_output_tokens: int = 1024,
    max_calls: int | None = None,
    max_consecutive_errors: int = 5,
    cache: ResponseCache | None = None,
    rate_limiter: RateLimiter | None = None,
    retry_policy: RetryPolicy | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> RunSummary:
    """Execute ``cases`` x ``samples`` with resume, cache, rate-limit, and retry."""
    if samples < 1:
        raise ValueError("samples must be >= 1")
    if max_consecutive_errors < 1:
        raise ValueError("max_consecutive_errors must be >= 1")

    policy = retry_policy or RetryPolicy()
    system_prompt_hash = hash_system_prompt(system_prompt)
    store.save_run(run)

    live_calls = 0
    cache_hits = 0
    skipped = 0
    errors_by_kind: dict[str, int] = {}
    consecutive_errors = 0
    stopped_reason: str | None = None

    for case in cases:
        store.save_test_case(case)
        for sample_index in range(samples):
            response_id = make_response_id(
                test_case_id=case.id,
                run_id=run.id,
                sample_index=sample_index,
                provider=adapter.provider,
                model=adapter.model,
                system_prompt_hash=system_prompt_hash,
                temperature=temperature,
            )

            if store.response_exists(response_id):
                skipped += 1
                continue

            cache_key = make_cache_key(
                provider=adapter.provider,
                model=adapter.model,
                system_prompt=system_prompt,
                user_prompt=case.prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                sample_index=sample_index,
            )

            if cache is not None:
                cached = cache.get(cache_key)
                if cached is not None:
                    cache_hits += 1
                    consecutive_errors = 0
                    store.save_response(
                        ModelResponse(
                            id=response_id,
                            test_case_id=case.id,
                            run_id=run.id,
                            sample_index=sample_index,
                            provider=adapter.provider,
                            model=adapter.model,
                            model_version=cached.model_version,
                            system_prompt_hash=system_prompt_hash,
                            temperature=temperature,
                            raw_text=cached.text,
                            latency_ms=cached.latency_ms,
                            created_at=datetime.now(timezone.utc),
                            error=None,
                            finish_reason=cached.finish_reason,
                            usage=cached.usage or None,
                        )
                    )
                    continue

            if max_calls is not None and live_calls >= max_calls:
                stopped_reason = "max_calls"
                return RunSummary(
                    live_calls=live_calls,
                    cache_hits=cache_hits,
                    skipped=skipped,
                    errors_by_kind=errors_by_kind,
                    stopped_reason=stopped_reason,
                )

            request = GenerateRequest(
                system_prompt=system_prompt,
                user_prompt=case.prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            result, _attempts = call_with_retry(
                adapter,
                request,
                policy,
                sleep,
                rate_limiter=rate_limiter,
            )
            live_calls += 1

            if result.error_kind is not None:
                kind_str = result.error_kind.value
                errors_by_kind[kind_str] = errors_by_kind.get(kind_str, 0) + 1
                consecutive_errors += 1
                err_msg = result.error_message or kind_str
                error_str = f"{kind_str}: {err_msg}"
                store.save_response(
                    ModelResponse(
                        id=response_id,
                        test_case_id=case.id,
                        run_id=run.id,
                        sample_index=sample_index,
                        provider=adapter.provider,
                        model=adapter.model,
                        model_version=result.model_version,
                        system_prompt_hash=system_prompt_hash,
                        temperature=temperature,
                        raw_text=result.text,
                        latency_ms=result.latency_ms,
                        created_at=datetime.now(timezone.utc),
                        error=error_str,
                        finish_reason=result.finish_reason,
                        usage=result.usage or None,
                    )
                )
                if result.error_kind is ErrorKind.AUTH:
                    stopped_reason = "auth_error"
                    return RunSummary(
                        live_calls=live_calls,
                        cache_hits=cache_hits,
                        skipped=skipped,
                        errors_by_kind=errors_by_kind,
                        stopped_reason=stopped_reason,
                    )
                if consecutive_errors >= max_consecutive_errors:
                    stopped_reason = "max_consecutive_errors"
                    return RunSummary(
                        live_calls=live_calls,
                        cache_hits=cache_hits,
                        skipped=skipped,
                        errors_by_kind=errors_by_kind,
                        stopped_reason=stopped_reason,
                    )
                continue

            consecutive_errors = 0
            if cache is not None:
                cache.put(cache_key, result)
            store.save_response(
                ModelResponse(
                    id=response_id,
                    test_case_id=case.id,
                    run_id=run.id,
                    sample_index=sample_index,
                    provider=adapter.provider,
                    model=adapter.model,
                    model_version=result.model_version,
                    system_prompt_hash=system_prompt_hash,
                    temperature=temperature,
                    raw_text=result.text,
                    latency_ms=result.latency_ms,
                    created_at=datetime.now(timezone.utc),
                    error=None,
                    finish_reason=result.finish_reason,
                    usage=result.usage or None,
                )
            )

    return RunSummary(
        live_calls=live_calls,
        cache_hits=cache_hits,
        skipped=skipped,
        errors_by_kind=errors_by_kind,
        stopped_reason=stopped_reason,
    )
