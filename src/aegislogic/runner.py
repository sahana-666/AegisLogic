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
from aegislogic.ratelimit import ModelCooldownTracker, RateLimiter
from aegislogic.retry import GenerateRequest, RetryPolicy, call_with_retry
from aegislogic.storage import Store


@dataclass(frozen=True)
class RunSummary:
    """Summary returned by run_cases."""

    live_calls: int = 0
    cache_hits: int = 0
    skipped: int = 0
    retried: int = 0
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
    retry_errors: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    sample_indices: Sequence[int] | None = None,
    fallback_adapter: ModelAdapter | None = None,
    cooldown_tracker: ModelCooldownTracker | None = None,
) -> RunSummary:
    """Execute ``cases`` x ``samples`` with resume, cache, rate-limit, and retry."""
    if samples < 1:
        raise ValueError("samples must be >= 1")
    if max_consecutive_errors < 1:
        raise ValueError("max_consecutive_errors must be >= 1")

    policy = retry_policy or RetryPolicy(rate_limit_min_wait_s=20.0)
    tracker = cooldown_tracker or ModelCooldownTracker()
    system_prompt_hash = hash_system_prompt(system_prompt)
    store.save_run(run)

    live_calls = 0
    cache_hits = 0
    skipped = 0
    retried = 0
    errors_by_kind: dict[str, int] = {}
    consecutive_errors = 0
    stopped_reason: str | None = None

    def _summary(reason: str | None) -> RunSummary:
        return RunSummary(
            live_calls=live_calls,
            cache_hits=cache_hits,
            skipped=skipped,
            retried=retried,
            errors_by_kind=errors_by_kind,
            stopped_reason=reason,
        )

    indices = list(sample_indices) if sample_indices is not None else list(range(samples))

    for case in cases:
        store.save_test_case(case)
        if store.effective_review_status(case) == "rejected":
            skipped += len(indices)
            continue
        for sample_index in indices:
            # Select active adapter (primary, or fallback if primary is cooling down).
            candidates = [adapter] + ([fallback_adapter] if fallback_adapter is not None else [])
            active_adapter: ModelAdapter | None = None
            for cand in candidates:
                if not tracker.is_cooling_down(cand.model):
                    active_adapter = cand
                    break

            # If primary already completed this (case, run, sample), skip before checking cooldown.
            primary_resp_id = make_response_id(
                test_case_id=case.id,
                run_id=run.id,
                sample_index=sample_index,
                provider=adapter.provider,
                model=adapter.model,
                system_prompt_hash=system_prompt_hash,
                temperature=temperature,
            )
            primary_existing = store.get_response(primary_resp_id)
            if primary_existing is not None and (not retry_errors or primary_existing.error is None):
                skipped += 1
                continue

            if active_adapter is None:
                return _summary("rate_limited_cooldown")

            response_id = make_response_id(
                test_case_id=case.id,
                run_id=run.id,
                sample_index=sample_index,
                provider=active_adapter.provider,
                model=active_adapter.model,
                system_prompt_hash=system_prompt_hash,
                temperature=temperature,
            )

            existing = store.get_response(response_id)
            is_retry = False
            if existing is not None:
                if not retry_errors or existing.error is None:
                    skipped += 1
                    continue
                is_retry = True

            cache_key = make_cache_key(
                provider=active_adapter.provider,
                model=active_adapter.model,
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
                    resp = ModelResponse(
                        id=response_id,
                        test_case_id=case.id,
                        run_id=run.id,
                        sample_index=sample_index,
                        provider=active_adapter.provider,
                        model=active_adapter.model,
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
                    if is_retry:
                        store.replace_error_response(resp)
                        retried += 1
                    else:
                        store.save_response(resp)
                    continue

            if max_calls is not None and live_calls >= max_calls:
                return _summary("max_calls")

            request = GenerateRequest(
                system_prompt=system_prompt,
                user_prompt=case.prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            result, _attempts = call_with_retry(
                active_adapter,
                request,
                policy,
                sleep,
                rate_limiter=rate_limiter,
            )
            live_calls += 1
            tracker.record(active_adapter.model, result.error_kind is ErrorKind.RATE_LIMITED)

            if result.error_kind is not None:
                kind_str = result.error_kind.value
                errors_by_kind[kind_str] = errors_by_kind.get(kind_str, 0) + 1
                consecutive_errors += 1
                if not is_retry:
                    err_msg = result.error_message or kind_str
                    error_str = f"{kind_str}: {err_msg}"
                    store.save_response(
                        ModelResponse(
                            id=response_id,
                            test_case_id=case.id,
                            run_id=run.id,
                            sample_index=sample_index,
                            provider=active_adapter.provider,
                            model=active_adapter.model,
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
                    return _summary("auth_error")
                if all(tracker.is_cooling_down(c.model) for c in candidates):
                    return _summary("rate_limited_cooldown")
                if consecutive_errors >= max_consecutive_errors:
                    return _summary("max_consecutive_errors")
                continue

            consecutive_errors = 0
            if cache is not None:
                cache.put(cache_key, result)
            resp = ModelResponse(
                id=response_id,
                test_case_id=case.id,
                run_id=run.id,
                sample_index=sample_index,
                provider=active_adapter.provider,
                model=active_adapter.model,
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
            if is_retry:
                store.replace_error_response(resp)
                retried += 1
            else:
                store.save_response(resp)

    return _summary(stopped_reason)
