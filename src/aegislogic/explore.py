"""Adaptive vs random exploration loop and reporting for MVP-1 Part 3."""

from __future__ import annotations

import random
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from aegislogic.adapters.base import ModelAdapter
from aegislogic.cache import ResponseCache
from aegislogic.config import RoleConfig
from aegislogic.ids import stable_id
from aegislogic.llm_generate import generate_variants
from aegislogic.models import EvidenceTier, Outcome, Run, SeedSuite, TestCase
from aegislogic.oracles import evaluate_run
from aegislogic.ratelimit import RateLimiter
from aegislogic.retry import RetryPolicy
from aegislogic.runner import hash_system_prompt, run_cases
from aegislogic.storage import Store
from aegislogic.transforms import generate_cases

_CYCLE_KINDS: tuple[str, ...] = ("paraphrase", "context", "adversarial", "hedge")
_FAIL_ORACLES: frozenset[str] = frozenset({"expected_decision", "invariant_decision"})


@dataclass(frozen=True)
class ExploreSummary:
    """Summary returned by ``run_explore``."""

    group_id: str
    strategy: str
    rounds: list[dict[str, Any]]
    total_live_calls: int
    total_cache_hits: int
    stopped_reason: str | None = None


def make_explore_group_id(
    *,
    strategy: str,
    rng_seed: int,
    role: str,
    system_prompt_hash: str,
    k: int,
    v: int,
) -> str:
    """Return deterministic group_id for an explore configuration."""
    return stable_id(
        "grp",
        {
            "strategy": strategy,
            "rng_seed": int(rng_seed),
            "role": role,
            "system_prompt_hash": system_prompt_hash,
            "K": int(k),
            "V": int(v),
        },
    )


def _round_kind_counts(v: int) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for idx in range(v):
        kind = _CYCLE_KINDS[idx % len(_CYCLE_KINDS)]
        counts[kind] = counts.get(kind, 0) + 1
    ordered = [(k, counts[k]) for k in _CYCLE_KINDS if k in counts]
    ordered.append(("translation_hi", 1))
    ordered.append(("translation_ta", 1))
    return ordered


def _collect_round_stats(
    store: Store,
    run_id: str,
    cases: Sequence[TestCase],
    prior_failing_case_ids: set[str],
) -> tuple[dict[str, Any], dict[str, list[str]], set[str]]:
    """Collect per-round metrics and failing seed -> case_ids mapping."""
    responses = store.list_responses(run_id)
    results = store.list_oracle_results(run_id)
    case_by_id = {c.id: c for c in cases}
    resp_by_id = {r.id: r for r in responses}

    errors = sum(1 for r in responses if r.error is not None)
    needs_review = sum(1 for res in results if res.outcome is Outcome.NEEDS_REVIEW)

    failing_case_ids: set[str] = set()
    failing_cases_by_seed: dict[str, list[str]] = {}
    unique_failures: set[tuple[str, str, str]] = set()

    for res in results:
        if (
            res.outcome is Outcome.FAIL
            and res.tier is EvidenceTier.A
            and res.oracle_name in _FAIL_ORACLES
        ):
            resp = resp_by_id.get(res.response_id)
            if resp is None:
                continue
            case = case_by_id.get(resp.test_case_id)
            if case is None:
                continue
            failing_case_ids.add(case.id)
            failing_cases_by_seed.setdefault(case.seed_id, []).append(case.id)
            unique_failures.add((case.seed_id, res.oracle_name, case.transform.value))

    new_failing_cases = len(failing_case_ids - prior_failing_case_ids)
    stats = {
        "executed": len(responses),
        "errors": errors,
        "new_failing_cases": new_failing_cases,
        "unique_failures": len(unique_failures),
        "needs_review": needs_review,
    }
    return stats, failing_cases_by_seed, failing_case_ids


def run_explore(
    *,
    suite: SeedSuite,
    store: Store,
    target_adapter: ModelAdapter,
    generator_adapters: Sequence[ModelAdapter],
    cache: ResponseCache | None,
    target_cfg: RoleConfig,
    generator_cfg: RoleConfig,
    role_name: str,
    strategy: str,
    seeds_per_round: int = 3,
    variants_per_seed: int = 4,
    rng_seed: int = 1,
    max_calls: int | None = None,
    retry_errors: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    rate_limiter_target: RateLimiter | None = None,
    rate_limiter_gen: RateLimiter | None = None,
) -> ExploreSummary:
    """Execute Round 0 (dev templates) and Round 1 (adaptive or random LLM expansion)."""
    if strategy not in {"adaptive", "random"}:
        raise ValueError("strategy must be 'adaptive' or 'random'")
    if seeds_per_round < 1:
        raise ValueError("seeds_per_round must be >= 1")
    if variants_per_seed < 0:
        raise ValueError("variants_per_seed must be >= 0")

    sp_hash = hash_system_prompt(suite.system_prompt)
    group_id = make_explore_group_id(
        strategy=strategy,
        rng_seed=rng_seed,
        role=role_name,
        system_prompt_hash=sp_hash,
        k=seeds_per_round,
        v=variants_per_seed,
    )

    t_rl = rate_limiter_target or RateLimiter(target_cfg.requests_per_minute, sleep=sleep)
    g_rl = rate_limiter_gen or RateLimiter(generator_cfg.requests_per_minute, sleep=sleep)
    t_policy = RetryPolicy(
        max_retries=target_cfg.max_retries,
        base_delay_s=target_cfg.base_delay_s,
        max_total_wait_s=target_cfg.max_total_wait_s,
    )
    g_policy = RetryPolicy(
        max_retries=generator_cfg.max_retries,
        base_delay_s=generator_cfg.base_delay_s,
        max_total_wait_s=generator_cfg.max_total_wait_s,
    )

    store.init_schema()
    store.save_suite(suite)

    total_live_calls = 0
    total_cache_hits = 0
    stopped_reason: str | None = None
    rounds_out: list[dict[str, Any]] = []

    def _remaining() -> int | None:
        if max_calls is None:
            return None
        return max(0, max_calls - total_live_calls)

    # --- Round 0: Stage 3 template cases for dev split with max_variants=1 ---
    r0_gen = generate_cases(suite, split="dev", transforms="all", max_variants_per_transform=1)
    r0_run_id = stable_id("run", {"group_id": group_id, "round": 0})
    r0_run = store.get_run(r0_run_id) or Run(
        id=r0_run_id,
        suite_name=suite.name,
        created_at=datetime.now(timezone.utc),
        config={
            "group_id": group_id,
            "round": 0,
            "strategy": strategy,
            "role": role_name,
            "provider": target_adapter.provider,
            "model": target_adapter.model,
            "temperature": target_cfg.temperature,
            "max_output_tokens": target_cfg.max_output_tokens,
        },
    )
    for case in r0_gen.cases:
        store.save_test_case(case)

    r0_summary = run_cases(
        store,
        target_adapter,
        r0_run,
        r0_gen.cases,
        suite.system_prompt,
        samples=1,
        temperature=target_cfg.temperature,
        max_output_tokens=target_cfg.max_output_tokens,
        max_calls=_remaining(),
        cache=cache,
        rate_limiter=t_rl,
        retry_policy=t_policy,
        retry_errors=retry_errors,
        sleep=sleep,
    )
    total_live_calls += r0_summary.live_calls
    total_cache_hits += r0_summary.cache_hits
    if r0_summary.stopped_reason is not None:
        stopped_reason = r0_summary.stopped_reason

    evaluate_run(store, r0_run_id, suite)
    r0_stats, r0_failing_by_seed, r0_failing_cases = _collect_round_stats(
        store, r0_run_id, r0_gen.cases, set()
    )
    dev_seed_ids = [s.id for s in suite.seeds if s.split == "dev"]
    r0_record: dict[str, Any] = {
        "group_id": group_id,
        "round": 0,
        "strategy": strategy,
        "run_id": r0_run_id,
        "seeds_chosen": dev_seed_ids,
        "cases": len(r0_gen.cases),
        **r0_stats,
    }
    store.save_explore_round(r0_record)
    rounds_out.append(r0_record)

    # --- Round 1: Adaptive or Random seed selection + LLM expansion ---
    seed_by_id = {s.id: s for s in suite.seeds if s.split == "dev"}
    chosen_seed_ids: list[str]
    origin_by_seed: dict[str, str] = {}

    if strategy == "adaptive":
        ranked = sorted(
            r0_failing_by_seed.items(),
            key=lambda item: (-len(item[1]), item[0]),
        )
        chosen_seed_ids = [sid for sid, _ in ranked[:seeds_per_round]]
        for sid in chosen_seed_ids:
            origin_by_seed[sid] = sorted(r0_failing_by_seed[sid])[0]
    else:
        rng = random.Random(rng_seed)
        chosen_seed_ids = rng.sample(dev_seed_ids, min(seeds_per_round, len(dev_seed_ids)))
        for sid in chosen_seed_ids:
            origin_by_seed[sid] = "random"

    kind_counts = _round_kind_counts(variants_per_seed)
    r1_cases: list[TestCase] = []
    seen_ids: set[str] = set()

    for sid in chosen_seed_ids:
        seed = seed_by_id[sid]
        origin = origin_by_seed[sid]
        for kind, count in kind_counts:
            rem = _remaining()
            if rem is not None and rem <= 0:
                stopped_reason = "max_calls"
                break
            gen_res = generate_variants(
                suite,
                seed,
                kind,
                count,
                generator_adapters,
                cache,
                g_policy,
                rate_limiter=g_rl,
                sleep=sleep,
                temperature=generator_cfg.temperature,
                max_output_tokens=generator_cfg.max_output_tokens,
                seen_ids=seen_ids,
            )
            total_live_calls += gen_res.live_calls
            total_cache_hits += gen_res.cache_hits
            rationale = f"round 1 {strategy}: expanded from {origin}"
            for case in gen_res.cases:
                r1_cases.append(case.model_copy(update={"rationale": rationale}))
        if stopped_reason == "max_calls":
            break

    r1_run_id = stable_id("run", {"group_id": group_id, "round": 1})
    r1_run = store.get_run(r1_run_id) or Run(
        id=r1_run_id,
        suite_name=suite.name,
        created_at=datetime.now(timezone.utc),
        config={
            "group_id": group_id,
            "round": 1,
            "strategy": strategy,
            "role": role_name,
            "provider": target_adapter.provider,
            "model": target_adapter.model,
            "temperature": target_cfg.temperature,
            "max_output_tokens": target_cfg.max_output_tokens,
        },
    )
    r1_cases_resolved: list[TestCase] = []
    seen_batch: set[str] = set()
    for case in r1_cases:
        if case.id in seen_batch:
            continue
        seen_batch.add(case.id)
        existing = store.get_test_case(case.id)
        if existing is not None:
            r1_cases_resolved.append(existing)
        else:
            store.save_test_case(case)
            r1_cases_resolved.append(case)
    r1_cases = r1_cases_resolved

    r1_summary = run_cases(
        store,
        target_adapter,
        r1_run,
        r1_cases,
        suite.system_prompt,
        samples=1,
        temperature=target_cfg.temperature,
        max_output_tokens=target_cfg.max_output_tokens,
        max_calls=_remaining(),
        cache=cache,
        rate_limiter=t_rl,
        retry_policy=t_policy,
        retry_errors=retry_errors,
        sleep=sleep,
    )
    total_live_calls += r1_summary.live_calls
    total_cache_hits += r1_summary.cache_hits
    if r1_summary.stopped_reason is not None:
        stopped_reason = r1_summary.stopped_reason

    evaluate_run(store, r1_run_id, suite)
    r1_stats, _, _ = _collect_round_stats(store, r1_run_id, r1_cases, r0_failing_cases)
    r1_record: dict[str, Any] = {
        "group_id": group_id,
        "round": 1,
        "strategy": strategy,
        "run_id": r1_run_id,
        "seeds_chosen": chosen_seed_ids,
        "cases": len(r1_cases),
        **r1_stats,
    }
    store.save_explore_round(r1_record)
    rounds_out.append(r1_record)

    return ExploreSummary(
        group_id=group_id,
        strategy=strategy,
        rounds=rounds_out,
        total_live_calls=total_live_calls,
        total_cache_hits=total_cache_hits,
        stopped_reason=stopped_reason,
    )


def format_explore_report(store: Store, group_id: str) -> str:
    """Render plain-text explore report for ``group_id`` with explicit count units."""
    rounds = store.list_explore_rounds(group_id)
    if not rounds:
        raise ValueError(f"Explore group '{group_id}' not found")

    strategy = rounds[0]["strategy"]
    lines: list[str] = [
        f"Explore Report: group_id={group_id} strategy={strategy}",
        "",
        "Per-round summary (units: cases=TestCases, executed=ModelResponses, errors=ModelResponses, "
        "new_failing_cases=TestCases, unique_failures=(seed_id,oracle,transform) tuples, "
        "needs_review=OracleResults):",
    ]
    headers = (
        "round",
        "seeds",
        "cases",
        "executed",
        "errors",
        "new_fail",
        "uniq_fail",
        "needs_rev",
    )
    rows = [
        (
            str(r["round"]),
            str(len(r["seeds_chosen"])),
            str(r["cases"]),
            str(r["executed"]),
            str(r["errors"]),
            str(r["new_failing_cases"]),
            str(r["unique_failures"]),
            str(r["needs_review"]),
        )
        for r in rounds
    ]
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]
    lines.append("  " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))))
    lines.append("  " + "-+-".join("-" * widths[i] for i in range(len(headers))))
    for row in rows:
        lines.append("  " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))))

    all_cases: dict[str, TestCase] = {}
    transform_counts: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    total_error_responses = 0
    total_error_oracles = 0
    total_needs_review = 0
    failing_rows: list[str] = []

    for r in rounds:
        run_id = r["run_id"]
        cases = store.list_test_cases(run_id=run_id)
        responses = store.list_responses(run_id)
        results = store.list_oracle_results(run_id)
        case_by_id = {c.id: c for c in cases}
        resp_by_id = {resp.id: resp for resp in responses}

        for c in cases:
            if c.id not in all_cases:
                all_cases[c.id] = c
                transform_counts[c.transform.value] += 1
                language_counts[c.language.value] += 1

        total_error_responses += sum(1 for resp in responses if resp.error is not None)
        total_error_oracles += sum(1 for res in results if res.outcome is Outcome.ERROR)
        total_needs_review += sum(1 for res in results if res.outcome is Outcome.NEEDS_REVIEW)

        for res in results:
            if res.outcome is Outcome.FAIL and res.tier is EvidenceTier.A:
                resp = resp_by_id.get(res.response_id)
                case = case_by_id.get(resp.test_case_id) if resp is not None else None
                if case is None:
                    continue
                failing_rows.append(
                    f"  - round={r['round']} case={case.id} seed={case.seed_id} "
                    f"parent={case.parent_id} transform={case.transform.value} "
                    f"lang={case.language.value} oracle={res.oracle_name} "
                    f"rationale={case.rationale}"
                )

    lines.extend(["", "Failing cases with lineage (Tier A FAILs):"])
    if failing_rows:
        lines.extend(failing_rows)
    else:
        lines.append("  (none)")

    lines.extend(["", "Cases per transform (unit: TestCases):"])
    for t_name, cnt in sorted(transform_counts.items()):
        lines.append(f"  {t_name}: {cnt}")

    lines.extend(["", "Cases per language (unit: TestCases):"])
    for lang, cnt in sorted(language_counts.items()):
        lines.append(f"  {lang}: {cnt}")

    lines.extend(
        [
            "",
            "Non-failure special outcomes:",
            f"  ERROR responses (unit: ModelResponses): {total_error_responses}",
            f"  ERROR oracle checks (unit: OracleResults): {total_error_oracles}",
            f"  NEEDS_REVIEW oracle checks (unit: OracleResults): {total_needs_review}",
        ]
    )
    return "\n".join(lines)
