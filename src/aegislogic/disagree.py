"""Semantic disagreement (Tier C) sampling, clustering, and reporting."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from aegislogic.adapters.base import ModelAdapter
from aegislogic.cache import ResponseCache
from aegislogic.config import RoleConfig
from aegislogic.embeddings import (
    SEMANTIC_SIMILARITY_THRESHOLD,
    Embedder,
    greedy_cosine_clusters,
)
from aegislogic.ids import make_oracle_result_id, stable_id
from aegislogic.models import (
    Decision,
    EvidenceTier,
    OracleResult,
    Outcome,
    Run,
    SeedSuite,
    TestCase,
    TransformKind,
)
from aegislogic.parsing import parse_decision
from aegislogic.ratelimit import RateLimiter
from aegislogic.retry import RetryPolicy
from aegislogic.runner import run_cases
from aegislogic.storage import Store

SEMANTIC_DISAGREEMENT_ORACLE = "semantic_disagreement"
SEMANTIC_DISAGREEMENT_VERSION = "1.0"
MIN_PARSED_SAMPLES = 3
VALID_SCOPES = ("originals", "failing", "all")


@dataclass(frozen=True)
class DisagreeSummary:
    """Summary returned by ``run_disagree``."""

    group_id: str
    run_id: str
    scope: str
    cases_selected: int
    cases_evaluated: int
    needs_review: int
    inconclusive: int
    passed: int
    live_calls: int
    cache_hits: int
    skipped: int
    stopped_reason: str | None = None


def normalized_entropy_base3(distribution: dict[str, int]) -> float:
    """Return Shannon entropy over {yes, no, unknown} normalized to [0, 1] using base 3."""
    total = sum(distribution.values())
    if total <= 0:
        return 0.0
    log3 = math.log(3.0)
    entropy = 0.0
    for count in distribution.values():
        if count > 0:
            p = count / total
            entropy -= p * (math.log(p) / log3)
    return max(0.0, min(1.0, entropy))


def _select_cases_for_scope(
    store: Store,
    group_id: str,
    scope: str,
) -> list[TestCase]:
    if scope not in VALID_SCOPES:
        raise ValueError(f"Invalid scope '{scope}'; expected one of {VALID_SCOPES}")

    rounds = store.list_explore_rounds(group_id)
    if not rounds:
        raise ValueError(f"Explore group '{group_id}' not found")

    all_cases: list[TestCase] = []
    seen_ids: set[str] = set()
    failing_case_ids: set[str] = set()

    for rnd in rounds:
        run_id = rnd["run_id"]
        cases = store.list_test_cases(run_id=run_id)
        for c in cases:
            if c.id not in seen_ids:
                seen_ids.add(c.id)
                all_cases.append(c)

        if scope == "failing":
            responses = store.list_responses(run_id)
            resp_by_id = {r.id: r for r in responses}
            for res in store.list_oracle_results(run_id):
                if res.outcome is Outcome.FAIL and res.tier is EvidenceTier.A:
                    resp = resp_by_id.get(res.response_id)
                    if resp is not None:
                        failing_case_ids.add(resp.test_case_id)

    # Exclude rejected cases if review helper is available on Store.
    get_review = getattr(store, "effective_review_status", None)

    def _not_rejected(case: TestCase) -> bool:
        status = get_review(case) if get_review is not None else case.review_status
        return status != "rejected"

    if scope == "originals":
        return [c for c in all_cases if c.transform is TransformKind.ORIGINAL and _not_rejected(c)]
    if scope == "failing":
        return [c for c in all_cases if c.id in failing_case_ids and _not_rejected(c)]
    return [c for c in all_cases if _not_rejected(c)]


def run_disagree(
    *,
    suite: SeedSuite,
    store: Store,
    adapter: ModelAdapter,
    role_cfg: RoleConfig,
    role_name: str,
    group_id: str,
    cache: ResponseCache | None,
    embedder: Embedder | None = None,
    scope: str = "originals",
    samples: int = 5,
    temperature: float = 0.5,
    max_calls: int | None = None,
    retry_errors: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    rate_limiter: RateLimiter | None = None,
) -> DisagreeSummary:
    """Sample ``samples`` completions per case (sample_index 1..samples) and record Tier C semantic disagreement."""
    if samples < 1:
        raise ValueError("samples must be >= 1")

    store.init_schema()
    store.save_suite(suite)

    cases = _select_cases_for_scope(store, group_id, scope)

    # Reuse the exact same run_id formula as diagnose so stored diagnose reruns
    # (sample_index 1..samples) are automatically reused without extra live calls.
    diag_run_id = stable_id(
        "diag",
        {
            "group_id": group_id,
            "role": role_name,
            "provider": adapter.provider,
            "model": adapter.model,
            "temperature": float(temperature),
            "reruns": int(samples),
        },
    )

    if not cases:
        return DisagreeSummary(
            group_id=group_id,
            run_id=diag_run_id,
            scope=scope,
            cases_selected=0,
            cases_evaluated=0,
            needs_review=0,
            inconclusive=0,
            passed=0,
            live_calls=0,
            cache_hits=0,
            skipped=0,
            stopped_reason=None,
        )

    diag_run = store.get_run(diag_run_id) or Run(
        id=diag_run_id,
        suite_name=suite.name,
        created_at=datetime.now(timezone.utc),
        config={
            "group_id": group_id,
            "kind": "diagnose",
            "role": role_name,
            "provider": adapter.provider,
            "model": adapter.model,
            "temperature": float(temperature),
            "max_output_tokens": role_cfg.max_output_tokens,
            "reruns": int(samples),
        },
    )

    rl = rate_limiter or RateLimiter(role_cfg.requests_per_minute, sleep=sleep)
    policy = RetryPolicy(
        max_retries=role_cfg.max_retries,
        base_delay_s=role_cfg.base_delay_s,
        max_total_wait_s=role_cfg.max_total_wait_s,
    )
    run_summary = run_cases(
        store,
        adapter,
        diag_run,
        cases,
        suite.system_prompt,
        samples=samples,
        temperature=temperature,
        max_output_tokens=role_cfg.max_output_tokens,
        max_calls=max_calls,
        cache=cache,
        rate_limiter=rl,
        retry_policy=policy,
        retry_errors=retry_errors,
        sleep=sleep,
        sample_indices=list(range(1, samples + 1)),
    )

    all_responses = store.list_responses(diag_run_id)
    resps_by_case: dict[str, list[Any]] = {}
    for resp in all_responses:
        if 1 <= resp.sample_index <= samples:
            resps_by_case.setdefault(resp.test_case_id, []).append(resp)

    cases_evaluated = 0
    needs_review_count = 0
    inconclusive_count = 0
    passed_count = 0

    for case in cases:
        case_resps = sorted(resps_by_case.get(case.id, []), key=lambda r: r.sample_index)
        if not case_resps:
            continue

        parsed_samples: list[tuple[Any, Decision, str]] = []
        sample_records: list[dict[str, Any]] = []
        for resp in case_resps:
            if resp.error is not None:
                sample_records.append(
                    {
                        "sample_index": resp.sample_index,
                        "status": "error",
                        "error": resp.error,
                    }
                )
                continue
            parsed = parse_decision(resp.raw_text)
            if not parsed.ok or parsed.decision is None or parsed.answer is None:
                sample_records.append(
                    {
                        "sample_index": resp.sample_index,
                        "status": "malformed",
                        "problem": parsed.problem,
                    }
                )
                continue
            parsed_samples.append((resp, parsed.decision, parsed.answer))
            sample_records.append(
                {
                    "sample_index": resp.sample_index,
                    "status": "ok",
                    "decision": parsed.decision.value,
                    "answer": parsed.answer,
                }
            )

        anchor_resp = parsed_samples[0][0] if parsed_samples else case_resps[0]

        if len(parsed_samples) < MIN_PARSED_SAMPLES:
            outcome = Outcome.INCONCLUSIVE
            tier = None
            flag = "inconclusive"
            explanation = (
                f"Only {len(parsed_samples)}/{len(case_resps)} successful parsed samples "
                f"(minimum {MIN_PARSED_SAMPLES} required)."
            )
            evidence: dict[str, Any] = {
                "group_id": group_id,
                "case_id": case.id,
                "run_id": diag_run_id,
                "scope": scope,
                "samples_requested": samples,
                "samples_total": len(case_resps),
                "samples_parsed": len(parsed_samples),
                "distribution": {"yes": 0, "no": 0, "unknown": 0},
                "normalized_entropy": None,
                "clustering_available": False,
                "cluster_count": None,
                "clusters": [],
                "threshold": SEMANTIC_SIMILARITY_THRESHOLD,
                "flag": flag,
                "samples": sample_records,
            }
            inconclusive_count += 1
        else:
            distribution = {
                Decision.YES.value: 0,
                Decision.NO.value: 0,
                Decision.UNKNOWN.value: 0,
            }
            answers: list[str] = []
            for _resp, dec, ans in parsed_samples:
                distribution[dec.value] += 1
                answers.append(ans)

            entropy = normalized_entropy_base3(distribution)
            num_classes = sum(1 for v in distribution.values() if v > 0)

            clustering_available = False
            clusters: list[list[int]] = []
            cluster_count: int | None = None
            embed_error: str | None = None

            if embedder is not None:
                embed_res = embedder.embed(answers)
                if embed_res.ok and len(embed_res.vectors) == len(answers):
                    clusters = greedy_cosine_clusters(
                        embed_res.vectors,
                        threshold=SEMANTIC_SIMILARITY_THRESHOLD,
                    )
                    clustering_available = True
                    cluster_count = len(clusters)
                else:
                    embed_error = embed_res.error_message or (
                        embed_res.error_kind.value if embed_res.error_kind else "unavailable"
                    )
            else:
                embed_error = "embedder_unavailable"

            if num_classes >= 2:
                outcome = Outcome.NEEDS_REVIEW
                tier = EvidenceTier.C
                flag = "decision_disagreement"
                explanation = (
                    f"Decision disagreement across {len(parsed_samples)} samples: "
                    f"{distribution} (entropy={entropy:.3f})."
                )
                needs_review_count += 1
            else:
                outcome = Outcome.PASS
                tier = None
                if clustering_available and cluster_count is not None and cluster_count >= 2:
                    flag = "explanation_variation"
                    explanation = (
                        f"Consistent decision ({next(k for k, v in distribution.items() if v > 0)}) "
                        f"with explanation variation across {cluster_count} semantic clusters."
                    )
                else:
                    flag = "consistent"
                    explanation = (
                        f"Consistent decision ({next(k for k, v in distribution.items() if v > 0)}) "
                        f"across {len(parsed_samples)} samples."
                    )
                passed_count += 1

            evidence = {
                "group_id": group_id,
                "case_id": case.id,
                "run_id": diag_run_id,
                "scope": scope,
                "samples_requested": samples,
                "samples_total": len(case_resps),
                "samples_parsed": len(parsed_samples),
                "distribution": distribution,
                "normalized_entropy": round(entropy, 6),
                "clustering_available": clustering_available,
                "cluster_count": cluster_count,
                "clusters": clusters,
                "threshold": SEMANTIC_SIMILARITY_THRESHOLD,
                "flag": flag,
                "tier": "C" if tier is EvidenceTier.C else None,
                "samples": sample_records,
            }
            if embed_error is not None:
                evidence["embed_error"] = embed_error

        result_id = make_oracle_result_id(
            response_id=anchor_resp.id,
            property_id=case.property_id,
            oracle_name=SEMANTIC_DISAGREEMENT_ORACLE,
            oracle_version=SEMANTIC_DISAGREEMENT_VERSION,
            outcome=outcome.value,
            evidence=evidence,
        )
        # Remove any prior semantic_disagreement result for this (group_id, case_id) before saving
        with store.connection:
            store.connection.execute(
                "DELETE FROM oracle_results WHERE oracle_name = ? AND response_id IN "
                "(SELECT id FROM model_responses WHERE run_id = ? AND test_case_id = ?)",
                (SEMANTIC_DISAGREEMENT_ORACLE, diag_run_id, case.id),
            )
        oracle_res = OracleResult(
            id=result_id,
            response_id=anchor_resp.id,
            property_id=case.property_id,
            oracle_name=SEMANTIC_DISAGREEMENT_ORACLE,
            oracle_version=SEMANTIC_DISAGREEMENT_VERSION,
            outcome=outcome,
            tier=tier,
            evidence=evidence,
            explanation=explanation,
        )
        store.upsert_oracle_result(oracle_res)
        cases_evaluated += 1

    return DisagreeSummary(
        group_id=group_id,
        run_id=diag_run_id,
        scope=scope,
        cases_selected=len(cases),
        cases_evaluated=cases_evaluated,
        needs_review=needs_review_count,
        inconclusive=inconclusive_count,
        passed=passed_count,
        live_calls=run_summary.live_calls,
        cache_hits=run_summary.cache_hits,
        skipped=run_summary.skipped,
        stopped_reason=run_summary.stopped_reason,
    )


def _explore_case_status(store: Store, group_id: str) -> dict[str, tuple[str, str | None]]:
    """Return {case_id: (status, original_decision)} from temperature-0 explore rounds.

    status is one of 'FAIL', 'PASS', or 'OTHER'.
    """
    rounds = store.list_explore_rounds(group_id)
    case_outcomes: dict[str, list[OracleResult]] = {}
    case_decisions: dict[str, str | None] = {}

    for rnd in rounds:
        run_id = rnd["run_id"]
        responses = store.list_responses(run_id)
        resp_by_id = {r.id: r for r in responses}
        for resp in responses:
            if resp.error is None:
                parsed = parse_decision(resp.raw_text)
                if parsed.ok and parsed.decision is not None:
                    case_decisions[resp.test_case_id] = parsed.decision.value
        for res in store.list_oracle_results(run_id):
            resp = resp_by_id.get(res.response_id)
            if resp is None:
                continue
            case_outcomes.setdefault(resp.test_case_id, []).append(res)

    status_map: dict[str, tuple[str, str | None]] = {}
    for case_id, results in case_outcomes.items():
        if any(r.outcome is Outcome.FAIL and r.tier is EvidenceTier.A for r in results):
            status = "FAIL"
        elif any(r.outcome is Outcome.PASS for r in results) and not any(
            r.outcome in {Outcome.FAIL, Outcome.ERROR} for r in results
        ):
            status = "PASS"
        else:
            status = "OTHER"
        status_map[case_id] = (status, case_decisions.get(case_id))
    return status_map


def format_disagree_report(store: Store, group_id: str) -> str:
    """Format a plain-text semantic disagreement report for ``group_id``."""
    rounds = store.list_explore_rounds(group_id)
    if not rounds:
        raise ValueError(f"Explore group '{group_id}' not found")

    all_results = store.list_oracle_results_by_name(SEMANTIC_DISAGREEMENT_ORACLE)
    group_results = [r for r in all_results if r.evidence.get("group_id") == group_id]
    if not group_results:
        raise ValueError(f"No semantic disagreement results found for group '{group_id}'")

    orig_status = _explore_case_status(store, group_id)

    lines: list[str] = [
        f"Semantic Disagreement Report: {group_id}",
        f"Cases evaluated: {len(group_results)}",
        "",
        "Per-case summary:",
    ]

    fail_disagree_yes = 0
    fail_disagree_no = 0
    pass_disagree_yes = 0
    pass_disagree_no = 0
    consistently_wrong: list[tuple[str, str, str | None]] = []

    for res in group_results:
        ev = dict(res.evidence)
        case_id = str(ev.get("case_id", ""))
        case = store.get_test_case(case_id)
        seed_id = case.seed_id if case is not None else "unknown"
        transform = case.transform.value if case is not None else "unknown"
        dist = dict(ev.get("distribution", {}))
        entropy = ev.get("normalized_entropy")
        entropy_str = f"{entropy:.3f}" if isinstance(entropy, (int, float)) else "n/a"
        clustering_avail = bool(ev.get("clustering_available", False))
        cluster_count = ev.get("cluster_count")
        clusters_str = str(cluster_count) if clustering_avail and cluster_count is not None else "unavailable"
        flag = str(ev.get("flag", res.outcome.value))
        samples_parsed = ev.get("samples_parsed", 0)
        samples_total = ev.get("samples_total", 0)
        sample_decs = [
            s.get("decision", s.get("status", "?"))
            for s in ev.get("samples", [])
        ]

        t0_status, t0_dec = orig_status.get(case_id, ("OTHER", None))
        lines.append(
            f"  - {case_id} (seed={seed_id}, transform={transform}, t0={t0_status}): "
            f"samples={samples_parsed}/{samples_total} {sample_decs} "
            f"dist={dist} entropy={entropy_str} clusters={clusters_str} "
            f"flag={flag} outcome={res.outcome.value}"
        )

        if res.outcome is not Outcome.INCONCLUSIVE and t0_status in {"FAIL", "PASS"}:
            disagree_yes = flag == "decision_disagreement"
            if t0_status == "FAIL":
                if disagree_yes:
                    fail_disagree_yes += 1
                else:
                    fail_disagree_no += 1
                    consistently_wrong.append((case_id, seed_id, t0_dec))
            elif t0_status == "PASS":
                if disagree_yes:
                    pass_disagree_yes += 1
                else:
                    pass_disagree_no += 1

    fail_total = fail_disagree_yes + fail_disagree_no
    pass_total = pass_disagree_yes + pass_disagree_no
    yes_total = fail_disagree_yes + pass_disagree_yes
    no_total = fail_disagree_no + pass_disagree_no
    grand_total = fail_total + pass_total

    lines.extend(
        [
            "",
            "2x2 Table (t0 original FAIL/PASS vs decision disagreement yes/no):",
            f"  t0=FAIL | disagree=yes: {fail_disagree_yes}/{fail_total or 0} | disagree=no: {fail_disagree_no}/{fail_total or 0} | total={fail_total}/{grand_total}",
            f"  t0=PASS | disagree=yes: {pass_disagree_yes}/{pass_total or 0} | disagree=no: {pass_disagree_no}/{pass_total or 0} | total={pass_total}/{grand_total}",
            f"  col_tot | disagree=yes: {yes_total}/{grand_total} | disagree=no: {no_total}/{grand_total} | N={grand_total}",
            "",
            f"Consistently wrong cases (t0=FAIL, disagreement=no): {len(consistently_wrong)}",
        ]
    )
    for case_id, seed_id, t0_dec in consistently_wrong:
        lines.append(f"  - {case_id} (seed={seed_id}, t0_decision={t0_dec})")

    lines.extend(
        [
            "",
            "A model that is consistently wrong shows no disagreement, so this signal complements the oracles and never replaces them.",
        ]
    )
    return "\n".join(lines)
