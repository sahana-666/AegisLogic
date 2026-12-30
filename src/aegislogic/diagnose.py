"""Diagnosis, reproduction reruns, and failure fingerprinting."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from aegislogic.adapters.base import ModelAdapter
from aegislogic.cache import ResponseCache
from aegislogic.config import RoleConfig
from aegislogic.ids import canonical_json, stable_id
from aegislogic.models import EvidenceTier, OracleResult, Outcome, Relation, Run, SeedSuite, TestCase
from aegislogic.oracles import evaluate_run
from aegislogic.ratelimit import RateLimiter
from aegislogic.retry import RetryPolicy
from aegislogic.runner import run_cases
from aegislogic.storage import Store


@dataclass(frozen=True)
class DiagnoseSummary:
    """Summary returned by ``run_diagnose``."""

    group_id: str
    diagnose_run_id: str
    failing_cases_checked: int
    fingerprints_saved: int
    live_calls: int
    cache_hits: int
    stopped_reason: str | None = None


def _seed_kind(seed_id: str) -> str:
    if seed_id.startswith("seed_hedge_") or seed_id == "seed_vague_amounts":
        return "hedged"
    return "definite"


def _classify_reproduction(fail_count: int, reruns: int) -> str:
    threshold = max(1, (reruns + 1) // 2)
    if fail_count >= threshold:
        return "reproduced"
    if fail_count >= 1:
        return "flaky"
    return "not_reproduced"


def _severity_for(expected: str, observed: str) -> str:
    if observed == "yes" and expected in {"no", "unknown"}:
        return "high"
    return "medium"


def _build_fingerprint_key(
    case: TestCase,
    suite: SeedSuite,
    oracle_result: OracleResult,
) -> tuple[str, dict[str, str]]:
    """Return (fingerprint_kind, key_dict) for wrong-answer or instability failures."""
    seed_by_id = {s.id: s for s in suite.seeds}
    seed = seed_by_id.get(case.seed_id)
    evidence = dict(oracle_result.evidence)
    seed_kind = _seed_kind(case.seed_id)
    observed = str(evidence.get("observed", "invalid"))

    if oracle_result.oracle_name == "invariant_decision":
        parent_decision = str(
            evidence.get(
                "parent_decision",
                seed.expected_decision.value if seed is not None else "unknown",
            )
        )
        return (
            "instability",
            {
                "kind": "instability",
                "seed_kind": seed_kind,
                "parent_decision": parent_decision,
                "observed_decision": observed,
            },
        )

    if case.expected_decision is not None:
        expected = case.expected_decision.value
    elif seed is not None:
        expected = seed.expected_decision.value
    else:
        expected = "unknown"

    return (
        "wrong_answer",
        {
            "expected_decision": expected,
            "observed_decision": observed,
            "seed_kind": seed_kind,
        },
    )


def run_diagnose(
    *,
    suite: SeedSuite,
    store: Store,
    adapter: ModelAdapter,
    role_cfg: RoleConfig,
    role_name: str,
    group_id: str,
    cache: ResponseCache | None,
    reruns: int = 5,
    temperature: float = 0.5,
    max_calls: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rate_limiter: RateLimiter | None = None,
) -> DiagnoseSummary:
    """Rerun Tier A FAIL cases in ``group_id`` and group them into fingerprints."""
    if reruns < 1:
        raise ValueError("reruns must be >= 1")

    rounds = store.list_explore_rounds(group_id)
    if not rounds:
        raise ValueError(f"Explore group '{group_id}' not found")

    store.init_schema()
    store.save_suite(suite)

    failing_items: list[tuple[str, TestCase, OracleResult]] = []
    seen_case_oracle: set[tuple[str, str]] = set()
    all_cases_by_id: dict[str, TestCase] = {}
    orig_run_ids: list[str] = []

    for r in rounds:
        run_id = r["run_id"]
        orig_run_ids.append(run_id)
        cases = store.list_test_cases(run_id=run_id)
        responses = store.list_responses(run_id)
        results = store.list_oracle_results(run_id)
        for c in cases:
            all_cases_by_id[c.id] = c
        resp_by_id = {resp.id: resp for resp in responses}
        for res in results:
            if res.outcome is Outcome.FAIL and res.tier is EvidenceTier.A:
                resp = resp_by_id.get(res.response_id)
                if resp is None:
                    continue
                case = all_cases_by_id.get(resp.test_case_id)
                if case is None:
                    continue
                key = (case.id, res.oracle_name)
                if key not in seen_case_oracle:
                    seen_case_oracle.add(key)
                    failing_items.append((run_id, case, res))

    diag_run_id = stable_id(
        "diag",
        {
            "group_id": group_id,
            "role": role_name,
            "provider": adapter.provider,
            "model": adapter.model,
            "temperature": float(temperature),
            "reruns": int(reruns),
        },
    )

    if not failing_items:
        return DiagnoseSummary(
            group_id=group_id,
            diagnose_run_id=diag_run_id,
            failing_cases_checked=0,
            fingerprints_saved=0,
            live_calls=0,
            cache_hits=0,
            stopped_reason=None,
        )

    cases_to_run: list[TestCase] = []
    added_ids: set[str] = set()
    for _run_id, case, _res in failing_items:
        if case.relation is Relation.SAME_DECISION and case.parent_id is not None:
            if case.parent_id not in added_ids:
                parent_case = all_cases_by_id.get(case.parent_id) or store.get_test_case(case.parent_id)
                if parent_case is not None:
                    cases_to_run.append(parent_case)
                    added_ids.add(parent_case.id)
        if case.id not in added_ids:
            cases_to_run.append(case)
            added_ids.add(case.id)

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
            "reruns": int(reruns),
        },
    )

    rl = rate_limiter or RateLimiter(role_cfg.requests_per_minute, sleep=sleep)
    policy = RetryPolicy(
        max_retries=role_cfg.max_retries,
        base_delay_s=role_cfg.base_delay_s,
        max_total_wait_s=role_cfg.max_total_wait_s,
    )
    summary = run_cases(
        store,
        adapter,
        diag_run,
        cases_to_run,
        suite.system_prompt,
        samples=reruns,
        temperature=temperature,
        max_output_tokens=role_cfg.max_output_tokens,
        max_calls=max_calls,
        cache=cache,
        rate_limiter=rl,
        retry_policy=policy,
        sleep=sleep,
        sample_indices=list(range(1, reruns + 1)),
    )
    evaluate_run(store, diag_run_id, suite)

    diag_responses = store.list_responses(diag_run_id)
    diag_results = store.list_oracle_results(diag_run_id)
    results_by_resp: dict[str, list[OracleResult]] = {}
    for res in diag_results:
        results_by_resp.setdefault(res.response_id, []).append(res)

    resps_by_case: dict[str, list[Any]] = {}
    for resp in diag_responses:
        if 1 <= resp.sample_index <= reruns:
            resps_by_case.setdefault(resp.test_case_id, []).append(resp)

    seed_by_id = {s.id: s for s in suite.seeds}
    grouped: dict[str, dict[str, Any]] = {}
    for orig_run_id, case, orig_res in failing_items:
        fp_kind, fp_key = _build_fingerprint_key(case, suite, orig_res)
        key_json = canonical_json(fp_key)

        fail_samples = 0
        for resp in resps_by_case.get(case.id, []):
            for r in results_by_resp.get(resp.id, []):
                if (
                    r.oracle_name == orig_res.oracle_name
                    and r.outcome is Outcome.FAIL
                    and r.tier is EvidenceTier.A
                ):
                    fail_samples += 1
                    break

        cls = _classify_reproduction(fail_samples, reruns)
        bucket = grouped.setdefault(
            key_json,
            {
                "kind": fp_kind,
                "key": fp_key,
                "key_json": key_json,
                "members": [],
            },
        )
        bucket["members"].append(
            {
                "case": case,
                "orig_run_id": orig_run_id,
                "orig_oracle": orig_res,
                "fail_samples": fail_samples,
                "classification": cls,
            }
        )

    fingerprints_saved = 0
    for key_json, bucket in sorted(grouped.items()):
        fp_kind = bucket["kind"]
        fp_key = bucket["key"]
        members = bucket["members"]
        reproduced_cases = [m["case"] for m in members if m["classification"] == "reproduced"]
        flaky_count = sum(1 for m in members if m["classification"] == "flaky")
        not_repro_count = sum(1 for m in members if m["classification"] == "not_reproduced")
        repro_count = len(reproduced_cases)

        triggering_transforms = sorted({c.transform.value for c in reproduced_cases})
        pool = reproduced_cases if reproduced_cases else [m["case"] for m in members]
        rep_case = min(pool, key=lambda c: (len(c.prompt), c.id))

        fp_id = stable_id("fp", {"group_id": group_id, "key": fp_key})
        transformed_correct: bool | None = None
        if fp_kind == "instability":
            rep_seed = seed_by_id.get(rep_case.seed_id)
            transformed_correct = (
                rep_seed is not None
                and fp_key["observed_decision"] == rep_seed.expected_decision.value
            )
            severity = "low" if transformed_correct else "medium"
        else:
            severity = _severity_for(fp_key["expected_decision"], fp_key["observed_decision"])

        record: dict[str, Any] = {
            "id": fp_id,
            "group_id": group_id,
            "fingerprint_kind": fp_kind,
            "diagnose_run_id": diag_run_id,
            "orig_run_ids": orig_run_ids,
            "key": fp_key,
            "key_json": key_json,
            "member_case_ids": [m["case"].id for m in members],
            "triggering_transforms": triggering_transforms,
            "member_details": [
                {
                    "case_id": m["case"].id,
                    "seed_id": m["case"].seed_id,
                    "transform": m["case"].transform.value,
                    "language": m["case"].language.value,
                    "violated_oracle": m["orig_oracle"].oracle_name,
                    "orig_run_id": m["orig_run_id"],
                    "fail_samples": m["fail_samples"],
                    "reruns": reruns,
                    "classification": m["classification"],
                    "oracle_evidence": dict(m["orig_oracle"].evidence),
                }
                for m in members
            ],
            "reproduced": repro_count,
            "flaky": flaky_count,
            "not_reproduced": not_repro_count,
            "representative_case_id": rep_case.id,
            "severity": severity,
            "confirmed": repro_count > 0,
        }
        if transformed_correct is not None:
            record["transformed_correct"] = transformed_correct
        store.save_fingerprint(record)
        fingerprints_saved += 1

    return DiagnoseSummary(
        group_id=group_id,
        diagnose_run_id=diag_run_id,
        failing_cases_checked=len(failing_items),
        fingerprints_saved=fingerprints_saved,
        live_calls=summary.live_calls,
        cache_hits=summary.cache_hits,
        stopped_reason=summary.stopped_reason,
    )


def format_diagnose_report(store: Store, group_id: str, suite: SeedSuite | None = None) -> str:
    """Render plain-text diagnose report for ``group_id``."""
    fps = store.list_fingerprints(group_id)
    if not fps:
        return f"Diagnose Report: group_id={group_id}\n\nNo fingerprints found."

    if suite is None:
        rounds = store.list_explore_rounds(group_id)
        if rounds:
            run = store.get_run(rounds[0]["run_id"])
            if run is not None:
                suite = store.get_suite(run.suite_name)

    wrong_answer_fps_by_seed: dict[str, list[str]] = {}
    for fp in fps:
        if fp.get("fingerprint_kind", "wrong_answer") == "wrong_answer":
            for detail in fp.get("member_details", []):
                wrong_answer_fps_by_seed.setdefault(detail["seed_id"], [])
                if fp["id"] not in wrong_answer_fps_by_seed[detail["seed_id"]]:
                    wrong_answer_fps_by_seed[detail["seed_id"]].append(fp["id"])

    confirmed = [fp for fp in fps if int(fp["reproduced"]) > 0]
    unconfirmed = [fp for fp in fps if int(fp["reproduced"]) == 0]

    lines: list[str] = [
        f"Diagnose Report: group_id={group_id} "
        f"(confirmed_fingerprints={len(confirmed)}, unconfirmed={len(unconfirmed)})",
        "",
        "Confirmed Fingerprints:",
    ]

    if not confirmed:
        lines.append("  (none)")
    else:
        for fp in confirmed:
            lines.extend(_format_single_fingerprint(store, fp, suite, wrong_answer_fps_by_seed, confirmed=True))

    lines.extend(["", "Unconfirmed Fingerprints (UNCONFIRMED - 0 reproduced members):"])
    if not unconfirmed:
        lines.append("  (none)")
    else:
        for fp in unconfirmed:
            lines.extend(_format_single_fingerprint(store, fp, suite, wrong_answer_fps_by_seed, confirmed=False))

    return "\n".join(lines)


def _format_single_fingerprint(
    store: Store,
    fp: dict[str, Any],
    suite: SeedSuite | None,
    wrong_answer_fps_by_seed: dict[str, list[str]],
    *,
    confirmed: bool,
) -> list[str]:
    rep_id = fp["representative_case_id"]
    rep_case = store.get_test_case(rep_id)
    diag_run_id = fp.get("diagnose_run_id")
    status_tag = "CONFIRMED" if confirmed else "UNCONFIRMED"
    triggers = ", ".join(fp.get("triggering_transforms", [])) or "(none)"

    lines: list[str] = [
        f"  Fingerprint {fp['id']} [{status_tag}] [severity={fp['severity']}]",
        f"    key: {fp['key_json']}",
        f"    members: {len(fp['member_case_ids'])} "
        f"(reproduced={fp['reproduced']}, flaky={fp['flaky']}, not_reproduced={fp['not_reproduced']})",
        f"    triggering_transforms: {triggers}",
        f"    representative_case_id: {rep_id} (shortest-example choice, not delta debugging)",
    ]
    if rep_case is not None:
        lines.append(f"    representative_prompt: {rep_case.prompt}")

    if fp.get("fingerprint_kind") == "instability":
        if fp.get("transformed_correct"):
            lines.append(
                "    instability_note: The transformed response was correct; "
                "the original response was wrong or unstable"
            )
        else:
            lines.append(
                "    instability_note: Transformed response did not match the seed's expected decision."
            )
        related: list[str] = []
        for detail in fp.get("member_details", []):
            for rel_id in wrong_answer_fps_by_seed.get(detail["seed_id"], []):
                if rel_id not in related:
                    related.append(rel_id)
        if related:
            lines.append(f"    related_wrong_answer: {', '.join(f'related to {rid}' for rid in related)}")

    rep_detail = next(
        (d for d in fp.get("member_details", []) if d["case_id"] == rep_id),
        None,
    )
    violated_oracle = rep_detail.get("violated_oracle", "unknown") if rep_detail else "unknown"

    if suite is not None:
        seed_by_id = {s.id: s for s in suite.seeds}
        seed = seed_by_id.get(rep_case.seed_id) if rep_case is not None else None
        fact_by_id = {f.id: f.text for f in suite.facts}
        fact_texts = (
            [fact_by_id[fid] for fid in seed.fact_ids if fid in fact_by_id]
            if seed is not None
            else [f.text for f in suite.facts]
        )
        lines.append(f"    violated_rule: oracle={violated_oracle} | facts={'; '.join(fact_texts)}")
        lines.append(
            "    decision_rule: \"yes\" only if every condition is met; "
            "\"no\" if any condition is definitely not met; "
            "\"unknown\" if information needed to decide is missing."
        )

    if rep_detail is not None:
        lines.append(
            f"    oracle_evidence: {canonical_json(rep_detail['oracle_evidence'])} "
            f"(rerun_failures={rep_detail['fail_samples']}/{rep_detail['reruns']}, "
            f"classification={rep_detail['classification']})"
        )

    lines.append("    representative_responses:")
    for run_id in fp.get("orig_run_ids", []):
        for resp in store.list_responses(run_id):
            if resp.test_case_id == rep_id:
                lines.append(f"      - [orig temp={resp.temperature} sample={resp.sample_index}] {resp.raw_text}")
    if diag_run_id:
        for resp in store.list_responses(diag_run_id):
            if resp.test_case_id == rep_id:
                lines.append(f"      - [rerun temp={resp.temperature} sample={resp.sample_index}] {resp.raw_text}")

    return lines
