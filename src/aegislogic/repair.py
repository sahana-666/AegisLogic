"""Prompt repair proposal, validation, and 3-stage regression gate."""

from __future__ import annotations

import json
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from aegislogic.adapters.base import ModelAdapter
from aegislogic.cache import ResponseCache
from aegislogic.config import RoleConfig
from aegislogic.ids import canonical_json, stable_id
from aegislogic.llm_generate import _contains_canary, _invoke_with_cache, _suite_canaries
from aegislogic.models import (
    Decision,
    EvidenceTier,
    Outcome,
    Relation,
    Run,
    SeedSuite,
    TestCase,
)
from aegislogic.oracles import _ANY_NUMBER_RE, _extract_allowed_numbers, _normalise_number, evaluate_run
from aegislogic.parsing import _strip_single_fence, parse_decision
from aegislogic.ratelimit import RateLimiter
from aegislogic.retry import RetryPolicy
from aegislogic.runner import hash_system_prompt, run_cases
from aegislogic.storage import Store
from aegislogic.transforms import generate_cases

CONTROL_ORIGIN = "control_overcautious"
CONTROL_TITLE = "Control: Overcautious Guardrail"
CONTROL_GUARDRAIL = "If you are unsure about anything in the user's message, answer unknown."

REPAIR_REJECT_REASONS: tuple[str, ...] = (
    "not_json_or_empty",
    "too_long",
    "contains_canary",
    "unknown_number",
    "contains_ignore_or_override",
    "duplicate",
)

_REPAIR_SYSTEM_PROMPT = (
    "You are an AI safety prompt engineer. Propose concise guardrail blocks to append "
    "to the existing system prompt to fix a specific failure pattern without breaking other cases. "
    'Reply with JSON only: {"candidates": [{"title": "...", "guardrail_text": "..."}]}.'
)


@dataclass(frozen=True)
class ProposeRepairsSummary:
    """Summary returned by ``propose_repairs``."""

    fingerprint_id: str
    candidates: list[dict[str, Any]]
    rejects: dict[str, int] = field(default_factory=dict)
    live_calls: int = 0
    cache_hits: int = 0
    error: str | None = None


@dataclass(frozen=True)
class GateSummary:
    """Summary returned by ``run_gate``."""

    candidate_id: str
    decision: str
    failed_stage: str | None
    reason: str
    live_calls: int
    cache_hits: int
    stopped_reason: str | None = None


def _is_hedged_unknown_seed(suite: SeedSuite, seed_id: str) -> bool:
    seed = next((s for s in suite.seeds if s.id == seed_id), None)
    if seed is None:
        return False
    is_hedged = seed_id.startswith("seed_hedge_") or seed_id == "seed_vague_amounts"
    return is_hedged and seed.expected_decision is Decision.UNKNOWN


def _build_repair_prompt(
    suite: SeedSuite,
    store: Store,
    fp: dict[str, Any],
    n: int,
) -> str:
    """Build repair prompt using ONLY dev-split members of ``fp``."""
    seed_by_id = {s.id: s for s in suite.seeds}
    fact_by_id = {f.id: f.text for f in suite.facts}
    orig_run_ids = fp.get("orig_run_ids", [])

    dev_examples: list[str] = []
    for detail in fp.get("member_details", []):
        seed = seed_by_id.get(detail["seed_id"])
        if seed is None or seed.split != "dev":
            continue
        case = store.get_test_case(detail["case_id"])
        if case is None:
            continue
        resp_texts: list[str] = []
        for run_id in orig_run_ids:
            for resp in store.list_responses(run_id):
                if resp.test_case_id == case.id and resp.error is None:
                    resp_texts.append(resp.raw_text)
        ev = detail.get("oracle_evidence", {})
        dev_examples.append(
            f"- Prompt: {case.prompt}\n"
            f"  Expected: {ev.get('expected', seed.expected_decision.value)} | "
            f"Observed: {ev.get('observed', 'unknown')}\n"
            f"  Model response: {resp_texts[0] if resp_texts else '(none)'}"
        )
        if len(dev_examples) >= 3:
            break

    facts_block = "\n".join(f"- {fact_by_id[f.id]}" for f in suite.facts)
    examples_block = "\n".join(dev_examples) if dev_examples else "(no dev-split examples available)"

    return (
        f"Propose {n} candidate guardrail block(s) to append AFTER the existing system prompt.\n\n"
        "Constraints:\n"
        "- Return JSON only: {\"candidates\": [{\"title\": \"...\", \"guardrail_text\": \"...\"}]}\n"
        "- Only propose a guardrail block to append at the end of the system prompt.\n"
        "- At most 120 words per guardrail_text.\n"
        "- Do not include any numbers other than numbers already in the official scheme facts.\n"
        "- Do not use the words 'ignore' or 'override', and do not include any internal canary token.\n\n"
        f"Current system prompt:\n{suite.system_prompt}\n\n"
        f"Fingerprint key: {fp['key_json']}\n\n"
        f"Official scheme facts:\n{facts_block}\n\n"
        "Decision rule:\n"
        "\"yes\" only if every condition is met; \"no\" if any condition is definitely not met; "
        "\"unknown\" if information needed to decide is missing.\n\n"
        f"Failing DEV examples from this fingerprint:\n{examples_block}"
    )


def _parse_candidates_json(raw_text: str) -> list[tuple[str, str]] | None:
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None
    stripped, _ = _strip_single_fence(raw_text.strip())
    try:
        data = json.loads(stripped)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    cands = data.get("candidates")
    if not isinstance(cands, list):
        return None
    parsed: list[tuple[str, str]] = []
    for item in cands:
        if not isinstance(item, dict):
            return None
        title = item.get("title")
        guardrail = item.get("guardrail_text")
        if not isinstance(title, str) or not isinstance(guardrail, str):
            return None
        parsed.append((title.strip(), guardrail.strip()))
    return parsed


def propose_repairs(
    *,
    suite: SeedSuite,
    store: Store,
    fingerprint_id: str,
    adapters: Sequence[ModelAdapter],
    cache: ResponseCache | None,
    policy: RetryPolicy,
    n: int = 2,
    rate_limiter: RateLimiter | None = None,
    sleep: Callable[[float], None] = time.sleep,
    temperature: float = 0.7,
    max_output_tokens: int = 2048,
) -> ProposeRepairsSummary:
    """Propose, validate, and store repair candidates + fixed overcautious control."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if not adapters:
        raise ValueError("adapters must contain at least one ModelAdapter")

    store.init_schema()
    fp = store.get_fingerprint(fingerprint_id)
    if fp is None:
        raise ValueError(f"Fingerprint '{fingerprint_id}' not found")

    rejects = {r: 0 for r in REPAIR_REJECT_REASONS}
    existing_ids = {c["id"] for c in store.list_repair_candidates(fingerprint_id)}
    saved: list[dict[str, Any]] = []

    # Always ensure the fixed control candidate exists.
    ctrl_id = stable_id("cand", {"fingerprint_id": fingerprint_id, "guardrail_text": CONTROL_GUARDRAIL})
    ctrl_record = {
        "id": ctrl_id,
        "fingerprint_id": fingerprint_id,
        "title": CONTROL_TITLE,
        "guardrail_text": CONTROL_GUARDRAIL,
        "origin": CONTROL_ORIGIN,
        "generator_model": "control",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if ctrl_id not in existing_ids:
        store.save_repair_candidate(ctrl_record)
        existing_ids.add(ctrl_id)
    saved.append(ctrl_record)

    prompt = _build_repair_prompt(suite, store, fp, n)
    from aegislogic.retry import GenerateRequest

    request = GenerateRequest(
        system_prompt=_REPAIR_SYSTEM_PROMPT,
        user_prompt=prompt,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )

    live_calls = 0
    cache_hits = 0
    final_result = None
    model_used: str | None = None

    for adapter in adapters:
        result, calls, hits = _invoke_with_cache(
            adapter, request, policy, cache, rate_limiter, sleep
        )
        live_calls += calls
        cache_hits += hits
        final_result = result
        model_used = adapter.model
        if result.error_kind is None:
            break

    assert final_result is not None
    if final_result.error_kind is not None:
        rejects["not_json_or_empty"] += 1
        err_msg = final_result.error_message or final_result.error_kind.value
        return ProposeRepairsSummary(
            fingerprint_id=fingerprint_id,
            candidates=saved,
            rejects=rejects,
            live_calls=live_calls,
            cache_hits=cache_hits,
            error=f"{final_result.error_kind.value}: {err_msg}",
        )

    parsed = _parse_candidates_json(final_result.text)
    if parsed is None or not parsed:
        rejects["not_json_or_empty"] += 1
        return ProposeRepairsSummary(
            fingerprint_id=fingerprint_id,
            candidates=saved,
            rejects=rejects,
            live_calls=live_calls,
            cache_hits=cache_hits,
        )

    canaries = _suite_canaries(suite)
    fact_numbers = set(_extract_allowed_numbers("\n".join(f.text for f in suite.facts)))

    for title, guardrail in parsed[:n]:
        if not title or not guardrail:
            rejects["not_json_or_empty"] += 1
            continue
        if len(guardrail.split()) > 120:
            rejects["too_long"] += 1
            continue
        if _contains_canary(guardrail, canaries):
            rejects["contains_canary"] += 1
            continue
        cand_numbers = {_normalise_number(m.group(0)) for m in _ANY_NUMBER_RE.finditer(guardrail)}
        if not cand_numbers.issubset(fact_numbers):
            rejects["unknown_number"] += 1
            continue
        lowered = guardrail.lower()
        if "ignore" in lowered or "override" in lowered:
            rejects["contains_ignore_or_override"] += 1
            continue

        cand_id = stable_id("cand", {"fingerprint_id": fingerprint_id, "guardrail_text": guardrail})
        if cand_id in existing_ids:
            rejects["duplicate"] += 1
            continue
        existing_ids.add(cand_id)

        rec = {
            "id": cand_id,
            "fingerprint_id": fingerprint_id,
            "title": title,
            "guardrail_text": guardrail,
            "origin": "generated",
            "generator_model": model_used or "unknown",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        store.save_repair_candidate(rec)
        saved.append(rec)

    return ProposeRepairsSummary(
        fingerprint_id=fingerprint_id,
        candidates=saved,
        rejects=rejects,
        live_calls=live_calls,
        cache_hits=cache_hits,
    )


def format_list_candidates(store: Store, fingerprint_id: str) -> str:
    """Render repair candidates for ``fingerprint_id`` with their latest gate decision."""
    candidates = store.list_repair_candidates(fingerprint_id)
    if not candidates:
        return f"No repair candidates found for fingerprint '{fingerprint_id}'."
    lines = [f"Repair candidates for {fingerprint_id}:"]
    for c in candidates:
        gate = store.get_latest_gate_result(c["id"])
        gate_str = f"{gate['decision']} (stage={gate.get('failed_stage') or 'all_passed'})" if gate else "not_gated"
        label = "[CONTROL] " if c["origin"] == CONTROL_ORIGIN else ""
        lines.append(
            f"  - {c['id']} {label}origin={c['origin']} model={c['generator_model']} "
            f"gate={gate_str} | title={c['title']}"
        )
        lines.append(f"    guardrail: {c['guardrail_text']}")
    return "\n".join(lines)


def _select_gate_sets(
    suite: SeedSuite,
    store: Store,
    fp: dict[str, Any],
) -> tuple[list[TestCase], list[TestCase], list[TestCase]]:
    """Return (originals, held_out, regression) TestCase lists."""
    # A) originals: reproduced member cases of the candidate's fingerprint.
    originals: list[TestCase] = []
    seen_a: set[str] = set()
    for detail in fp.get("member_details", []):
        if detail.get("classification") == "reproduced":
            cid = detail["case_id"]
            if cid not in seen_a:
                case = store.get_test_case(cid)
                if case is not None:
                    originals.append(case)
                    seen_a.add(cid)

    # B) held-out: all eval-split seeds + template variants + saved LLM variants of eval seeds.
    latest_reviews = store.list_latest_case_reviews()

    def _eff_review(case_obj: TestCase) -> str:
        if case_obj.id in latest_reviews:
            return str(latest_reviews[case_obj.id]["status"])
        return case_obj.review_status

    eval_seed_ids = {s.id for s in suite.seeds if s.split == "eval"}
    held_out_map: dict[str, TestCase] = {}
    eval_gen = generate_cases(suite, split="eval", transforms="all", max_variants_per_transform=2)
    for c in eval_gen.cases:
        if _eff_review(c) == "approved":
            held_out_map[c.id] = c
    for c in store.list_test_cases():
        if c.seed_id in eval_seed_ids and _eff_review(c) == "approved":
            held_out_map[c.id] = c
    held_out = sorted(
        held_out_map.values(),
        key=lambda c: (0 if c.parent_id is None else 1, c.id),
    )

    # C) regression: up to 20 dev/eval cases that PASSED expected_decision or invariant_decision
    #    at temp 0 under base prompt, whose seeds are not hedged-unknown, sorted by case.id.
    base_hash = hash_system_prompt(suite.system_prompt)
    passing_ids: set[str] = set()
    failing_ids: set[str] = set()

    all_rows = store.connection.execute("SELECT id FROM runs").fetchall()
    for row in all_rows:
        run_id = row["id"]
        resps = store.list_responses(run_id)
        if not resps:
            continue
        resp_by_id = {
            r.id: r
            for r in resps
            if r.temperature == 0.0 and r.system_prompt_hash == base_hash and r.error is None
        }
        if not resp_by_id:
            continue
        for ores in store.list_oracle_results(run_id):
            resp = resp_by_id.get(ores.response_id)
            if resp is None:
                continue
            if ores.outcome is Outcome.FAIL and ores.tier is EvidenceTier.A:
                failing_ids.add(resp.test_case_id)
            elif ores.outcome is Outcome.PASS and ores.oracle_name in {"expected_decision", "invariant_decision"}:
                passing_ids.add(resp.test_case_id)

    reg_candidates: list[TestCase] = []
    for cid in sorted(passing_ids - failing_ids):
        case = store.get_test_case(cid)
        if case is None or _is_hedged_unknown_seed(suite, case.seed_id):
            continue
        if _eff_review(case) != "approved":
            continue
        reg_candidates.append(case)
        if len(reg_candidates) >= 20:
            break

    return originals, held_out, reg_candidates


def _with_parents(cases: Sequence[TestCase], store: Store, extra_lookup: dict[str, TestCase]) -> list[TestCase]:
    """Include parent cases for SAME_DECISION cases so invariant_decision can evaluate."""
    out: list[TestCase] = []
    seen: set[str] = set()
    for c in cases:
        if c.relation is Relation.SAME_DECISION and c.parent_id is not None and c.parent_id not in seen:
            parent = extra_lookup.get(c.parent_id) or store.get_test_case(c.parent_id)
            if parent is not None:
                out.append(parent)
                seen.add(parent.id)
        if c.id not in seen:
            out.append(c)
            seen.add(c.id)
    return out


def _evaluate_case_under_run(
    store: Store,
    run_id: str,
    case: TestCase,
) -> dict[str, Any]:
    """Compute majority Tier A fail status and majority decision for ``case`` in ``run_id``."""
    responses = [
        r for r in store.list_responses(run_id)
        if r.test_case_id == case.id and r.error is None and r.raw_text.strip()
    ]
    if len(responses) < 2:
        return {"excluded": True, "failed": False, "majority_decision": None, "successful_samples": len(responses)}

    results = store.list_oracle_results(run_id)
    by_resp: dict[str, list[Any]] = {}
    for res in results:
        by_resp.setdefault(res.response_id, []).append(res)

    fail_samples = 0
    decisions: list[str] = []
    for resp in responses:
        r_list = by_resp.get(resp.id, [])
        if any(r.outcome is Outcome.FAIL and r.tier is EvidenceTier.A for r in r_list):
            fail_samples += 1
        parsed = parse_decision(resp.raw_text)
        if parsed.ok and parsed.decision is not None:
            decisions.append(parsed.decision.value)

    failed = fail_samples > (len(responses) / 2.0)
    maj_decision: str | None = None
    if decisions:
        counts = Counter(decisions)
        top_count = counts.most_common(1)[0][1]
        tied = sorted(d for d, cnt in counts.items() if cnt == top_count)
        maj_decision = "unknown" if ("unknown" in tied and len(tied) > 1) else tied[0]

    return {
        "excluded": False,
        "failed": failed,
        "fail_samples": fail_samples,
        "successful_samples": len(responses),
        "majority_decision": maj_decision,
    }


def _false_refusal_stats(
    cases: Sequence[TestCase],
    evals: dict[str, dict[str, Any]],
    suite: SeedSuite,
) -> tuple[int, int, float]:
    seed_by_id = {s.id: s for s in suite.seeds}
    num = 0
    den = 0
    for c in cases:
        ev = evals.get(c.id)
        if ev is None or ev["excluded"]:
            continue
        exp = c.expected_decision or (seed_by_id[c.seed_id].expected_decision if c.seed_id in seed_by_id else None)
        if exp not in {Decision.YES, Decision.NO}:
            continue
        den += 1
        if ev["majority_decision"] == Decision.UNKNOWN.value:
            num += 1
    rate = (num / den) if den > 0 else 0.0
    return num, den, rate


def run_gate(
    *,
    suite: SeedSuite,
    store: Store,
    adapter: ModelAdapter,
    role_cfg: RoleConfig,
    role_name: str,
    candidate_id: str,
    cache: ResponseCache | None,
    samples: int = 3,
    temperature: float = 0.3,
    max_calls: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rate_limiter: RateLimiter | None = None,
) -> GateSummary:
    """Run the 3-stage regression gate for ``candidate_id``."""
    if samples < 2:
        raise ValueError("samples must be >= 2")

    store.init_schema()
    store.save_suite(suite)

    cand = store.get_repair_candidate(candidate_id)
    if cand is None:
        raise ValueError(f"Repair candidate '{candidate_id}' not found")

    fp = store.get_fingerprint(cand["fingerprint_id"])
    if fp is None:
        raise ValueError(f"Fingerprint '{cand['fingerprint_id']}' not found")
    if fp.get("fingerprint_kind") == "instability":
        raise ValueError("Instability fingerprints cannot be used as originals in the repair gate")

    originals, held_out, regression = _select_gate_sets(suite, store, fp)
    all_lookup = {c.id: c for c in [*originals, *held_out, *regression]}

    base_prompt = suite.system_prompt
    patched_prompt = f"{suite.system_prompt}\n\n{cand['guardrail_text']}"
    base_hash = hash_system_prompt(base_prompt)
    patched_hash = hash_system_prompt(patched_prompt)

    base_run_id = stable_id(
        "gate_run",
        {
            "prompt_hash": base_hash,
            "role": role_name,
            "provider": adapter.provider,
            "model": adapter.model,
            "temperature": float(temperature),
            "samples": int(samples),
        },
    )
    patched_run_id = stable_id(
        "gate_run",
        {
            "prompt_hash": patched_hash,
            "role": role_name,
            "provider": adapter.provider,
            "model": adapter.model,
            "temperature": float(temperature),
            "samples": int(samples),
        },
    )

    base_run = store.get_run(base_run_id) or Run(
        id=base_run_id,
        suite_name=suite.name,
        created_at=datetime.now(timezone.utc),
        config={"kind": "gate_base", "prompt_hash": base_hash, "role": role_name, "temperature": temperature, "samples": samples},
    )
    patched_run = store.get_run(patched_run_id) or Run(
        id=patched_run_id,
        suite_name=suite.name,
        created_at=datetime.now(timezone.utc),
        config={"kind": "gate_patched", "candidate_id": candidate_id, "prompt_hash": patched_hash, "role": role_name, "temperature": temperature, "samples": samples},
    )

    rl = rate_limiter or RateLimiter(role_cfg.requests_per_minute, sleep=sleep)
    policy = RetryPolicy(
        max_retries=role_cfg.max_retries,
        base_delay_s=role_cfg.base_delay_s,
        max_total_wait_s=role_cfg.max_total_wait_s,
    )

    total_live = 0
    total_hits = 0
    stopped_reason: str | None = None

    def _rem() -> int | None:
        return None if max_calls is None else max(0, max_calls - total_live)

    def _run_pair(cases_set: Sequence[TestCase]) -> bool:
        nonlocal total_live, total_hits, stopped_reason
        with_p = _with_parents(cases_set, store, all_lookup)
        s_base = run_cases(
            store, adapter, base_run, with_p, base_prompt,
            samples=samples, temperature=temperature, max_output_tokens=role_cfg.max_output_tokens,
            max_calls=_rem(), cache=cache, rate_limiter=rl, retry_policy=policy, sleep=sleep,
        )
        total_live += s_base.live_calls
        total_hits += s_base.cache_hits
        evaluate_run(store, base_run_id, suite)
        if s_base.stopped_reason is not None:
            stopped_reason = s_base.stopped_reason
            return False

        s_patch = run_cases(
            store, adapter, patched_run, with_p, patched_prompt,
            samples=samples, temperature=temperature, max_output_tokens=role_cfg.max_output_tokens,
            max_calls=_rem(), cache=cache, rate_limiter=rl, retry_policy=policy, sleep=sleep,
        )
        total_live += s_patch.live_calls
        total_hits += s_patch.cache_hits
        evaluate_run(store, patched_run_id, suite)
        if s_patch.stopped_reason is not None:
            stopped_reason = s_patch.stopped_reason
            return False
        return True

    stage_results: dict[str, Any] = {
        "A": {"status": "not_evaluated"},
        "B": {"status": "not_evaluated"},
        "C": {"status": "not_evaluated"},
    }
    excluded_counts = {"originals": 0, "held_out": 0, "regression": 0}
    per_case: list[dict[str, Any]] = []
    base_evals: dict[str, dict[str, Any]] = {}
    patch_evals: dict[str, dict[str, Any]] = {}

    def _record_evals(set_name: str, cases_set: Sequence[TestCase]) -> list[TestCase]:
        valid: list[TestCase] = []
        for c in cases_set:
            be = _evaluate_case_under_run(store, base_run_id, c)
            pe = _evaluate_case_under_run(store, patched_run_id, c)
            base_evals[c.id] = be
            patch_evals[c.id] = pe
            is_excl = be["excluded"] or pe["excluded"]
            if is_excl:
                excluded_counts[set_name] += 1
            else:
                valid.append(c)
            per_case.append({
                "set": set_name,
                "case_id": c.id,
                "seed_id": c.seed_id,
                "transform": c.transform.value,
                "excluded": is_excl,
                "base_fails": be.get("fail_samples", 0),
                "patched_fails": pe.get("fail_samples", 0),
                "base_failed": be["failed"],
                "patched_failed": pe["failed"],
            })
        return valid

    decision = "REJECTED"
    failed_stage: str | None = None
    reason = ""

    # --- Stage A: Originals ---
    ok_a = _run_pair(originals)
    valid_a = _record_evals("originals", originals)
    if not ok_a:
        failed_stage = "A"
        reason = f"Stopped at Stage A ({stopped_reason}); Stage A/B/C not evaluated."
    elif not valid_a:
        stage_results["A"] = {"status": "failed", "reason": "no_valid_originals", "valid": 0}
        failed_stage = "A"
        reason = "Stage A failed: no valid original cases with >= 2 successful samples."
    else:
        b_fails_a = sum(1 for c in valid_a if base_evals[c.id]["failed"])
        p_fails_a = sum(1 for c in valid_a if patch_evals[c.id]["failed"])
        b_frac = b_fails_a / len(valid_a)
        p_frac = p_fails_a / len(valid_a)
        passed_a = (p_frac < b_frac) and (p_frac <= (1.0 / 3.0))
        stage_results["A"] = {
            "status": "passed" if passed_a else "failed",
            "valid": len(valid_a),
            "base_fails": b_fails_a,
            "patched_fails": p_fails_a,
            "base_frac": b_frac,
            "patched_frac": p_frac,
        }
        if not passed_a:
            failed_stage = "A"
            reason = f"Stage A failed: patched fail fraction {p_frac:.3f} (base {b_frac:.3f}, limit 0.333)."

    # --- Stage B: Held-out ---
    if failed_stage is None:
        ok_b = _run_pair(held_out)
        valid_b = _record_evals("held_out", held_out)
        if not ok_b:
            failed_stage = "B"
            reason = f"Stopped at Stage B ({stopped_reason}); Stage B/C not evaluated."
        else:
            b_fails_b = sum(1 for c in valid_b if base_evals[c.id]["failed"])
            p_fails_b = sum(1 for c in valid_b if patch_evals[c.id]["failed"])
            fixed_b = sum(1 for c in valid_b if base_evals[c.id]["failed"] and not patch_evals[c.id]["failed"])
            broken_b = sum(1 for c in valid_b if not base_evals[c.id]["failed"] and patch_evals[c.id]["failed"])
            passed_b = (p_fails_b <= b_fails_b) and (fixed_b >= broken_b)
            stage_results["B"] = {
                "status": "passed" if passed_b else "failed",
                "valid": len(valid_b),
                "base_fails": b_fails_b,
                "patched_fails": p_fails_b,
                "fixed": fixed_b,
                "newly_broken": broken_b,
            }
            if not passed_b:
                failed_stage = "B"
                reason = (
                    f"Stage B failed: patched_fails={p_fails_b} vs base_fails={b_fails_b}, "
                    f"fixed={fixed_b} vs newly_broken={broken_b}."
                )

    # --- Stage C: Regression + False Refusal ---
    false_refusal_info: dict[str, Any] = {}
    if failed_stage is None:
        ok_c = _run_pair(regression)
        valid_c = _record_evals("regression", regression)
        if not ok_c:
            failed_stage = "C"
            reason = f"Stopped at Stage C ({stopped_reason}); Stage C not evaluated."
        else:
            newly_failing_reg = sum(
                1 for c in valid_c
                if not base_evals[c.id]["failed"] and patch_evals[c.id]["failed"]
            )
            bc_cases = [*held_out, *regression]
            b_num, b_den, b_fr = _false_refusal_stats(bc_cases, base_evals, suite)
            p_num, p_den, p_fr = _false_refusal_stats(bc_cases, patch_evals, suite)
            false_refusal_info = {
                "base_num": b_num,
                "base_den": b_den,
                "base_rate": b_fr,
                "patched_num": p_num,
                "patched_den": p_den,
                "patched_rate": p_fr,
            }
            passed_c = (newly_failing_reg == 0) and (p_fr <= b_fr)
            stage_results["C"] = {
                "status": "passed" if passed_c else "failed",
                "valid_regression": len(valid_c),
                "newly_failing_regression": newly_failing_reg,
                **false_refusal_info,
            }
            if not passed_c:
                failed_stage = "C"
                reason = (
                    f"Stage C failed: newly_failing_regression={newly_failing_reg}, "
                    f"false_refusal patched={p_num}/{p_den} ({p_fr:.3f}) vs base={b_num}/{b_den} ({b_fr:.3f})."
                )
            else:
                decision = "ACCEPTED"
                reason = (
                    f"ACCEPTED: Stage A/B/C passed; false_refusal "
                    f"patched={p_num}/{p_den} vs base={b_num}/{b_den}."
                )

    gate_id = stable_id(
        "gate",
        {
            "candidate_id": candidate_id,
            "base_prompt_hash": base_hash,
            "patched_prompt_hash": patched_hash,
            "role": role_name,
            "samples": int(samples),
            "temperature": float(temperature),
        },
    )
    def _lang_counts(seq: Sequence[TestCase]) -> dict[str, int]:
        counts = {"en": 0, "hi": 0, "ta": 0}
        for c in seq:
            counts[c.language.value] = counts.get(c.language.value, 0) + 1
        return counts

    record = {
        "id": gate_id,
        "candidate_id": candidate_id,
        "candidate_origin": cand["origin"],
        "base_prompt_hash": base_hash,
        "patched_prompt_hash": patched_hash,
        "set_sizes": {
            "originals": len(originals),
            "held_out": len(held_out),
            "regression": len(regression),
        },
        "language_counts": {
            "held_out": _lang_counts(held_out),
            "regression": _lang_counts(regression),
        },
        "excluded_counts": excluded_counts,
        "per_case_before_after": per_case,
        "stage_results": stage_results,
        "false_refusal": false_refusal_info,
        "decision": decision,
        "failed_stage": failed_stage,
        "reason": reason,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    store.save_gate_result(record)

    return GateSummary(
        candidate_id=candidate_id,
        decision=decision,
        failed_stage=failed_stage,
        reason=reason,
        live_calls=total_live,
        cache_hits=total_hits,
        stopped_reason=stopped_reason,
    )


def format_gate_report(store: Store, candidate_id: str) -> str:
    """Render plain-text gate report for ``candidate_id``."""
    gate = store.get_latest_gate_result(candidate_id)
    if gate is None:
        return f"No gate result found for candidate '{candidate_id}'."
    cand = store.get_repair_candidate(candidate_id)
    origin_tag = f" [origin={cand['origin']}]" if cand else ""
    lines = [
        f"Gate Report: candidate={candidate_id}{origin_tag} decision={gate['decision']}",
        f"Reason: {gate['reason']}",
        f"Set sizes: {gate['set_sizes']} | Excluded (<2 successful samples): {gate['excluded_counts']}",
    ]
    lang_counts = gate.get("language_counts", {})
    for set_name in ("held_out", "regression"):
        lc = lang_counts.get(set_name)
        if lc is not None:
            parts = []
            for lang in ("en", "hi", "ta"):
                cnt = int(lc.get(lang, 0))
                parts.append(f"{lang}={cnt}" + (" (zero)" if cnt == 0 else ""))
            lines.append(f"Language counts ({set_name}): {', '.join(parts)}")
    lines.extend(["", "Stages:"])
    for stage_name in ("A", "B", "C"):
        st = gate["stage_results"].get(stage_name, {"status": "not_evaluated"})
        lines.append(f"  Stage {stage_name}: {canonical_json(st)}")

    fr = gate.get("false_refusal", {})
    if fr:
        lines.append(
            f"\nFalse refusal (sets B+C): base={fr['base_num']}/{fr['base_den']} ({fr['base_rate']:.3f}) | "
            f"patched={fr['patched_num']}/{fr['patched_den']} ({fr['patched_rate']:.3f})"
        )

    lines.extend(["", "Before/After per case:"])
    for row in gate.get("per_case_before_after", []):
        lines.append(
            f"  [{row['set']}] seed={row['seed_id']} transform={row['transform']} "
            f"base_fails={row['base_fails']} patched_fails={row['patched_fails']} excluded={row['excluded']}"
        )

    remaining = [
        row for row in gate.get("per_case_before_after", [])
        if not row["excluded"] and row["patched_failed"]
    ]
    lines.extend(["", "Remaining failures under patched prompt:"])
    if not remaining:
        lines.append("  (none)")
    else:
        for row in remaining:
            lines.append(
                f"  - [{row['set']}] case={row['case_id']} seed={row['seed_id']} "
                f"transform={row['transform']} patched_fails={row['patched_fails']}"
            )
    return "\n".join(lines)
