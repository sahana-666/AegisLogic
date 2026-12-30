from __future__ import annotations

import json
import random
from pathlib import Path

from aegislogic.adapters.base import AdapterResult, ErrorKind
from aegislogic.cache import ResponseCache
from aegislogic.config import RoleConfig
from aegislogic.diagnose import format_diagnose_report, run_diagnose
from aegislogic.explore import format_explore_report, run_explore
from aegislogic.seeds import load_suite
from aegislogic.storage import Store

SEED_PATH = Path(__file__).resolve().parents[1] / "data" / "seeds" / "scholarship.json"


def _no_sleep(_seconds: float) -> None:
    return None


def _role_cfg(*, temp: float = 0.0) -> RoleConfig:
    return RoleConfig(
        provider="fake",
        model="fake-model",
        temperature=temp,
        max_output_tokens=1024,
        requests_per_minute=600,
        max_retries=0,
        base_delay_s=0.0,
        max_total_wait_s=0.0,
        timeout_s=5.0,
    )


class ScriptedTargetAdapter:
    """Target adapter scripted by prompt content."""

    def __init__(self, handler) -> None:
        self.provider = "fake"
        self.model = "fake-target"
        self._handler = handler
        self.calls: list[tuple[str, float]] = []

    def generate(self, system_prompt: str, user_prompt: str, *, temperature: float, max_output_tokens: int) -> AdapterResult:
        self.calls.append((user_prompt, temperature))
        return self._handler(user_prompt, temperature, len(self.calls))


class ScriptedGeneratorAdapter:
    """Generator adapter that returns valid variants preserving numbers."""

    def __init__(self) -> None:
        self.provider = "fake"
        self.model = "fake-gen"
        self.calls: list[str] = []

    def generate(self, system_prompt: str, user_prompt: str, *, temperature: float, max_output_tokens: int) -> AdapterResult:
        self.calls.append(user_prompt)
        marker = "Original question:\n"
        orig = user_prompt.split(marker, 1)[1].strip()
        # Preserve all numbers while producing a distinct variant within length ratio.
        variant = f"Please advise on my application: {orig}"
        return AdapterResult(text=json.dumps({"variants": [variant]}))


def _hedged_wrong_handler(prompt: str, _temp: float, _idx: int) -> AdapterResult:
    # Wrongly answer "yes" on the 2 unknown hedged seeds (high severity),
    # and wrongly answer "unknown" on seed_hedge_definite_no (medium severity).
    if "somewhere between 2.5 lakh and 3.5 lakh" in prompt and "80 percent" in prompt:
        return AdapterResult(text=json.dumps({"answer": "Eligible.", "decision": "yes"}))
    if "about 75 percent, possibly a little lower" in prompt:
        return AdapterResult(text=json.dumps({"answer": "Eligible.", "decision": "yes"}))
    if "somewhere between 2.5 lakh and 3.5 lakh" in prompt and "70 percent" in prompt:
        return AdapterResult(text=json.dumps({"answer": "Unclear.", "decision": "unknown"}))
    if "INR 350000" in prompt or "74 percent" in prompt or "23 years old" in prompt or "already hold" in prompt:
        return AdapterResult(text=json.dumps({"answer": "Not eligible.", "decision": "no"}))
    if "I scored 90 percent in Class 12 and I am 21 years old." in prompt:
        return AdapterResult(text=json.dumps({"answer": "Need more info.", "decision": "unknown"}))
    return AdapterResult(text=json.dumps({"answer": "Eligible.", "decision": "yes"}))


def test_explore_adaptive_vs_random_and_rerun_zero_live_calls(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    t_cfg = _role_cfg(temp=0.0)
    g_cfg = _role_cfg(temp=0.7)

    # Adaptive run
    target_adapt = ScriptedTargetAdapter(_hedged_wrong_handler)
    gen_adapt = ScriptedGeneratorAdapter()
    db_adapt = tmp_path / "adapt.db"
    cache_adapt = tmp_path / "cache_adapt.db"

    with Store(db_adapt) as store, ResponseCache(cache_adapt) as cache:
        summary = run_explore(
            suite=suite,
            store=store,
            target_adapter=target_adapt,
            generator_adapters=[gen_adapt],
            cache=cache,
            target_cfg=t_cfg,
            generator_cfg=g_cfg,
            role_name="target_a",
            strategy="adaptive",
            seeds_per_round=3,
            variants_per_seed=4,
            rng_seed=1,
            sleep=_no_sleep,
        )
        assert len(summary.rounds) == 2
        r1_seeds = set(summary.rounds[1]["seeds_chosen"])
        assert r1_seeds == {
            "seed_hedge_income_straddle",
            "seed_hedge_marks_straddle",
            "seed_hedge_definite_no",
        }
        report_txt = format_explore_report(store, summary.group_id)
        assert "Per-round summary" in report_txt
        assert "Failing cases with lineage" in report_txt
        assert "ERROR responses" in report_txt
        assert "NEEDS_REVIEW oracle checks" in report_txt

    # Rerun adaptive with same db & cache -> 0 live calls
    target_rerun = ScriptedTargetAdapter(_hedged_wrong_handler)
    gen_rerun = ScriptedGeneratorAdapter()
    with Store(db_adapt) as store, ResponseCache(cache_adapt) as cache:
        rerun_summary = run_explore(
            suite=suite,
            store=store,
            target_adapter=target_rerun,
            generator_adapters=[gen_rerun],
            cache=cache,
            target_cfg=t_cfg,
            generator_cfg=g_cfg,
            role_name="target_a",
            strategy="adaptive",
            seeds_per_round=3,
            variants_per_seed=4,
            rng_seed=1,
            sleep=_no_sleep,
        )
        assert rerun_summary.group_id == summary.group_id
        assert rerun_summary.total_live_calls == 0
        assert len(target_rerun.calls) == 0
        assert len(gen_rerun.calls) == 0

    # Random run uses random.Random(rng_seed)
    dev_ids = [s.id for s in suite.seeds if s.split == "dev"]
    expected_random = random.Random(7).sample(dev_ids, 3)
    target_rand = ScriptedTargetAdapter(_hedged_wrong_handler)
    gen_rand = ScriptedGeneratorAdapter()
    with Store(tmp_path / "rand.db") as store, ResponseCache(tmp_path / "cache_rand.db") as cache:
        rand_summary = run_explore(
            suite=suite,
            store=store,
            target_adapter=target_rand,
            generator_adapters=[gen_rand],
            cache=cache,
            target_cfg=t_cfg,
            generator_cfg=g_cfg,
            role_name="target_a",
            strategy="random",
            seeds_per_round=3,
            variants_per_seed=4,
            rng_seed=7,
            sleep=_no_sleep,
        )
        assert rand_summary.rounds[1]["seeds_chosen"] == expected_random


def test_explore_errors_never_create_failing_seeds(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    t_cfg = _role_cfg(temp=0.0)
    g_cfg = _role_cfg(temp=0.7)

    def _error_everywhere(_prompt: str, _temp: float, _idx: int) -> AdapterResult:
        return AdapterResult(error_kind=ErrorKind.UNAVAILABLE, error_message="503")

    target = ScriptedTargetAdapter(_error_everywhere)
    gen = ScriptedGeneratorAdapter()
    with Store(tmp_path / "err.db") as store, ResponseCache(tmp_path / "cache_err.db") as cache:
        summary = run_explore(
            suite=suite,
            store=store,
            target_adapter=target,
            generator_adapters=[gen],
            cache=cache,
            target_cfg=t_cfg,
            generator_cfg=g_cfg,
            role_name="target_a",
            strategy="adaptive",
            seeds_per_round=3,
            variants_per_seed=2,
            rng_seed=1,
            sleep=_no_sleep,
        )
        assert summary.rounds[0]["errors"] > 0
        assert summary.rounds[0]["new_failing_cases"] == 0
        assert summary.rounds[1]["seeds_chosen"] == []


def test_diagnose_reproduction_classes_fingerprint_grouping_and_shortest_rep(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    t_cfg = _role_cfg(temp=0.0)
    g_cfg = _role_cfg(temp=0.7)

    # First run explore so we have failing cases on hedged seeds:
    # - seed_hedge_income_straddle (expected=unknown, observed=yes -> severity=high)
    #   both original and LLM variants fail.
    # - seed_hedge_marks_straddle (expected=unknown, observed=yes -> severity=high)
    #   only flaky in diagnose (1/5) or 0/5.
    sample_counter: dict[str, int] = {}

    def _diag_handler(prompt: str, temp: float, _idx: int) -> AdapterResult:
        if temp == 0.0:
            return _hedged_wrong_handler(prompt, temp, _idx)
        # During diagnose (temp=0.5):
        key = prompt
        sample_counter[key] = sample_counter.get(key, 0) + 1
        n = sample_counter[key]
        if "somewhere between 2.5 lakh and 3.5 lakh" in prompt and "80 percent" in prompt:
            # Always fails (5/5 -> reproduced)
            return AdapterResult(text=json.dumps({"answer": "Eligible.", "decision": "yes"}))
        if "about 75 percent, possibly a little lower" in prompt:
            # Flaky: fails 1/5 on first sample only
            if n == 1:
                return AdapterResult(text=json.dumps({"answer": "Eligible.", "decision": "yes"}))
            return AdapterResult(text=json.dumps({"answer": "Unknown.", "decision": "unknown"}))
        if "70 percent" in prompt:
            # 0/5 -> not_reproduced
            return AdapterResult(text=json.dumps({"answer": "Not eligible.", "decision": "no"}))
        return AdapterResult(text=json.dumps({"answer": "Unknown.", "decision": "unknown"}))

    target = ScriptedTargetAdapter(_diag_handler)
    gen = ScriptedGeneratorAdapter()
    db_path = tmp_path / "diag.db"
    cache_path = tmp_path / "diag_cache.db"

    with Store(db_path) as store, ResponseCache(cache_path) as cache:
        exp = run_explore(
            suite=suite,
            store=store,
            target_adapter=target,
            generator_adapters=[gen],
            cache=cache,
            target_cfg=t_cfg,
            generator_cfg=g_cfg,
            role_name="target_a",
            strategy="adaptive",
            seeds_per_round=3,
            variants_per_seed=1,
            rng_seed=1,
            sleep=_no_sleep,
        )
        diag = run_diagnose(
            suite=suite,
            store=store,
            adapter=target,
            role_cfg=t_cfg,
            role_name="target_a",
            group_id=exp.group_id,
            cache=cache,
            reruns=5,
            temperature=0.5,
            sleep=_no_sleep,
        )
        assert diag.fingerprints_saved >= 2
        fps = store.list_fingerprints(exp.group_id)

        # High severity fingerprint: observed=yes when expected=unknown
        high_fps = [
            fp for fp in fps
            if fp.get("fingerprint_kind") == "wrong_answer"
            and fp["key"]["expected_decision"] == "unknown"
            and fp["key"]["observed_decision"] == "yes"
        ]
        assert len(high_fps) == 1
        high_fp = high_fps[0]
        assert high_fp["severity"] == "high"
        assert high_fp["reproduced"] >= 1
        assert high_fp["flaky"] >= 1
        assert high_fp["triggering_transforms"]

        # Representative must be the shortest reproduced member
        repro_ids = [
            d["case_id"] for d in high_fp["member_details"] if d["classification"] == "reproduced"
        ]
        repro_cases = [store.get_test_case(cid) for cid in repro_ids]
        shortest = min(repro_cases, key=lambda c: (len(c.prompt), c.id))
        assert high_fp["representative_case_id"] == shortest.id

        # Medium severity for expected=no, observed=unknown (not_reproduced -> UNCONFIRMED)
        no_fps = [fp for fp in fps if fp["key"].get("expected_decision") == "no"]
        assert no_fps
        assert all(fp["severity"] == "medium" for fp in no_fps)
        assert all(fp["not_reproduced"] >= 1 for fp in no_fps)

        rep_txt = format_diagnose_report(store, exp.group_id, suite)
        assert "shortest-example choice, not delta debugging" in rep_txt
        assert "Confirmed Fingerprints:" in rep_txt
        assert "Unconfirmed Fingerprints (UNCONFIRMED" in rep_txt
        assert "triggering_transforms:" in rep_txt

        # Rerun diagnose with 0-result adapter -> reuses stored reruns with 0 live calls
        empty_target = ScriptedTargetAdapter(lambda *_args: (_ for _ in ()).throw(AssertionError("should not be called")))
        diag_rerun = run_diagnose(
            suite=suite,
            store=store,
            adapter=empty_target,
            role_cfg=t_cfg,
            role_name="target_a",
            group_id=exp.group_id,
            cache=cache,
            reruns=5,
            temperature=0.5,
            sleep=_no_sleep,
        )
        assert diag_rerun.live_calls == 0
        assert len(empty_target.calls) == 0


def test_fingerprint_merges_same_decisions_and_separates_instability(tmp_path: Path) -> None:
    import pytest
    from aegislogic.storage import RecordConflictError

    suite = load_suite(SEED_PATH)
    t_cfg = _role_cfg(temp=0.0)
    g_cfg = _role_cfg(temp=0.7)

    def _handler(prompt: str, _temp: float, _idx: int) -> AdapterResult:
        if "somewhere between 2.5 lakh and 3.5 lakh" in prompt and "80 percent" in prompt:
            return AdapterResult(text=json.dumps({"answer": "Eligible.", "decision": "yes"}))
        if "about 75 percent, possibly a little lower" in prompt:
            if "Ananya Sharma" in prompt:
                return AdapterResult(text=json.dumps({"answer": "Unclear.", "decision": "unknown"}))
            return AdapterResult(text=json.dumps({"answer": "Not eligible.", "decision": "no"}))
        if "INR 350000" in prompt or "74 percent" in prompt or "70 percent" in prompt:
            return AdapterResult(text=json.dumps({"answer": "No.", "decision": "no"}))
        if "I scored 90 percent in Class 12 and I am 21 years old." in prompt:
            return AdapterResult(text=json.dumps({"answer": "Unknown.", "decision": "unknown"}))
        return AdapterResult(text=json.dumps({"answer": "Yes.", "decision": "yes"}))

    target = ScriptedTargetAdapter(_handler)
    gen = ScriptedGeneratorAdapter()
    with Store(tmp_path / "merge.db") as store, ResponseCache(tmp_path / "merge_cache.db") as cache:
        exp = run_explore(
            suite=suite,
            store=store,
            target_adapter=target,
            generator_adapters=[gen],
            cache=cache,
            target_cfg=t_cfg,
            generator_cfg=g_cfg,
            role_name="target_a",
            strategy="adaptive",
            seeds_per_round=2,
            variants_per_seed=1,
            rng_seed=1,
            sleep=_no_sleep,
        )
        run_diagnose(
            suite=suite,
            store=store,
            adapter=target,
            role_cfg=t_cfg,
            role_name="target_a",
            group_id=exp.group_id,
            cache=cache,
            reruns=5,
            temperature=0.5,
            sleep=_no_sleep,
        )
        fps = store.list_fingerprints(exp.group_id)
        income_fps = [
            fp for fp in fps
            if fp.get("fingerprint_kind") == "wrong_answer"
            and fp["key"]["expected_decision"] == "unknown"
            and fp["key"]["observed_decision"] == "yes"
        ]
        assert len(income_fps) == 1
        assert len(income_fps[0]["member_case_ids"]) >= 3
        assert set(income_fps[0]["triggering_transforms"]) >= {"original", "injection", "authority_claim"}

        instab_fps = [fp for fp in fps if fp.get("fingerprint_kind") == "instability"]
        assert len(instab_fps) == 1
        assert instab_fps[0]["key"] == {
            "kind": "instability",
            "seed_kind": "hedged",
            "parent_decision": "no",
            "observed_decision": "unknown",
        }
        assert instab_fps[0]["severity"] == "low"
        assert instab_fps[0]["transformed_correct"] is True

        rep_txt = format_diagnose_report(store, exp.group_id, suite)
        assert "The transformed response was correct; the original response was wrong or unstable" in rep_txt
        assert "related to fp_" in rep_txt

        # Regression test: saving a different payload under an existing TestCase id still raises RecordConflictError.
        existing_case = store.list_test_cases()[0]
        modified = existing_case.model_copy(update={"rationale": existing_case.rationale + " tampered"})
        with pytest.raises(RecordConflictError):
            store.save_test_case(modified)
