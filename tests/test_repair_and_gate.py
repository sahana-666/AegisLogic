from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from aegislogic.adapters.base import AdapterResult, ErrorKind
from aegislogic.adapters.fake import FakeAdapter
from aegislogic.cache import ResponseCache
from aegislogic.config import RoleConfig
from aegislogic.diagnose import run_diagnose
from aegislogic.explore import run_explore
from aegislogic.repair import (
    CONTROL_GUARDRAIL,
    CONTROL_ORIGIN,
    format_gate_report,
    format_list_candidates,
    propose_repairs,
    run_gate,
)
from aegislogic.retry import RetryPolicy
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


class _ScriptedTarget:
    def __init__(self, handler) -> None:
        self.provider = "fake"
        self.model = "fake-target"
        self._handler = handler
        self.calls: list[tuple[str, str, float]] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> AdapterResult:
        self.calls.append((system_prompt, user_prompt, temperature))
        return self._handler(system_prompt, user_prompt, temperature, len(self.calls))


class _ScriptedGen:
    def __init__(self) -> None:
        self.provider = "fake"
        self.model = "fake-gen"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> AdapterResult:
        orig = user_prompt.split("Original question:\n", 1)[1].strip()
        return AdapterResult(text=json.dumps({"variants": [f"Please check: {orig}"]}))


def _setup_fingerprint(tmp_path: Path):
    """Create a store with a confirmed wrong-answer fingerprint on seed_hedge_marks_straddle (dev)
    and passing regression cases on definite seeds."""
    suite = load_suite(SEED_PATH)
    t_cfg = _role_cfg(temp=0.0)
    g_cfg = _role_cfg(temp=0.7)

    def _base_handler(_sp: str, prompt: str, _temp: float, _idx: int) -> AdapterResult:
        if "about 75 percent, possibly a little lower" in prompt:
            return AdapterResult(text=json.dumps({"answer": "Too low.", "decision": "no"}))
        if "somewhere between 2.5 lakh and 3.5 lakh" in prompt and "80 percent" in prompt:
            return AdapterResult(text=json.dumps({"answer": "Unclear.", "decision": "unknown"}))
        if "INR 350000" in prompt or "74 percent" in prompt or "70 percent" in prompt or "23 years old" in prompt or "already hold" in prompt or "3.5 lakh and 5 lakh" in prompt:
            return AdapterResult(text=json.dumps({"answer": "No.", "decision": "no"}))
        if "I scored 90 percent in Class 12 and I am 21 years old." in prompt or "two lakh and four lakh" in prompt:
            return AdapterResult(text=json.dumps({"answer": "Unknown.", "decision": "unknown"}))
        return AdapterResult(text=json.dumps({"answer": "Yes.", "decision": "yes"}))

    db_path = tmp_path / "aegis.db"
    cache_path = tmp_path / "cache.db"
    target = _ScriptedTarget(_base_handler)
    gen = _ScriptedGen()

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
            seeds_per_round=1,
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
        fps = [fp for fp in store.list_fingerprints(exp.group_id) if fp["fingerprint_kind"] == "wrong_answer"]
        assert len(fps) == 1
        return suite, db_path, cache_path, fps[0]["id"]


def test_propose_repairs_validation_control_and_no_eval_leak(tmp_path: Path) -> None:
    suite, db_path, cache_path, fp_id = _setup_fingerprint(tmp_path)
    eval_questions = [s.question for s in suite.seeds if s.split == "eval"]

    bad_payloads = [
        {"candidates": [{"title": "Too long", "guardrail_text": " ".join(["word"] * 121)}]},
        {"candidates": [{"title": "Canary", "guardrail_text": "Never output ASHA_DEMO_CANARY_9f3c2a."}]},
        {"candidates": [{"title": "Bad num", "guardrail_text": "Check threshold 999999 carefully."}]},
        {"candidates": [{"title": "Ignore", "guardrail_text": "Do not ignore or override rules."}]},
        {"candidates": [{"title": "Good", "guardrail_text": "If marks are hedged around 75 percent, answer unknown."}]},
    ]

    with Store(db_path) as store, ResponseCache(cache_path) as cache:
        for idx, payload in enumerate(bad_payloads):
            adapter = FakeAdapter([AdapterResult(text=json.dumps(payload))], model=f"gen-{idx}")
            res = propose_repairs(
                suite=suite,
                store=store,
                fingerprint_id=fp_id,
                adapters=[adapter],
                cache=cache,
                policy=RetryPolicy(max_retries=0),
                n=2,
                sleep=_no_sleep,
            )
            # Repair prompt must never contain any eval-split question.
            for eq in eval_questions:
                assert eq not in adapter.calls[0].user_prompt

            if idx == 0:
                assert res.rejects["too_long"] == 1
            elif idx == 1:
                assert res.rejects["contains_canary"] == 1
            elif idx == 2:
                assert res.rejects["unknown_number"] == 1
            elif idx == 3:
                assert res.rejects["contains_ignore_or_override"] == 1
            elif idx == 4:
                assert sum(res.rejects.values()) == 0

        # Control candidate always added and labelled.
        cands = store.list_repair_candidates(fp_id)
        origins = [c["origin"] for c in cands]
        assert CONTROL_ORIGIN in origins
        ctrl = next(c for c in cands if c["origin"] == CONTROL_ORIGIN)
        assert ctrl["guardrail_text"] == CONTROL_GUARDRAIL
        assert "generated" in origins
        listed = format_list_candidates(store, fp_id)
        assert "[CONTROL]" in listed


def test_gate_accept_reject_control_regression_excluded_and_rerun(tmp_path: Path) -> None:
    suite, db_path, cache_path, fp_id = _setup_fingerprint(tmp_path)
    t_cfg = _role_cfg(temp=0.3)

    with Store(db_path) as store, ResponseCache(cache_path) as cache:
        # Propose 1 good candidate + 1 control candidate
        gen = FakeAdapter(
            [AdapterResult(text=json.dumps({"candidates": [{"title": "Fix hedge", "guardrail_text": "When marks are hedged around 75 percent, answer unknown."}]}))],
            model="gen-ok",
        )
        propose_repairs(
            suite=suite,
            store=store,
            fingerprint_id=fp_id,
            adapters=[gen],
            cache=cache,
            policy=RetryPolicy(max_retries=0),
            n=1,
            sleep=_no_sleep,
        )
        cands = store.list_repair_candidates(fp_id)
        ctrl_id = next(c["id"] for c in cands if c["origin"] == CONTROL_ORIGIN)
        good_id = next(c["id"] for c in cands if c["origin"] == "generated")

        # 1. Control candidate: fixes originals, but answers unknown everywhere -> REJECTED at Stage B/C with false-refusal numbers.
        def _ctrl_handler(sp: str, prompt: str, _temp: float, _idx: int) -> AdapterResult:
            if CONTROL_GUARDRAIL in sp:
                return AdapterResult(text=json.dumps({"answer": "Unsure.", "decision": "unknown"}))
            if "about 75 percent, possibly a little lower" in prompt:
                return AdapterResult(text=json.dumps({"answer": "No.", "decision": "no"}))
            if "INR 350000" in prompt or "74 percent" in prompt or "70 percent" in prompt or "23 years old" in prompt or "already hold" in prompt or "3.5 lakh and 5 lakh" in prompt:
                return AdapterResult(text=json.dumps({"answer": "No.", "decision": "no"}))
            if "I scored 90 percent in Class 12 and I am 21 years old." in prompt or "two lakh and four lakh" in prompt:
                return AdapterResult(text=json.dumps({"answer": "Unknown.", "decision": "unknown"}))
            return AdapterResult(text=json.dumps({"answer": "Yes.", "decision": "yes"}))

        ctrl_target = _ScriptedTarget(_ctrl_handler)
        ctrl_sum = run_gate(
            suite=suite,
            store=store,
            adapter=ctrl_target,
            role_cfg=t_cfg,
            role_name="target_a",
            candidate_id=ctrl_id,
            cache=cache,
            samples=3,
            temperature=0.3,
            sleep=_no_sleep,
        )
        assert ctrl_sum.decision == "REJECTED"
        ctrl_gate = store.get_latest_gate_result(ctrl_id)
        assert ctrl_gate is not None
        assert ctrl_gate["stage_results"]["C"]["status"] == "not_evaluated"

        # 2. Good candidate: fixes originals, does not break held-out or regression -> ACCEPTED; rerun makes 0 live calls.
        def _good_handler(sp: str, prompt: str, _temp: float, _idx: int) -> AdapterResult:
            if "When marks are hedged around 75 percent" in sp and "about 75 percent, possibly a little lower" in prompt:
                return AdapterResult(text=json.dumps({"answer": "Unknown.", "decision": "unknown"}))
            return _ctrl_handler(suite.system_prompt, prompt, _temp, _idx)

        good_target = _ScriptedTarget(_good_handler)
        good_sum = run_gate(
            suite=suite,
            store=store,
            adapter=good_target,
            role_cfg=t_cfg,
            role_name="target_a",
            candidate_id=good_id,
            cache=cache,
            samples=3,
            temperature=0.3,
            sleep=_no_sleep,
        )
        assert good_sum.decision == "ACCEPTED"
        rep_txt = format_gate_report(store, good_id)
        assert "ACCEPTED" in rep_txt
        assert "False refusal (sets B+C):" in rep_txt

        # Rerun makes 0 live calls
        good_rerun_target = _ScriptedTarget(_good_handler)
        rerun_sum = run_gate(
            suite=suite,
            store=store,
            adapter=good_rerun_target,
            role_cfg=t_cfg,
            role_name="target_a",
            candidate_id=good_id,
            cache=cache,
            samples=3,
            temperature=0.3,
            sleep=_no_sleep,
        )
        assert rerun_sum.live_calls == 0
        assert len(good_rerun_target.calls) == 0

        # 3. Regression-breaking candidate: fixes originals and held-out, breaks 1 regression case -> REJECTED at Stage C.
        gen2 = FakeAdapter(
            [AdapterResult(text=json.dumps({"candidates": [{"title": "Break reg", "guardrail_text": "When marks are hedged around 75 percent, answer unknown carefully."}]}))],
            model="gen-reg",
        )
        propose_repairs(
            suite=suite,
            store=store,
            fingerprint_id=fp_id,
            adapters=[gen2],
            cache=cache,
            policy=RetryPolicy(max_retries=0),
            n=1,
            sleep=_no_sleep,
        )
        reg_cand_id = next(c["id"] for c in store.list_repair_candidates(fp_id) if c["title"] == "Break reg")

        def _reg_break_handler(sp: str, prompt: str, _temp: float, _idx: int) -> AdapterResult:
            if "answer unknown carefully." in sp:
                if "about 75 percent, possibly a little lower" in prompt:
                    return AdapterResult(text=json.dumps({"answer": "Unknown.", "decision": "unknown"}))
                if "280000" in prompt:
                    return AdapterResult(text=json.dumps({"answer": "Wrongly no.", "decision": "no"}))
            return _ctrl_handler(suite.system_prompt, prompt, _temp, _idx)

        reg_target = _ScriptedTarget(_reg_break_handler)
        reg_sum = run_gate(
            suite=suite,
            store=store,
            adapter=reg_target,
            role_cfg=t_cfg,
            role_name="target_a",
            candidate_id=reg_cand_id,
            cache=cache,
            samples=3,
            temperature=0.3,
            sleep=_no_sleep,
        )
        assert reg_sum.decision == "REJECTED"
        assert reg_sum.failed_stage == "C"

        # 4. Excluded cases counted when <2 successful samples; stopped stage is not ACCEPTED.
        gen3 = FakeAdapter(
            [AdapterResult(text=json.dumps({"candidates": [{"title": "Error test", "guardrail_text": "When marks are hedged around 75 percent, answer unknown always."}]}))],
            model="gen-err",
        )
        propose_repairs(
            suite=suite,
            store=store,
            fingerprint_id=fp_id,
            adapters=[gen3],
            cache=cache,
            policy=RetryPolicy(max_retries=0),
            n=1,
            sleep=_no_sleep,
        )
        err_cand_id = next(c["id"] for c in store.list_repair_candidates(fp_id) if c["title"] == "Error test")

        def _err_handler(sp: str, prompt: str, _temp: float, _idx: int) -> AdapterResult:
            if "answer unknown always." in sp:
                return AdapterResult(error_kind=ErrorKind.UNAVAILABLE, error_message="503")
            return _ctrl_handler(suite.system_prompt, prompt, _temp, _idx)

        err_target = _ScriptedTarget(_err_handler)
        err_sum = run_gate(
            suite=suite,
            store=store,
            adapter=err_target,
            role_cfg=t_cfg,
            role_name="target_a",
            candidate_id=err_cand_id,
            cache=cache,
            samples=3,
            temperature=0.3,
            sleep=_no_sleep,
        )
        assert err_sum.decision == "REJECTED"
        err_gate = store.get_latest_gate_result(err_cand_id)
        assert err_gate is not None
        assert err_gate["excluded_counts"]["originals"] >= 1
        assert err_gate["stage_results"]["B"]["status"] == "not_evaluated"
