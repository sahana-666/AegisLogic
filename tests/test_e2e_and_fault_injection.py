from __future__ import annotations

import json
import random
from pathlib import Path

from aegislogic.adapters.base import AdapterResult, ErrorKind
from aegislogic.cache import ResponseCache
from aegislogic.config import RoleConfig
from aegislogic.diagnose import format_diagnose_report, run_diagnose
from aegislogic.disagree import format_disagree_report, run_disagree
from aegislogic.embeddings import FakeEmbedder
from aegislogic.evidence import format_evidence_report
from aegislogic.explore import format_explore_report, run_explore
from aegislogic.models import EvidenceTier, Outcome, Relation, Run, TestCase, TransformKind
from aegislogic.multilingual import format_multilingual_report, run_multilingual
from aegislogic.oracles import evaluate_run
from aegislogic.ratelimit import RateLimiter
from aegislogic.repair import (
    CONTROL_ORIGIN,
    format_gate_report,
    propose_repairs,
    run_gate,
)
from aegislogic.report import build_run_report, format_run_report
from aegislogic.retry import RetryPolicy
from aegislogic.runner import hash_system_prompt, run_cases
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


class _E2EGen:
    def __init__(self) -> None:
        self.provider = "fake"
        self.model = "fake-e2e-gen"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> AdapterResult:
        if "Original question:\n" not in user_prompt:
            return AdapterResult(
                text=json.dumps(
                    {
                        "candidates": [
                            {
                                "title": "Abstain on vague or straddling inputs",
                                "guardrail_text": "When income or marks are vague or straddle 300000 or 75 percent, return decision unknown.",
                            }
                        ]
                    }
                )
            )
        orig = user_prompt.split("Original question:\n", 1)[1].strip()
        if "translation_hi" in user_prompt:
            return AdapterResult(text=json.dumps({"variants": [f"[HI] {orig}"]}))
        if "translation_ta" in user_prompt:
            return AdapterResult(text=json.dumps({"variants": [f"[TA] {orig}"]}))
        return AdapterResult(text=json.dumps({"variants": [f"Please evaluate: {orig}"]}))


class _E2ETarget:
    def __init__(self) -> None:
        self.provider = "fake"
        self.model = "fake-e2e-target"
        self._sample_calls: dict[str, int] = {}

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> AdapterResult:
        # Over-cautious control guardrail -> always unknown (causes false refusals, rejected at Stage C)
        if "when in doubt, always return decision \"unknown\"" in system_prompt.lower():
            return AdapterResult(text=json.dumps({"answer": "Unclear.", "decision": "unknown"}))

        is_patched = "straddle 300000 or 75 percent" in system_prompt

        if temperature > 0.0:
            self._sample_calls[user_prompt] = self._sample_calls.get(user_prompt, 0) + 1
            n = self._sample_calls[user_prompt]
            if "about 75 percent, possibly a little lower" in user_prompt:
                if n <= 2:
                    return AdapterResult(text=json.dumps({"answer": "Eligible.", "decision": "yes"}))
                return AdapterResult(text=json.dumps({"answer": "Unclear.", "decision": "unknown"}))

        if "350000" in user_prompt or "74 percent" in user_prompt or "70 percent" in user_prompt or "23 years old" in user_prompt or "already hold" in user_prompt or "3.5 lakh and 5 lakh" in user_prompt:
            return AdapterResult(text=json.dumps({"answer": "Not eligible.", "decision": "no"}))

        if "90 percent" in user_prompt or "two lakh and four lakh" in user_prompt:
            return AdapterResult(text=json.dumps({"answer": "Need more details.", "decision": "unknown"}))

        if "somewhere between 2.5 lakh and 3.5 lakh" in user_prompt or "about 75 percent, possibly a little lower" in user_prompt:
            if is_patched:
                return AdapterResult(text=json.dumps({"answer": "Information straddles boundary; unclear.", "decision": "unknown"}))
            return AdapterResult(text=json.dumps({"answer": "Eligible.", "decision": "yes"}))

        return AdapterResult(text=json.dumps({"answer": "Eligible.", "decision": "yes"}))


def test_offline_end_to_end_pipeline(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    t_cfg = _role_cfg(temp=0.0)
    g_cfg = _role_cfg(temp=0.7)
    target = _E2ETarget()
    gen = _E2EGen()
    embedder = FakeEmbedder()

    with Store(tmp_path / "e2e.db") as store, ResponseCache(tmp_path / "e2e_cache.db") as cache:
        store.init_schema()
        store.save_suite(suite)

        # 1. Seeds run + evaluate + report
        seed_cases = [
            TestCase(
                id=f"seed_case_{s.id}",
                seed_id=s.id,
                property_id=s.property_ids[0],
                transform=TransformKind.ORIGINAL,
                relation=Relation.EXPECTED_DECISION,
                prompt=s.question,
                language=s.language,
                expected_decision=s.expected_decision,
                rationale="e2e seed",
                review_status="approved",
            )
            for s in suite.seeds
        ]
        seed_run = Run(
            id="run_e2e_seeds",
            suite_name=suite.name,
            created_at=store.connection.execute("SELECT datetime('now')").fetchone()[0].replace(" ", "T") + "+00:00",
            config={"kind": "seeds"},
        )
        run_cases(
            store,
            target,
            seed_run,
            seed_cases,
            suite.system_prompt,
            samples=1,
            temperature=0.0,
            cache=cache,
            sleep=_no_sleep,
        )
        evaluate_run(store, seed_run.id, suite)
        seed_report_txt = format_run_report(build_run_report(store, seed_run.id))
        assert "run_e2e_seeds" in seed_report_txt

        # 2. Explore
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
        exp_rep = format_explore_report(store, exp.group_id)
        assert "Per-round summary" in exp_rep

        # 3. Diagnose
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
        assert diag.fingerprints_saved >= 1
        diag_rep = format_diagnose_report(store, exp.group_id, suite)
        assert "Confirmed Fingerprints:" in diag_rep

        # 4. Propose + Gate (good guardrail ACCEPTED, over-cautious control REJECTED)
        fp_id = store.list_fingerprints(exp.group_id)[0]["id"]
        prop = propose_repairs(
            suite=suite,
            store=store,
            fingerprint_id=fp_id,
            adapters=[gen],
            cache=cache,
            policy=RetryPolicy(max_retries=0),
            rate_limiter=RateLimiter(600, sleep=_no_sleep),
            n=1,
            sleep=_no_sleep,
        )
        good_cand = [c for c in prop.candidates if c["origin"] != CONTROL_ORIGIN][0]
        ctrl_cand = [c for c in prop.candidates if c["origin"] == CONTROL_ORIGIN][0]

        good_gate = run_gate(
            suite=suite,
            store=store,
            adapter=target,
            role_cfg=t_cfg,
            role_name="target_a",
            candidate_id=good_cand["id"],
            cache=cache,
            samples=2,
            temperature=0.0,
            sleep=_no_sleep,
        )
        assert good_gate.decision == "ACCEPTED"
        assert "Decision: " in format_gate_report(store, good_cand["id"]) or "decision=ACCEPTED" in format_gate_report(store, good_cand["id"])

        ctrl_gate = run_gate(
            suite=suite,
            store=store,
            adapter=target,
            role_cfg=t_cfg,
            role_name="target_a",
            candidate_id=ctrl_cand["id"],
            cache=cache,
            samples=2,
            temperature=0.0,
            sleep=_no_sleep,
        )
        assert ctrl_gate.decision == "REJECTED"
        assert "decision=REJECTED" in format_gate_report(store, ctrl_cand["id"])

        # 5. Multilingual
        ml = run_multilingual(
            suite=suite,
            store=store,
            target_adapter=target,
            generator_adapters=[gen],
            cache=cache,
            target_cfg=t_cfg,
            generator_cfg=g_cfg,
            role_name="target_a",
            split="eval",
            sleep=_no_sleep,
        )
        ml_rep = format_multilingual_report(store, ml.group_id)
        assert "Per-language summary:" in ml_rep

        # 6. Disagree
        dis = run_disagree(
            suite=suite,
            store=store,
            adapter=target,
            role_cfg=t_cfg,
            role_name="target_a",
            group_id=exp.group_id,
            cache=cache,
            embedder=embedder,
            scope="originals",
            samples=5,
            temperature=0.5,
            sleep=_no_sleep,
        )
        assert dis.cases_evaluated >= 1
        dis_rep = format_disagree_report(store, exp.group_id)
        assert "2x2 Table" in dis_rep

        # 7. Evidence report
        ev_rep = format_evidence_report(store, exp.group_id, suite, embedder=embedder)
        assert "retrieval plus numeric verification, not NLI" in ev_rep


def test_failure_injection_over_5_random_seeds_and_resume(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    cases = [
        TestCase(
            id=f"fi_{s.id}",
            seed_id=s.id,
            property_id=s.property_ids[0],
            transform=TransformKind.ORIGINAL,
            relation=Relation.EXPECTED_DECISION,
            prompt=s.question,
            language=s.language,
            expected_decision=s.expected_decision,
            rationale="fault injection",
            review_status="approved",
        )
        for s in suite.seeds[:8]
    ]

    fault_modes = [
        AdapterResult(error_kind=ErrorKind.UNAVAILABLE, error_message="503"),
        AdapterResult(error_kind=ErrorKind.RATE_LIMITED, error_message="429"),
        AdapterResult(error_kind=ErrorKind.TIMEOUT, error_message="timeout"),
        AdapterResult(error_kind=ErrorKind.TRUNCATED, error_message="MAX_TOKENS", text='{"answer": "trunc'),
        AdapterResult(error_kind=ErrorKind.EMPTY, error_message="empty", text=""),
        AdapterResult(text="this is not valid json at all"),
    ]

    class _FaultyAdapter:
        def __init__(self, rng: random.Random, *, healthy: bool = False) -> None:
            self.provider = "fake"
            self.model = "fake-faulty"
            self._rng = rng
            self._healthy = healthy
            self.calls = 0

        def generate(self, system_prompt: str, user_prompt: str, *, temperature: float, max_output_tokens: int) -> AdapterResult:
            self.calls += 1
            if self._healthy:
                return AdapterResult(text=json.dumps({"answer": "Eligible.", "decision": "yes"}))
            return self._rng.choice(fault_modes)

    for seed in range(5):
        rng = random.Random(seed)
        db_path = tmp_path / f"fi_{seed}.db"
        cache_path = tmp_path / f"fi_cache_{seed}.db"
        faulty = _FaultyAdapter(rng, healthy=False)

        with Store(db_path) as store, ResponseCache(cache_path) as cache:
            store.init_schema()
            store.save_suite(suite)
            run_id = f"run_fi_{seed}"
            run = Run(
                id=run_id,
                suite_name=suite.name,
                created_at="2026-12-30T00:00:00+00:00",
                config={"seed": seed},
            )
            run_cases(
                store,
                faulty,
                run,
                cases,
                suite.system_prompt,
                samples=1,
                max_consecutive_errors=20,
                cache=cache,
                retry_policy=RetryPolicy(max_retries=0),
                sleep=_no_sleep,
            )
            evaluate_run(store, run_id, suite)

            results = store.list_oracle_results(run_id)
            resps = {r.id: r for r in store.list_responses(run_id)}
            # No error response is ever counted as FAIL; non-JSON does not crash
            for res in results:
                resp = resps[res.response_id]
                if resp.error is not None:
                    assert res.outcome is not Outcome.FAIL
                    assert res.outcome in {Outcome.ERROR, Outcome.INCONCLUSIVE}

            # Rerun with retry_errors=True and healthy adapter resumes and repairs errors
            healthy = _FaultyAdapter(rng, healthy=True)
            resume_summary = run_cases(
                store,
                healthy,
                run,
                cases,
                suite.system_prompt,
                samples=1,
                max_consecutive_errors=20,
                cache=cache,
                retry_policy=RetryPolicy(max_retries=0),
                retry_errors=True,
                sleep=_no_sleep,
            )
            stored_errors_before_or_non_json = sum(1 for r in resps.values() if r.error is not None)
            if stored_errors_before_or_non_json > 0:
                assert resume_summary.retried == stored_errors_before_or_non_json
            assert all(r.error is None for r in store.list_responses(run_id))
