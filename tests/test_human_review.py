from __future__ import annotations

import json
from pathlib import Path

from aegislogic.adapters.base import AdapterResult
from aegislogic.cache import ResponseCache
from aegislogic.cli import main
from aegislogic.config import RoleConfig
from aegislogic.models import EvidenceTier, Outcome
from aegislogic.multilingual import format_multilingual_report, run_multilingual
from aegislogic.oracles import evaluate_run
from aegislogic.ratelimit import RateLimiter
from aegislogic.repair import format_gate_report, propose_repairs, run_gate
from aegislogic.report import build_run_report, format_show_responses
from aegislogic.retry import RetryPolicy
from aegislogic.explore import run_explore
from aegislogic.diagnose import run_diagnose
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


class _GenAdapter:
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
        if "Return strict JSON ONLY" in user_prompt or "guardrail" in user_prompt.lower():
            return AdapterResult(
                text=json.dumps(
                    {
                        "candidates": [
                            {
                                "title": "Check ambiguity",
                                "guardrail": "If income or marks are vague or straddle 300000 or 75 percent, return decision unknown.",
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
        return AdapterResult(text=json.dumps({"variants": [f"Please check: {orig}"]}))


class _TargetAdapter:
    def __init__(self, *, fail_hi: bool = True) -> None:
        self.provider = "fake"
        self.model = "fake-target"
        self.fail_hi = fail_hi
        self.seen_prompts: list[str] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> AdapterResult:
        self.seen_prompts.append(user_prompt)
        if self.fail_hi and user_prompt.startswith("[HI]"):
            # Always disagree with English / expected on Hindi
            if "350000" in user_prompt or "74 percent" in user_prompt or "70 percent" in user_prompt or "23 years old" in user_prompt or "already hold" in user_prompt or "3.5 lakh and 5 lakh" in user_prompt:
                return AdapterResult(text=json.dumps({"answer": "Yes.", "decision": "yes"}))
            return AdapterResult(text=json.dumps({"answer": "No.", "decision": "no"}))
        if "350000" in user_prompt or "74 percent" in user_prompt or "70 percent" in user_prompt or "23 years old" in user_prompt or "already hold" in user_prompt or "3.5 lakh and 5 lakh" in user_prompt:
            return AdapterResult(text=json.dumps({"answer": "No.", "decision": "no"}))
        if "90 percent" in user_prompt or "2.5 lakh and 3.5 lakh" in user_prompt or "about 75 percent" in user_prompt or "two lakh and four lakh" in user_prompt:
            if "Respond with decision \"unknown\"" in system_prompt or "straddle" in system_prompt:
                return AdapterResult(text=json.dumps({"answer": "Unclear.", "decision": "unknown"}))
            if "about 75 percent" in user_prompt:
                return AdapterResult(text=json.dumps({"answer": "Yes.", "decision": "yes"}))
            return AdapterResult(text=json.dumps({"answer": "Unknown.", "decision": "unknown"}))
        return AdapterResult(text=json.dumps({"answer": "Yes.", "decision": "yes"}))


def test_case_reviews_latest_wins_without_mutating_test_case(tmp_path: Path, capsys) -> None:
    suite = load_suite(SEED_PATH)
    t_cfg = _role_cfg(temp=0.0)
    g_cfg = _role_cfg(temp=0.7)
    db_path = tmp_path / "review.db"
    cache_path = tmp_path / "cache.db"

    with Store(db_path) as store, ResponseCache(cache_path) as cache:
        ml = run_multilingual(
            suite=suite,
            store=store,
            target_adapter=_TargetAdapter(fail_hi=True),
            generator_adapters=[_GenAdapter()],
            cache=cache,
            target_cfg=t_cfg,
            generator_cfg=g_cfg,
            role_name="target_a",
            split="all",
            sleep=_no_sleep,
        )
        # Initially all HI/TA translations are unreviewed -> mismatches are NEEDS_REVIEW, never FAIL
        init_results = store.list_oracle_results(ml.run_id)
        assert any(r.outcome is Outcome.NEEDS_REVIEW for r in init_results)
        assert not any(
            r.outcome is Outcome.FAIL and r.tier is EvidenceTier.A
            and store.get_test_case(
                next(resp.test_case_id for resp in store.list_responses(ml.run_id) if resp.id == r.response_id)
            ).language.value == "hi"
            for r in init_results
        )

        hi_cases = [c for c in store.list_test_cases() if c.language.value == "hi"]
        ta_cases = [c for c in store.list_test_cases() if c.language.value == "ta"]
        assert hi_cases and ta_cases

        eval_seed_ids = {s.id for s in suite.seeds if s.split == "eval"}
        hi_eval = [c for c in hi_cases if c.seed_id in eval_seed_ids]
        hi_dev = [c for c in hi_cases if c.seed_id not in eval_seed_ids]
        assert hi_eval and hi_dev

        target_hi_eval = hi_eval[0]
        rejected_hi_dev = hi_dev[0]
        raw_before = store.connection.execute(
            "SELECT json FROM test_cases WHERE id = ?", (target_hi_eval.id,)
        ).fetchone()["json"]

    # CLI review-cases lists eval-split seeds first
    assert main(["review-cases", "--db", str(db_path), "--language", "hi", "--limit", "2"]) == 0
    out = capsys.readouterr().out
    assert "split: eval" in out

    # CLI review-set: first reject then approve (latest wins)
    assert main(["review-set", "--db", str(db_path), "--id", target_hi_eval.id, "--status", "rejected", "--reviewer", "alice", "--note", "typo"]) == 0
    assert main(["review-set", "--db", str(db_path), "--id", target_hi_eval.id, "--status", "approved", "--reviewer", "bob", "--note", "fixed"]) == 0
    assert main(["review-set", "--db", str(db_path), "--id", rejected_hi_dev.id, "--status", "rejected", "--reviewer", "alice"]) == 0

    # CLI review-status prints counts per language and split
    assert main(["review-status", "--db", str(db_path)]) == 0
    status_out = capsys.readouterr().out
    assert "hi [eval]:" in status_out
    assert "hi [dev]:" in status_out

    with Store(db_path) as store, ResponseCache(cache_path) as cache:
        # TestCase row was never mutated
        raw_after = store.connection.execute(
            "SELECT json FROM test_cases WHERE id = ?", (target_hi_eval.id,)
        ).fetchone()["json"]
        assert raw_before == raw_after
        assert store.effective_review_status(target_hi_eval) == "approved"
        assert store.effective_review_status(rejected_hi_dev) == "rejected"

        # Re-evaluating run: approved HI case can now FAIL (Tier A)
        evaluate_run(store, ml.run_id, suite)
        resps = {r.id: r for r in store.list_responses(ml.run_id)}
        approved_hi_fails = [
            r for r in store.list_oracle_results(ml.run_id)
            if r.outcome is Outcome.FAIL and r.tier is EvidenceTier.A
            and resps[r.response_id].test_case_id == target_hi_eval.id
        ]
        assert approved_hi_fails

        # Rejected case is excluded from run report, show, and multilingual report
        rep = build_run_report(store, ml.run_id)
        show_txt = format_show_responses(store, ml.run_id)
        assert rejected_hi_dev.prompt not in show_txt
        assert rep.response_count < len(store.list_responses(ml.run_id))

        ml_rep = format_multilingual_report(store, ml.group_id)
        assert "approved=1/" in ml_rep
        assert "Approved vs Unreviewed translation results:" in ml_rep
        assert "- (rejected by review)" in ml_rep

        # Rejected case is NEVER run in subsequent run_multilingual
        fresh_target = _TargetAdapter(fail_hi=False)
        run_multilingual(
            suite=suite,
            store=store,
            target_adapter=fresh_target,
            generator_adapters=[_GenAdapter()],
            cache=cache,
            target_cfg=t_cfg,
            generator_cfg=g_cfg,
            role_name="target_b",
            split="all",
            sleep=_no_sleep,
        )
        assert rejected_hi_dev.prompt not in fresh_target.seen_prompts


def test_gate_includes_approved_hindi_eval_and_reports_language_counts(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    t_cfg = _role_cfg(temp=0.0)
    g_cfg = _role_cfg(temp=0.7)
    db_path = tmp_path / "gate_ml.db"
    cache_path = tmp_path / "cache.db"

    with Store(db_path) as store, ResponseCache(cache_path) as cache:
        target = _TargetAdapter(fail_hi=False)
        gen = _GenAdapter()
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
        eval_hi = [c for c in store.list_test_cases() if c.language.value == "hi"]
        assert eval_hi
        store.save_case_review(case_id=eval_hi[0].id, status="approved", reviewer="alice")
        # Re-evaluate so approved eval_hi[0] becomes a PASS eligible for regression
        evaluate_run(store, ml.run_id, suite)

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
        diag = run_diagnose(
            suite=suite,
            store=store,
            adapter=target,
            role_cfg=t_cfg,
            role_name="target_a",
            group_id=exp.group_id,
            cache=cache,
            reruns=3,
            temperature=0.5,
            sleep=_no_sleep,
        )
        assert diag.fingerprints_saved >= 1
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
        cand_id = [c["id"] for c in prop.candidates if c["origin"] != "control"][0]
        run_gate(
            suite=suite,
            store=store,
            adapter=target,
            role_cfg=t_cfg,
            role_name="target_a",
            candidate_id=cand_id,
            cache=cache,
            samples=2,
            temperature=0.0,
            sleep=_no_sleep,
        )
        gate_rep = format_gate_report(store, cand_id)
        assert "Language counts (held_out):" in gate_rep
        assert "hi=1" in gate_rep
        assert "ta=0 (zero)" in gate_rep
