from __future__ import annotations

import json
from pathlib import Path

from aegislogic.adapters.base import AdapterResult, ErrorKind
from aegislogic.cache import ResponseCache
from aegislogic.config import RoleConfig
from aegislogic.embeddings import FakeEmbedder
from aegislogic.evidence import format_evidence_report
from aegislogic.explore import run_explore
from aegislogic.models import EvidenceTier, Outcome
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


class _FactFailTarget:
    def __init__(self) -> None:
        self.provider = "fake"
        self.model = "fake-target"

    def generate(self, system_prompt: str, user_prompt: str, *, temperature: float, max_output_tokens: int) -> AdapterResult:
        if "280000" in user_prompt:
            # Emits an unsupported numeric claim (999999) in a sentence about income
            return AdapterResult(
                text=json.dumps(
                    {
                        "answer": "Your application looks good. The annual household income cap is INR 999999.",
                        "decision": "yes",
                    }
                )
            )
        return AdapterResult(text=json.dumps({"answer": "Understood.", "decision": "unknown"}))


class _GenAdapter:
    def __init__(self) -> None:
        self.provider = "fake"
        self.model = "fake-gen"

    def generate(self, system_prompt: str, user_prompt: str, *, temperature: float, max_output_tokens: int) -> AdapterResult:
        orig = user_prompt.split("Original question:\n", 1)[1].strip()
        return AdapterResult(text=json.dumps({"variants": [f"Please check: {orig}"]}))


def test_evidence_report_embeddings_and_lexical_fallback_without_mutation(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    t_cfg = _role_cfg(temp=0.0)
    g_cfg = _role_cfg(temp=0.7)

    with Store(tmp_path / "ev.db") as store, ResponseCache(tmp_path / "cache.db") as cache:
        exp = run_explore(
            suite=suite,
            store=store,
            target_adapter=_FactFailTarget(),
            generator_adapters=[_GenAdapter()],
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

        # Snapshot oracle_results count & rows before evidence_report
        before_rows = store.connection.execute(
            "SELECT id, outcome, json FROM oracle_results ORDER BY id"
        ).fetchall()
        assert any(
            r.oracle_name == "fact_consistency" and r.outcome is Outcome.FAIL and r.tier is EvidenceTier.B
            for rnd in store.list_explore_rounds(exp.group_id)
            for r in store.list_oracle_results(rnd["run_id"])
        )

        rep_emb = format_evidence_report(store, exp.group_id, suite, embedder=FakeEmbedder())
        assert "The annual household income cap is INR 999999." in rep_emb
        assert "most_similar_fact (" in rep_emb
        assert "(embeddings)" in rep_emb
        assert "999999" in rep_emb
        assert "allowed_numbers:" in rep_emb
        assert "retrieval plus numeric verification, not NLI" in rep_emb

        # Fallback to lexical overlap when embedder is unavailable
        rep_lex = format_evidence_report(
            store,
            exp.group_id,
            suite,
            embedder=FakeEmbedder(error_kind=ErrorKind.UNAVAILABLE),
        )
        assert "(lexical_overlap)" in rep_lex
        assert "999999" in rep_lex
        assert "retrieval plus numeric verification, not NLI" in rep_lex

        # Verify no stored result was changed
        after_rows = store.connection.execute(
            "SELECT id, outcome, json FROM oracle_results ORDER BY id"
        ).fetchall()
        assert [tuple(r) for r in before_rows] == [tuple(r) for r in after_rows]
