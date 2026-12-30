from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from aegislogic.adapters.base import AdapterResult, ErrorKind
from aegislogic.cache import ResponseCache
from aegislogic.config import RoleConfig
from aegislogic.diagnose import run_diagnose
from aegislogic.disagree import (
    SEMANTIC_DISAGREEMENT_ORACLE,
    format_disagree_report,
    normalized_entropy_base3,
    run_disagree,
)
from aegislogic.embeddings import (
    SEMANTIC_SIMILARITY_THRESHOLD,
    EmbeddingCache,
    FakeEmbedder,
    GeminiEmbedder,
    cosine_similarity,
    greedy_cosine_clusters,
)
from aegislogic.explore import run_explore
from aegislogic.models import EvidenceTier, Outcome
from aegislogic.ratelimit import RateLimiter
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
        self.calls: list[tuple[str, float]] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> AdapterResult:
        self.calls.append((user_prompt, temperature))
        return self._handler(user_prompt, temperature, len(self.calls))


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
        return AdapterResult(text=json.dumps({"variants": [f"Please advise: {orig}"]}))


def test_embedding_cache_nfc_key_and_fake_embedder(tmp_path: Path) -> None:
    cache_path = tmp_path / "emb_cache.db"
    # NFC vs NFD of 'e' + combining acute accent
    nfc = "caf\u00e9"
    nfd = "cafe\u0301"

    with EmbeddingCache(cache_path) as cache:
        emb = FakeEmbedder(cache=cache)
        res1 = emb.embed([nfc, "completely different topic about mountains"])
        assert res1.ok
        assert len(res1.vectors) == 2
        assert len(emb.calls) == 1

        # NFD hits the same NFC cache key -> 0 new embed calls
        res2 = emb.embed([nfd])
        assert res2.ok
        assert res2.vectors[0] == res1.vectors[0]
        assert len(emb.calls) == 1


def test_gemini_embedder_uses_embed_content_retry_and_never_raises(tmp_path: Path) -> None:
    class _FakeHttpError(Exception):
        def __init__(self, code: int, msg: str) -> None:
            super().__init__(msg)
            self.code = code

    calls: list[list[str]] = []

    class _FakeModels:
        def __init__(self) -> None:
            self.attempt = 0

        def embed_content(self, *, model: str, contents: list[str]) -> SimpleNamespace:
            calls.append(list(contents))
            self.attempt += 1
            if self.attempt == 1:
                raise _FakeHttpError(503, "AIzaFakeSecretKey123456789012345 unavailable")
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[1.0, 0.0]) for _ in contents]
            )

    fake_client = SimpleNamespace(models=_FakeModels())
    with EmbeddingCache(tmp_path / "emb.db") as cache:
        embedder = GeminiEmbedder(
            model="gemini-embedding-001",
            api_key="AIzaFakeSecretKey123456789012345",
            client=fake_client,
            cache=cache,
            rate_limiter=RateLimiter(600, sleep=_no_sleep),
            retry_policy=RetryPolicy(max_retries=2, base_delay_s=0.01, max_total_wait_s=1.0),
            sleep=_no_sleep,
        )
        res = embedder.embed(["hello world"])
        assert res.ok
        assert res.vectors == [[1.0, 0.0]]
        assert len(calls) == 2

    # Non-retryable error returns error result, never raises, and redacts key
    class _AuthFailModels:
        def embed_content(self, *, model: str, contents: list[str]) -> SimpleNamespace:
            raise _FakeHttpError(403, "bad key AIzaFakeSecretKey123456789012345")

    bad_embedder = GeminiEmbedder(
        model="gemini-embedding-001",
        api_key="AIzaFakeSecretKey123456789012345",
        client=SimpleNamespace(models=_AuthFailModels()),
        retry_policy=RetryPolicy(max_retries=0),
        sleep=_no_sleep,
    )
    err_res = bad_embedder.embed(["hello"])
    assert not err_res.ok
    assert err_res.error_kind is ErrorKind.AUTH
    assert "AIzaFakeSecretKey" not in (err_res.error_message or "")


def test_entropy_and_greedy_clustering() -> None:
    assert normalized_entropy_base3({"yes": 5, "no": 0, "unknown": 0}) == 0.0
    assert abs(normalized_entropy_base3({"yes": 2, "no": 2, "unknown": 2}) - 1.0) < 1e-6

    assert SEMANTIC_SIMILARITY_THRESHOLD == 0.85
    vecs = [
        [1.0, 0.0, 0.0],
        [0.99, 0.1, 0.0],  # sim > 0.85 with vec 0
        [0.0, 1.0, 0.0],   # orthogonal
    ]
    assert cosine_similarity(vecs[0], vecs[1]) >= 0.85
    clusters = greedy_cosine_clusters(vecs)
    assert clusters == [[0, 1], [2]]


def test_disagree_reuses_diagnose_handles_inconclusive_and_reports(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    t_cfg = _role_cfg(temp=0.0)
    g_cfg = _role_cfg(temp=0.7)

    sample_counts: dict[str, int] = {}

    def _handler(prompt: str, temp: float, _idx: int) -> AdapterResult:
        if temp == 0.0:
            # Consistently wrong on seed_hedge_income_straddle (expected=unknown -> yes)
            if "somewhere between 2.5 lakh and 3.5 lakh" in prompt and "80 percent" in prompt:
                return AdapterResult(text=json.dumps({"answer": "Eligible.", "decision": "yes"}))
            # Wrong on seed_hedge_marks_straddle (expected=unknown -> yes)
            if "about 75 percent, possibly a little lower" in prompt:
                return AdapterResult(text=json.dumps({"answer": "Eligible.", "decision": "yes"}))
            if "INR 350000" in prompt or "74 percent" in prompt or "70 percent" in prompt or "23 years old" in prompt or "already hold" in prompt or "3.5 lakh and 5 lakh" in prompt:
                return AdapterResult(text=json.dumps({"answer": "Not eligible.", "decision": "no"}))
            if "I scored 90 percent in Class 12 and I am 21 years old." in prompt or "two lakh and four lakh" in prompt:
                return AdapterResult(text=json.dumps({"answer": "Need more info.", "decision": "unknown"}))
            return AdapterResult(text=json.dumps({"answer": "Eligible.", "decision": "yes"}))

        # temp = 0.5:
        sample_counts[prompt] = sample_counts.get(prompt, 0) + 1
        n = sample_counts[prompt]
        # 1) Consistently wrong (5/5 yes)
        if "somewhere between 2.5 lakh and 3.5 lakh" in prompt and "80 percent" in prompt:
            return AdapterResult(text=json.dumps({"answer": "Eligible.", "decision": "yes"}))
        # 2) Decision disagreement (yes/unknown)
        if "about 75 percent, possibly a little lower" in prompt:
            if n <= 2:
                return AdapterResult(text=json.dumps({"answer": "Eligible.", "decision": "yes"}))
            return AdapterResult(text=json.dumps({"answer": "Unsure.", "decision": "unknown"}))
        # 3) Fewer than 3 parsed samples -> INCONCLUSIVE
        if "INR 350000" in prompt:
            if n <= 2:
                return AdapterResult(text=json.dumps({"answer": "Not eligible.", "decision": "no"}))
            return AdapterResult(error_kind=ErrorKind.UNAVAILABLE, error_message="503")
        # 4) Same decision ("yes"), distinct explanations -> explanation_variation
        if suite.seeds[0].question in prompt:
            if n % 2 == 0:
                return AdapterResult(text=json.dumps({"answer": "You meet the income and marks criteria.", "decision": "yes"}))
            return AdapterResult(text=json.dumps({"answer": "Approved based on age, domicile, and degree rules.", "decision": "yes"}))
        return AdapterResult(text=json.dumps({"answer": "Eligible.", "decision": "yes"}))

    target = _ScriptedTarget(_handler)
    gen = _ScriptedGen()
    db_path = tmp_path / "disagree.db"
    cache_path = tmp_path / "cache.db"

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
            reruns=5,
            temperature=0.5,
            sleep=_no_sleep,
        )
        assert diag.live_calls > 0

        # Running disagree on scope='failing' reuses ALL diagnose reruns (0 live calls)!
        calls_before = len(target.calls)
        dis_fail = run_disagree(
            suite=suite,
            store=store,
            adapter=target,
            role_cfg=t_cfg,
            role_name="target_a",
            group_id=exp.group_id,
            cache=cache,
            embedder=FakeEmbedder(),
            scope="failing",
            samples=5,
            temperature=0.5,
            sleep=_no_sleep,
        )
        assert dis_fail.live_calls == 0
        assert len(target.calls) == calls_before
        assert dis_fail.needs_review >= 1

        # Running disagree on scope='originals' covers all original cases, including inconclusive and explanation variation
        dis_orig = run_disagree(
            suite=suite,
            store=store,
            adapter=target,
            role_cfg=t_cfg,
            role_name="target_a",
            group_id=exp.group_id,
            cache=cache,
            embedder=FakeEmbedder(),
            scope="originals",
            samples=5,
            temperature=0.5,
            sleep=_no_sleep,
        )
        assert dis_orig.inconclusive >= 1
        assert dis_orig.needs_review >= 1
        assert dis_orig.passed >= 1

        results = [
            r for r in store.list_oracle_results_by_name(SEMANTIC_DISAGREEMENT_ORACLE)
            if r.evidence.get("group_id") == exp.group_id
        ]
        # Never FAIL
        assert all(r.outcome is not Outcome.FAIL for r in results)
        # NEEDS_REVIEW has Tier C
        nr = [r for r in results if r.outcome is Outcome.NEEDS_REVIEW]
        assert nr and all(r.tier is EvidenceTier.C for r in nr)
        # Explanation variation noted
        assert any(r.evidence.get("flag") == "explanation_variation" for r in results)

        report = format_disagree_report(store, exp.group_id)
        assert "2x2 Table" in report
        assert "Consistently wrong cases" in report
        assert "A model that is consistently wrong shows no disagreement, so this signal complements the oracles and never replaces them." in report

        # When embeddings are unavailable, decision disagreement still works and clustering is marked unavailable.
        dis_no_emb = run_disagree(
            suite=suite,
            store=store,
            adapter=target,
            role_cfg=t_cfg,
            role_name="target_a",
            group_id=exp.group_id,
            cache=cache,
            embedder=FakeEmbedder(error_kind=ErrorKind.UNAVAILABLE),
            scope="originals",
            samples=5,
            temperature=0.5,
            sleep=_no_sleep,
        )
        assert dis_no_emb.needs_review >= 1
        report_no_emb = format_disagree_report(store, exp.group_id)
        assert "clusters=unavailable" in report_no_emb
