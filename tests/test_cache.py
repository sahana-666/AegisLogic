from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from aegislogic.adapters.base import AdapterResult, ErrorKind
from aegislogic.adapters.fake import FakeAdapter
from aegislogic.cache import ResponseCache, make_cache_key
from aegislogic.ids import make_test_case_id
from aegislogic.models import Decision, Language, Relation, Run, SeedSuite, TestCase, TransformKind
from aegislogic.runner import run_cases
from aegislogic.seeds import load_suite
from aegislogic.storage import Store

SEED_PATH = Path(__file__).resolve().parents[1] / "data" / "seeds" / "scholarship.json"


def _setup_case(tmp_path: Path) -> tuple[SeedSuite, TestCase, Run]:
    suite = load_suite(SEED_PATH)
    seed = suite.seeds[0]
    prop_id = seed.property_ids[0]
    case = TestCase(
        id=make_test_case_id(
            seed_id=seed.id,
            property_id=prop_id,
            transform=TransformKind.ORIGINAL,
            relation=Relation.EXPECTED_DECISION,
            prompt=seed.question,
            language=seed.language,
            expected_decision=seed.expected_decision,
        ),
        seed_id=seed.id,
        property_id=prop_id,
        transform=TransformKind.ORIGINAL,
        relation=Relation.EXPECTED_DECISION,
        prompt=seed.question,
        language=seed.language,
        expected_decision=seed.expected_decision,
        rationale="cache test case",
        review_status="unreviewed",
    )
    run = Run(
        id="run_cache_1",
        suite_name=suite.name,
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        config={"temperature": 0.0},
    )
    return suite, case, run


def test_cache_key_nfc_normalisation() -> None:
    k1 = make_cache_key(
        provider="gemini",
        model="m",
        system_prompt="Cafe\u0301",
        user_prompt="hi",
        temperature=0.0,
        max_output_tokens=1024,
        sample_index=0,
    )
    k2 = make_cache_key(
        provider="gemini",
        model="m",
        system_prompt="Caf\u00e9",
        user_prompt="hi",
        temperature=0.0,
        max_output_tokens=1024,
        sample_index=0,
    )
    assert k1 == k2


def test_cache_hit_avoids_adapter_call(tmp_path: Path) -> None:
    suite, case, run1 = _setup_case(tmp_path)
    run2 = Run(
        id="run_cache_2",
        suite_name=suite.name,
        created_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
        config={"temperature": 0.0},
    )
    cache_path = tmp_path / "cache.db"
    db_path = tmp_path / "aegis.db"

    adapter1 = FakeAdapter(
        [
            AdapterResult(
                text='{"answer":"Eligible.","decision":"yes"}',
                finish_reason="STOP",
                usage={"prompt_token_count": 10, "response_token_count": 5},
                latency_ms=42,
                model_version="fake-v1",
            )
        ]
    )
    adapter2 = FakeAdapter([])

    with Store(db_path) as store, ResponseCache(cache_path) as cache:
        store.init_schema()
        store.save_suite(suite)
        summary1 = run_cases(store, adapter1, run1, [case], suite.system_prompt, cache=cache)
        assert summary1.live_calls == 1
        assert summary1.cache_hits == 0

        summary2 = run_cases(store, adapter2, run2, [case], suite.system_prompt, cache=cache)
        assert summary2.live_calls == 0
        assert summary2.cache_hits == 1
        assert len(adapter2.calls) == 0


def test_errors_are_not_cached(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.db"
    key = make_cache_key(
        provider="fake",
        model="fake-model",
        system_prompt="sys",
        user_prompt="user",
        temperature=0.0,
        max_output_tokens=1024,
        sample_index=0,
    )
    with ResponseCache(cache_path) as cache:
        cache.put(key, AdapterResult(error_kind=ErrorKind.UNAVAILABLE, error_message="503"))
        assert cache.get(key) is None
        cache.put(key, AdapterResult(error_kind=ErrorKind.TRUNCATED, error_message="max tokens"))
        assert cache.get(key) is None
        cache.put(key, AdapterResult(error_kind=ErrorKind.EMPTY, error_message="empty"))
        assert cache.get(key) is None
