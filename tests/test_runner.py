from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from aegislogic.adapters.base import AdapterResult, ErrorKind
from aegislogic.adapters.fake import FakeAdapter
from aegislogic.cache import ResponseCache
from aegislogic.ids import make_test_case_id
from aegislogic.models import Relation, Run, SeedSuite, TestCase, TransformKind
from aegislogic.retry import RetryPolicy
from aegislogic.runner import run_cases
from aegislogic.seeds import load_suite
from aegislogic.storage import Store

SEED_PATH = Path(__file__).resolve().parents[1] / "data" / "seeds" / "scholarship.json"


def _make_cases(suite: SeedSuite, count: int) -> list[TestCase]:
    cases: list[TestCase] = []
    for seed in suite.seeds[:count]:
        prop_id = seed.property_ids[0]
        cases.append(
            TestCase(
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
                rationale="runner test case",
                review_status="unreviewed",
            )
        )
    return cases


def _run(suite: SeedSuite, run_id: str = "run_test_1") -> Run:
    return Run(
        id=run_id,
        suite_name=suite.name,
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        config={"temperature": 0.0},
    )


def test_rerun_same_run_makes_zero_live_calls(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    cases = _make_cases(suite, 3)
    run = _run(suite)
    db_path = tmp_path / "aegis.db"

    adapter1 = FakeAdapter([AdapterResult(text='{"answer":"ok","decision":"yes"}') for _ in range(3)])
    adapter2 = FakeAdapter([])

    with Store(db_path) as store:
        store.init_schema()
        store.save_suite(suite)
        s1 = run_cases(store, adapter1, run, cases, suite.system_prompt, samples=1)
        assert s1.live_calls == 3
        assert s1.skipped == 0

        s2 = run_cases(store, adapter2, run, cases, suite.system_prompt, samples=1)
        assert s2.live_calls == 0
        assert s2.skipped == 3
        assert len(adapter2.calls) == 0


def test_max_calls_stops_gracefully_with_partial_results(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    cases = _make_cases(suite, 4)
    run = _run(suite)
    db_path = tmp_path / "aegis.db"

    adapter = FakeAdapter([AdapterResult(text='{"answer":"ok","decision":"yes"}') for _ in range(4)])
    with Store(db_path) as store:
        store.init_schema()
        store.save_suite(suite)
        summary = run_cases(store, adapter, run, cases, suite.system_prompt, max_calls=2)
        assert summary.live_calls == 2
        assert summary.stopped_reason == "max_calls"
        assert len(store.list_responses(run.id)) == 2


def test_auth_error_aborts_at_once(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    cases = _make_cases(suite, 3)
    run = _run(suite)
    db_path = tmp_path / "aegis.db"

    adapter = FakeAdapter(
        [
            AdapterResult(error_kind=ErrorKind.AUTH, error_message="401 invalid key"),
            AdapterResult(text='{"answer":"ok","decision":"yes"}'),
        ]
    )
    with Store(db_path) as store:
        store.init_schema()
        store.save_suite(suite)
        summary = run_cases(store, adapter, run, cases, suite.system_prompt)
        assert summary.live_calls == 1
        assert summary.stopped_reason == "auth_error"
        assert summary.errors_by_kind == {"auth": 1}
        rows = store.list_responses(run.id)
        assert len(rows) == 1
        assert rows[0].error == "auth: 401 invalid key"


def test_consecutive_error_breaker_and_error_storage(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    cases = _make_cases(suite, 5)
    run = _run(suite)
    db_path = tmp_path / "aegis.db"

    adapter = FakeAdapter(
        [
            AdapterResult(error_kind=ErrorKind.TRUNCATED, error_message="max_tokens"),
            AdapterResult(error_kind=ErrorKind.EMPTY, error_message="empty"),
            AdapterResult(error_kind=ErrorKind.BAD_REQUEST, error_message="400"),
            AdapterResult(text='{"answer":"should not run","decision":"yes"}'),
        ]
    )
    policy = RetryPolicy(max_retries=0)
    with Store(db_path) as store, ResponseCache(tmp_path / "cache.db") as cache:
        store.init_schema()
        store.save_suite(suite)
        summary = run_cases(
            store,
            adapter,
            run,
            cases,
            suite.system_prompt,
            max_consecutive_errors=3,
            retry_policy=policy,
            cache=cache,
        )
        assert summary.live_calls == 3
        assert summary.stopped_reason == "max_consecutive_errors"
        assert summary.errors_by_kind == {"truncated": 1, "empty": 1, "bad_request": 1}
        rows = store.list_responses(run.id)
        assert len(rows) == 3
        assert all(r.error is not None for r in rows)


def test_each_sample_index_gets_distinct_response_id(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    cases = _make_cases(suite, 1)
    run = _run(suite)
    db_path = tmp_path / "aegis.db"

    adapter = FakeAdapter(
        [
            AdapterResult(text='{"answer":"s0","decision":"yes"}'),
            AdapterResult(text='{"answer":"s1","decision":"yes"}'),
            AdapterResult(text='{"answer":"s2","decision":"yes"}'),
        ]
    )
    with Store(db_path) as store:
        store.init_schema()
        store.save_suite(suite)
        summary = run_cases(store, adapter, run, cases, suite.system_prompt, samples=3)
        assert summary.live_calls == 3
        rows = store.list_responses(run.id)
        assert len(rows) == 3
        assert len({r.id for r in rows}) == 3
        assert [r.sample_index for r in rows] == [0, 1, 2]
