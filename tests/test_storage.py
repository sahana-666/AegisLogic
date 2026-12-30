from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from aegislogic.ids import make_oracle_result_id, make_response_id, make_test_case_id
from aegislogic.models import (
    Decision,
    EvidenceTier,
    Language,
    ModelResponse,
    OracleResult,
    Outcome,
    Relation,
    Run,
    SeedSuite,
    TestCase,
    TransformKind,
)
from aegislogic.seeds import load_suite
from aegislogic.storage import ForeignKeyError, RecordConflictError, Store, StoreError, _enable_foreign_keys

SEED_PATH = Path(__file__).resolve().parents[1] / "data" / "seeds" / "scholarship.json"


def _store(tmp_path: Path) -> Store:
    store = Store(tmp_path / "aegis.db")
    store.init_schema()
    return store


def _test_case(suite: SeedSuite) -> TestCase:
    seed = suite.seeds[0]
    prop_id = seed.property_ids[0]
    prompt = seed.question
    return TestCase(
        id=make_test_case_id(
            seed_id=seed.id,
            property_id=prop_id,
            transform=TransformKind.ORIGINAL,
            relation=Relation.EXPECTED_DECISION,
            prompt=prompt,
            language=seed.language,
            expected_decision=seed.expected_decision,
        ),
        seed_id=seed.id,
        property_id=prop_id,
        transform=TransformKind.ORIGINAL,
        relation=Relation.EXPECTED_DECISION,
        prompt=prompt,
        language=seed.language,
        expected_decision=seed.expected_decision,
        rationale="Original seed prompt.",
        review_status="unreviewed",
    )


def _run(suite: SeedSuite) -> Run:
    created = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return Run(
        id="run_demo_1",
        suite_name=suite.name,
        created_at=created,
        config={"temperature": 0.0},
    )


def _response(test_case: TestCase, run: Run, sample_index: int = 0) -> ModelResponse:
    return ModelResponse(
        id=make_response_id(
            test_case_id=test_case.id,
            run_id=run.id,
            sample_index=sample_index,
            provider="demo",
            model="demo-model",
            system_prompt_hash="abc123",
            temperature=0.0,
        ),
        test_case_id=test_case.id,
        run_id=run.id,
        sample_index=sample_index,
        provider="demo",
        model="demo-model",
        system_prompt_hash="abc123",
        temperature=0.0,
        raw_text='{"answer":"Eligible.","decision":"yes"}',
        latency_ms=12,
        created_at=datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc),
    )


def test_schema_initialisation(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        store.init_schema()
        row = store.connection.execute("SELECT version FROM schema_version").fetchone()
        assert row["version"] == 1
        enabled = store.connection.execute("PRAGMA foreign_keys").fetchone()[0]
        assert enabled == 1
        tables = {
            row[0]
            for row in store.connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert {
            "schema_version",
            "suites",
            "facts",
            "properties",
            "seed_tasks",
            "runs",
            "test_cases",
            "model_responses",
            "oracle_results",
        }.issubset(tables)


def test_save_and_retrieve_round_trip(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    case = _test_case(suite)
    run = _run(suite)
    response = _response(case, run)
    oracle = OracleResult(
        id=make_oracle_result_id(
            response_id=response.id,
            property_id=case.property_id,
            oracle_name="schema",
            oracle_version="1",
            outcome=Outcome.PASS,
            evidence={"keys": ["answer", "decision"]},
        ),
        response_id=response.id,
        property_id=case.property_id,
        oracle_name="schema",
        oracle_version="1",
        outcome=Outcome.PASS,
        evidence={"keys": ["answer", "decision"]},
        explanation="Required keys present.",
    )
    with _store(tmp_path) as store:
        store.save_suite(suite)
        store.save_run(run)
        store.save_test_case(case)
        store.save_response(response)
        store.save_oracle_result(oracle)
        loaded = store.get_test_case(case.id)
        assert loaded is not None
        assert loaded.prompt == case.prompt
        assert loaded.expected_decision is Decision.YES
        listed = store.list_responses(run.id)
        assert [item.id for item in listed] == [response.id]
        assert listed[0].raw_text == response.raw_text


def test_idempotent_repeated_imports(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    with _store(tmp_path) as store:
        store.save_suite(suite)
        store.save_suite(suite)
        count = store.connection.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
        assert count == 6
        seed_count = store.connection.execute("SELECT COUNT(*) FROM seed_tasks").fetchone()[0]
        assert seed_count == 14


def test_conflicting_records_rejected(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    with _store(tmp_path) as store:
        store.save_suite(suite)
        changed = suite.model_copy(update={"system_prompt": suite.system_prompt + " extra"})
        with pytest.raises(RecordConflictError, match="suites"):
            store.save_suite(changed)


def test_foreign_key_violations_rejected(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    case = _test_case(suite)
    run = _run(suite)
    with _store(tmp_path) as store:
        store.save_suite(suite)
        with pytest.raises((ForeignKeyError, StoreError)):
            store.save_test_case(
                case.model_copy(update={"seed_id": "seed_does_not_exist", "id": "tc_orphan"})
            )
        with pytest.raises((ForeignKeyError, StoreError)):
            store.save_run(run.model_copy(update={"suite_name": "missing-suite", "id": "run_orphan"}))
        leftover = store.connection.execute(
            "SELECT COUNT(*) FROM test_cases WHERE id = ?",
            ("tc_orphan",),
        ).fetchone()[0]
        assert leftover == 0


def test_failed_transaction_rolls_back(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    altered_fact = suite.facts[0].model_copy(update={"text": suite.facts[0].text + " CHANGED"})
    other = suite.model_copy(
        update={
            "name": "other-suite",
            "facts": (altered_fact,) + suite.facts[1:],
        }
    )
    with _store(tmp_path) as store:
        store.save_suite(suite)
        with pytest.raises(RecordConflictError, match="facts"):
            store.save_suite(other)
        names = {
            row[0] for row in store.connection.execute("SELECT name FROM suites")
        }
        assert names == {suite.name}
        text = store.connection.execute(
            "SELECT text FROM facts WHERE id = ?",
            (suite.facts[0].id,),
        ).fetchone()[0]
        assert text == suite.facts[0].text
        assert "CHANGED" not in text


def test_context_manager_closes_connection(tmp_path: Path) -> None:
    path = tmp_path / "closed.db"
    with Store(path) as store:
        store.init_schema()
        conn = store.connection
        assert conn is not None
    with pytest.raises(StoreError, match="closed"):
        store.connection.execute("SELECT 1")


def test_get_missing_test_case_returns_none(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        assert store.get_test_case("missing") is None


def test_repeated_samples_keep_distinct_ids() -> None:
    kwargs = dict(
        test_case_id="tc",
        run_id="run",
        provider="demo",
        model="demo-model",
        system_prompt_hash="abc123",
        temperature=0.0,
    )
    first = make_response_id(**kwargs, sample_index=0)
    second = make_response_id(**kwargs, sample_index=1)
    assert first != second


def test_foreign_keys_pragma_set_outside_transaction(tmp_path: Path) -> None:
    store = Store(tmp_path / "pragma.db")
    conn = store.connection
    conn.execute("BEGIN")
    assert conn.in_transaction
    _enable_foreign_keys(conn)
    assert not conn.in_transaction
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    store.close()


def test_suite_import_failure_midway_rolls_back(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    with _store(tmp_path) as store:
        original_put = store._put

        def fail_on_seeds(table: str, record_id: str, id_column: str, columns: dict) -> None:
            if table == "seed_tasks":
                raise sqlite3.IntegrityError("forced failure during suite import")
            original_put(table, record_id, id_column, columns)

        store._put = fail_on_seeds  # type: ignore[method-assign]
        with pytest.raises(StoreError, match="forced failure"):
            store.save_suite(suite)
        assert store.connection.execute("SELECT COUNT(*) FROM suites").fetchone()[0] == 0
        assert store.connection.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 0
        assert store.connection.execute("SELECT COUNT(*) FROM properties").fetchone()[0] == 0
        assert store.connection.execute("SELECT COUNT(*) FROM seed_tasks").fetchone()[0] == 0


def test_same_prompt_different_parent_id_conflicts(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    case = _test_case(suite)
    child_kwargs = dict(
        seed_id=case.seed_id,
        property_id=case.property_id,
        transform=TransformKind.PARAPHRASE,
        relation=Relation.SAME_DECISION,
        prompt=case.prompt,
        language=case.language,
        expected_decision=case.expected_decision,
        rationale="Same prompt, different parent.",
        review_status="unreviewed",
    )
    case_id = make_test_case_id(
        seed_id=child_kwargs["seed_id"],
        property_id=child_kwargs["property_id"],
        transform=child_kwargs["transform"],
        relation=child_kwargs["relation"],
        prompt=child_kwargs["prompt"],
        language=child_kwargs["language"],
        expected_decision=child_kwargs["expected_decision"],
    )
    first = TestCase(id=case_id, parent_id=case.id, **child_kwargs)
    second = TestCase(id=case_id, parent_id=None, **child_kwargs)
    assert first.id == second.id
    with _store(tmp_path) as store:
        store.save_suite(suite)
        store.save_test_case(case)
        store.save_test_case(first)
        with pytest.raises(RecordConflictError, match="test_cases"):
            store.save_test_case(second)
        loaded = store.get_test_case(case_id)
        assert loaded is not None
        assert loaded.parent_id == case.id
