from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

import pytest

from aegislogic.adapters.base import AdapterResult, ErrorKind
from aegislogic.adapters.fake import FakeAdapter
from aegislogic.adapters.gemini import extract_retry_after_seconds
from aegislogic.cache import ResponseCache
from aegislogic.cli import main
from aegislogic.config import RoleConfig
from aegislogic.doctor import run_doctor
from aegislogic.models import Decision, Language, PropertyKind, Relation, Run, SeedSuite, TestCase, TransformKind
from aegislogic.ratelimit import ModelCooldownTracker
from aegislogic.retry import GenerateRequest, RetryPolicy, call_with_retry
from aegislogic.runner import run_cases
from aegislogic.storage import Store, backup_database

SEED_PATH = Path(__file__).resolve().parents[1] / "data" / "seeds" / "scholarship.json"


def _no_sleep(_seconds: float) -> None:
    return None


def test_sqlite_wal_busy_timeout_and_indexes(tmp_path: Path) -> None:
    db_path = tmp_path / "wal.db"
    with Store(db_path) as store:
        store.init_schema()
        mode = store.connection.execute("PRAGMA journal_mode").fetchone()[0]
        timeout = store.connection.execute("PRAGMA busy_timeout").fetchone()[0]
        assert str(mode).lower() == "wal"
        assert int(timeout) == 5000

        indexes = {
            row["name"]
            for row in store.connection.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
        assert {
            "idx_test_cases_language",
            "idx_test_cases_transform",
            "idx_responses_model",
            "idx_oracles_name",
            "idx_oracles_outcome",
            "idx_case_reviews_case",
        }.issubset(indexes)


def test_rate_limit_retry_after_and_20s_floor() -> None:
    class _ExcWithHeader(Exception):
        def __init__(self, headers: dict[str, str]) -> None:
            super().__init__("429")
            self.headers = headers

    assert extract_retry_after_seconds(_ExcWithHeader({"Retry-After": "37"})) == 37.0

    # Honours Retry-After when present
    adapter1 = FakeAdapter(
        [
            AdapterResult(error_kind=ErrorKind.RATE_LIMITED, error_message="429", retry_after_s=35.0),
            AdapterResult(text='{"answer":"ok","decision":"yes"}'),
        ]
    )
    sleeps1: list[float] = []
    policy = RetryPolicy(max_retries=3, base_delay_s=4.0, max_total_wait_s=120.0, jitter_fraction=0.0, rate_limit_min_wait_s=20.0)
    res1, _ = call_with_retry(adapter1, GenerateRequest("s", "u", 0.0, 64), policy, sleep=sleeps1.append, rng=random.Random(0))
    assert res1.ok
    assert sleeps1 == [35.0]

    # Waits at least 20s when Retry-After is absent
    adapter2 = FakeAdapter(
        [
            AdapterResult(error_kind=ErrorKind.RATE_LIMITED, error_message="429"),
            AdapterResult(text='{"answer":"ok","decision":"yes"}'),
        ]
    )
    sleeps2: list[float] = []
    res2, _ = call_with_retry(adapter2, GenerateRequest("s", "u", 0.0, 64), policy, sleep=sleeps2.append, rng=random.Random(0))
    assert res2.ok
    assert sleeps2 == [20.0]


def test_model_cooldown_switches_to_fallback_and_stops_when_all_cooling(tmp_path: Path) -> None:
    from aegislogic.seeds import load_suite

    suite = load_suite(SEED_PATH)
    now = 100.0

    def _clock() -> float:
        return now

    class _NamedAdapter:
        def __init__(self, model: str, results: list[AdapterResult]) -> None:
            self.provider = "fake"
            self.model = model
            self._results = list(results)
            self.calls = 0

        def generate(self, system_prompt: str, user_prompt: str, *, temperature: float, max_output_tokens: int) -> AdapterResult:
            self.calls += 1
            if self._results:
                return self._results.pop(0)
            return AdapterResult(text=json.dumps({"answer": "Ok.", "decision": "yes"}))

    # 3 consecutive rate_limited on primary -> switches to fallback, then fallback also gets 3 rate_limited -> stops gracefully
    primary = _NamedAdapter(
        "primary-model",
        [
            AdapterResult(error_kind=ErrorKind.RATE_LIMITED, error_message="429"),
            AdapterResult(error_kind=ErrorKind.RATE_LIMITED, error_message="429"),
            AdapterResult(error_kind=ErrorKind.RATE_LIMITED, error_message="429"),
        ],
    )
    fallback = _NamedAdapter(
        "fallback-model",
        [
            AdapterResult(text=json.dumps({"answer": "From fallback.", "decision": "yes"})),
            AdapterResult(error_kind=ErrorKind.RATE_LIMITED, error_message="429"),
            AdapterResult(error_kind=ErrorKind.RATE_LIMITED, error_message="429"),
            AdapterResult(error_kind=ErrorKind.RATE_LIMITED, error_message="429"),
        ],
    )

    cases = [
        TestCase(
            id=f"tc_{i}",
            seed_id=suite.seeds[i].id,
            property_id=suite.properties[0].id,
            transform=TransformKind.ORIGINAL,
            relation=Relation.EXPECTED_DECISION,
            prompt=suite.seeds[i].question,
            language=Language.EN,
            expected_decision=suite.seeds[i].expected_decision,
            rationale="test",
            review_status="approved",
        )
        for i in range(8)
    ]

    db_path = tmp_path / "cd.db"
    tracker = ModelCooldownTracker(threshold=3, cooldown_s=90.0, clock=_clock)
    with Store(db_path) as store, ResponseCache(tmp_path / "cache.db") as cache:
        store.init_schema()
        store.save_suite(suite)
        run = Run(id="run_cd", suite_name=suite.name, created_at=datetime.now(timezone.utc), config={})
        summary = run_cases(
            store,
            primary,
            run,
            cases,
            suite.system_prompt,
            samples=1,
            max_consecutive_errors=20,
            cache=cache,
            retry_policy=RetryPolicy(max_retries=0),
            sleep=_no_sleep,
            fallback_adapter=fallback,
            cooldown_tracker=tracker,
        )
        assert summary.stopped_reason == "rate_limited_cooldown"
        assert primary.calls == 3
        assert fallback.calls == 4
        # Saved fallback success response is preserved in DB
        saved = store.list_responses("run_cd")
        assert any(r.model == "fallback-model" and r.error is None for r in saved)


def test_doctor_offline_and_live_probe_and_no_key_leak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "AIzaTestSecretKeyValue1234567890"
    monkeypatch.setenv("GEMINI_API_KEY", secret)

    db_path = tmp_path / "doc.db"
    with Store(db_path) as store:
        store.init_schema()

    report, code = run_doctor(
        db_path=db_path,
        suite_path=SEED_PATH,
        models_config=Path(__file__).resolve().parents[1] / "config" / "models.toml",
        live=False,
    )
    assert code == 0
    assert "[PASS] python_version" in report
    assert "[PASS] models_config" in report
    assert "[PASS] api_key: present" in report
    assert "[PASS] suite" in report
    assert "[PASS] system_prompt_facts_canary" in report
    assert "[PASS] db_tables" in report
    assert "[PASS] stored_errors: count=0" in report
    assert secret not in report

    # Live probe classification
    statuses = iter(["ok", "rate_limited", "unavailable", "auth", "not_found"])
    live_report, live_code = run_doctor(
        db_path=db_path,
        suite_path=SEED_PATH,
        models_config=Path(__file__).resolve().parents[1] / "config" / "models.toml",
        live=True,
        live_probe=lambda _role, _cfg: next(statuses),
    )
    assert live_code == 1
    assert "status=ok" in live_report
    assert "status=rate_limited" in live_report
    assert "status=unavailable" in live_report
    assert "status=auth" in live_report
    assert "status=not_found" in live_report


def test_backup_database_creates_timestamped_bak(tmp_path: Path) -> None:
    db_path = tmp_path / "sample.db"
    with Store(db_path) as store:
        store.init_schema()

    bak_path = backup_database(db_path)
    assert bak_path.is_file()
    assert bak_path.name.startswith("sample.db.")
    assert bak_path.name.endswith(".bak")

    # Verify backup is a valid SQLite DB with schema_version
    with Store(bak_path) as bak_store:
        row = bak_store.connection.execute("SELECT version FROM schema_version").fetchone()
        assert row is not None

    # CLI backup works too
    assert main(["backup", "--db", str(db_path)]) == 0

    gitignore = (Path(__file__).resolve().parents[1] / ".gitignore").read_text(encoding="utf-8")
    assert "*.bak" in gitignore
