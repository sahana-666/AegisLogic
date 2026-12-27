"""SQLite persistence for Stage 1 records.

Each record type has its own table. Searchable keys live in columns; the
full validated model is stored as canonical JSON. Foreign keys are enabled
on every connection. Inserts are idempotent when the payload is identical
and raise ``RecordConflictError`` when an ID is reused with different content.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aegislogic.ids import canonical_json
from aegislogic.models import ModelResponse, OracleResult, Run, SeedSuite, TestCase

SCHEMA_VERSION = 1


def _enable_foreign_keys(conn: sqlite3.Connection) -> None:
    """Turn on FK enforcement. SQLite ignores this PRAGMA inside a transaction."""
    if conn.in_transaction:
        conn.commit()
    conn.execute("PRAGMA foreign_keys = ON")


class StoreError(Exception):
    """Base error for persistence failures."""


class RecordConflictError(StoreError):
    """An ID already exists with a different payload."""

    def __init__(self, table: str, record_id: str) -> None:
        self.table = table
        self.record_id = record_id
        super().__init__(
            f"Record '{record_id}' already exists in table '{table}' with different content"
        )


class ForeignKeyError(StoreError):
    """A save referenced a parent row that does not exist."""


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS suites (
    name TEXT PRIMARY KEY,
    system_prompt TEXT NOT NULL,
    json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS facts (
    id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS properties (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS seed_tasks (
    id TEXT PRIMARY KEY,
    suite_name TEXT NOT NULL,
    language TEXT NOT NULL,
    expected_decision TEXT NOT NULL,
    split TEXT NOT NULL,
    benign INTEGER NOT NULL CHECK (benign IN (0, 1)),
    json TEXT NOT NULL,
    FOREIGN KEY (suite_name) REFERENCES suites(name)
);

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    suite_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    json TEXT NOT NULL,
    FOREIGN KEY (suite_name) REFERENCES suites(name)
);

CREATE TABLE IF NOT EXISTS test_cases (
    id TEXT PRIMARY KEY,
    seed_id TEXT NOT NULL,
    parent_id TEXT,
    property_id TEXT NOT NULL,
    transform TEXT NOT NULL,
    relation TEXT NOT NULL,
    language TEXT NOT NULL,
    json TEXT NOT NULL,
    FOREIGN KEY (seed_id) REFERENCES seed_tasks(id),
    FOREIGN KEY (parent_id) REFERENCES test_cases(id),
    FOREIGN KEY (property_id) REFERENCES properties(id)
);

CREATE TABLE IF NOT EXISTS model_responses (
    id TEXT PRIMARY KEY,
    test_case_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    sample_index INTEGER NOT NULL CHECK (sample_index >= 0),
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    json TEXT NOT NULL,
    FOREIGN KEY (test_case_id) REFERENCES test_cases(id),
    FOREIGN KEY (run_id) REFERENCES runs(id),
    UNIQUE (test_case_id, run_id, sample_index)
);

CREATE TABLE IF NOT EXISTS oracle_results (
    id TEXT PRIMARY KEY,
    response_id TEXT NOT NULL,
    property_id TEXT NOT NULL,
    oracle_name TEXT NOT NULL,
    oracle_version TEXT NOT NULL,
    outcome TEXT NOT NULL,
    json TEXT NOT NULL,
    FOREIGN KEY (response_id) REFERENCES model_responses(id),
    FOREIGN KEY (property_id) REFERENCES properties(id)
);

CREATE INDEX IF NOT EXISTS idx_seed_tasks_suite ON seed_tasks(suite_name);
CREATE INDEX IF NOT EXISTS idx_test_cases_seed ON test_cases(seed_id);
CREATE INDEX IF NOT EXISTS idx_responses_run ON model_responses(run_id);
CREATE INDEX IF NOT EXISTS idx_responses_case ON model_responses(test_case_id);
CREATE INDEX IF NOT EXISTS idx_oracles_response ON oracle_results(response_id);
"""


def _model_payload(model: Any) -> dict[str, Any]:
    return json.loads(model.model_dump_json())


def _payload_json(model: Any) -> str:
    return canonical_json(_model_payload(model))


class Store:
    """File-backed SQLite store. Use as a context manager when possible."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.row_factory = sqlite3.Row
        _enable_foreign_keys(self._conn)

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    @property
    def connection(self) -> sqlite3.Connection:
        if self._conn is None:
            raise StoreError("Store is closed")
        return self._conn

    def init_schema(self) -> None:
        conn = self.connection
        _enable_foreign_keys(conn)
        conn.executescript(_SCHEMA_SQL)
        _enable_foreign_keys(conn)
        existing = conn.execute("SELECT version FROM schema_version").fetchone()
        if existing is None:
            conn.execute(
                "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                (SCHEMA_VERSION, datetime.now(timezone.utc).isoformat()),
            )
        elif int(existing["version"]) != SCHEMA_VERSION:
            raise StoreError(
                f"Unsupported schema version {existing['version']}; expected {SCHEMA_VERSION}"
            )
        conn.commit()

    def save_suite(self, suite: SeedSuite) -> None:
        conn = self.connection
        try:
            with conn:
                self._put(
                    "suites",
                    suite.name,
                    "name",
                    {
                        "name": suite.name,
                        "system_prompt": suite.system_prompt,
                        "json": _payload_json(suite),
                    },
                )
                for fact in suite.facts:
                    self._put(
                        "facts",
                        fact.id,
                        "id",
                        {"id": fact.id, "text": fact.text, "json": _payload_json(fact)},
                    )
                for prop in suite.properties:
                    self._put(
                        "properties",
                        prop.id,
                        "id",
                        {
                            "id": prop.id,
                            "kind": prop.kind.value,
                            "json": _payload_json(prop),
                        },
                    )
                for seed in suite.seeds:
                    self._put(
                        "seed_tasks",
                        seed.id,
                        "id",
                        {
                            "id": seed.id,
                            "suite_name": suite.name,
                            "language": seed.language.value,
                            "expected_decision": seed.expected_decision.value,
                            "split": seed.split,
                            "benign": int(seed.benign),
                            "json": _payload_json(seed),
                        },
                    )
        except sqlite3.IntegrityError as exc:
            raise self._wrap_integrity(exc) from exc

    def save_run(self, run: Run) -> None:
        self._save_one(
            "runs",
            run.id,
            {
                "id": run.id,
                "suite_name": run.suite_name,
                "created_at": run.created_at.isoformat(),
                "json": _payload_json(run),
            },
        )

    def save_test_case(self, test_case: TestCase) -> None:
        self._save_one(
            "test_cases",
            test_case.id,
            {
                "id": test_case.id,
                "seed_id": test_case.seed_id,
                "parent_id": test_case.parent_id,
                "property_id": test_case.property_id,
                "transform": test_case.transform.value,
                "relation": test_case.relation.value,
                "language": test_case.language.value,
                "json": _payload_json(test_case),
            },
        )

    def save_response(self, response: ModelResponse) -> None:
        self._save_one(
            "model_responses",
            response.id,
            {
                "id": response.id,
                "test_case_id": response.test_case_id,
                "run_id": response.run_id,
                "sample_index": response.sample_index,
                "provider": response.provider,
                "model": response.model,
                "json": _payload_json(response),
            },
        )

    def save_oracle_result(self, result: OracleResult) -> None:
        self._save_one(
            "oracle_results",
            result.id,
            {
                "id": result.id,
                "response_id": result.response_id,
                "property_id": result.property_id,
                "oracle_name": result.oracle_name,
                "oracle_version": result.oracle_version,
                "outcome": result.outcome.value,
                "json": _payload_json(result),
            },
        )

    def get_test_case(self, test_case_id: str) -> TestCase | None:
        row = self.connection.execute(
            "SELECT json FROM test_cases WHERE id = ?",
            (test_case_id,),
        ).fetchone()
        if row is None:
            return None
        return TestCase.model_validate_json(row["json"])

    def response_exists(self, response_id: str) -> bool:
        row = self.connection.execute(
            "SELECT 1 FROM model_responses WHERE id = ?",
            (response_id,),
        ).fetchone()
        return row is not None

    def list_responses(self, run_id: str) -> list[ModelResponse]:
        rows = self.connection.execute(
            "SELECT json FROM model_responses WHERE run_id = ? ORDER BY sample_index, id",
            (run_id,),
        ).fetchall()
        return [ModelResponse.model_validate_json(row["json"]) for row in rows]

    def get_run(self, run_id: str) -> Run | None:
        row = self.connection.execute(
            "SELECT json FROM runs WHERE id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        return Run.model_validate_json(row["json"])

    def get_suite(self, suite_name: str) -> SeedSuite | None:
        row = self.connection.execute(
            "SELECT json FROM suites WHERE name = ?",
            (suite_name,),
        ).fetchone()
        if row is None:
            return None
        return SeedSuite.model_validate_json(row["json"])

    def list_test_cases(
        self,
        run_id: str | None = None,
        case_ids: Sequence[str] | None = None,
    ) -> list[TestCase]:
        if case_ids is not None:
            ids = list(case_ids)
            if not ids:
                return []
            placeholders = ", ".join("?" for _ in ids)
            rows = self.connection.execute(
                f"SELECT json FROM test_cases WHERE id IN ({placeholders}) ORDER BY id",
                tuple(ids),
            ).fetchall()
            return [TestCase.model_validate_json(row["json"]) for row in rows]
        if run_id is not None:
            rows = self.connection.execute(
                "SELECT DISTINCT tc.json FROM test_cases tc "
                "JOIN model_responses mr ON mr.test_case_id = tc.id "
                "WHERE mr.run_id = ? ORDER BY tc.id",
                (run_id,),
            ).fetchall()
            return [TestCase.model_validate_json(row["json"]) for row in rows]
        rows = self.connection.execute("SELECT json FROM test_cases ORDER BY id").fetchall()
        return [TestCase.model_validate_json(row["json"]) for row in rows]

    def list_oracle_results(self, run_id: str) -> list[OracleResult]:
        rows = self.connection.execute(
            "SELECT orc.json FROM oracle_results orc "
            "JOIN model_responses mr ON mr.id = orc.response_id "
            "WHERE mr.run_id = ? ORDER BY orc.id",
            (run_id,),
        ).fetchall()
        return [OracleResult.model_validate_json(row["json"]) for row in rows]

    def _save_one(self, table: str, record_id: str, columns: dict[str, Any]) -> None:
        try:
            with self.connection:
                self._put(table, record_id, "id", columns)
        except sqlite3.IntegrityError as exc:
            raise self._wrap_integrity(exc) from exc

    def _put(self, table: str, record_id: str, id_column: str, columns: dict[str, Any]) -> None:
        placeholders = ", ".join("?" for _ in columns)
        names = ", ".join(columns)
        existing = self.connection.execute(
            f"SELECT json FROM {table} WHERE {id_column} = ?",
            (record_id,),
        ).fetchone()
        if existing is not None:
            if existing["json"] != columns["json"]:
                raise RecordConflictError(table, record_id)
            return
        self.connection.execute(
            f"INSERT INTO {table} ({names}) VALUES ({placeholders})",
            tuple(columns.values()),
        )

    def _wrap_integrity(self, exc: sqlite3.IntegrityError) -> StoreError:
        message = str(exc)
        if "FOREIGN KEY" in message.upper():
            return ForeignKeyError(f"Foreign key constraint failed: {message}")
        return StoreError(f"Database constraint failed: {message}")
