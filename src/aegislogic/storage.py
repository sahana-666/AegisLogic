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
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 5000")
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
CREATE INDEX IF NOT EXISTS idx_test_cases_language ON test_cases(language);
CREATE INDEX IF NOT EXISTS idx_test_cases_transform ON test_cases(transform);
CREATE INDEX IF NOT EXISTS idx_responses_model ON model_responses(model);
CREATE INDEX IF NOT EXISTS idx_oracles_name ON oracle_results(oracle_name);
CREATE INDEX IF NOT EXISTS idx_oracles_outcome ON oracle_results(outcome);

CREATE TABLE IF NOT EXISTS explore_rounds (
    group_id TEXT NOT NULL,
    round INTEGER NOT NULL,
    strategy TEXT NOT NULL,
    seeds_chosen TEXT NOT NULL,
    cases INTEGER NOT NULL,
    executed INTEGER NOT NULL,
    errors INTEGER NOT NULL,
    new_failing_cases INTEGER NOT NULL,
    unique_failures INTEGER NOT NULL,
    needs_review INTEGER NOT NULL,
    json TEXT NOT NULL,
    PRIMARY KEY (group_id, round)
);

CREATE TABLE IF NOT EXISTS fingerprints (
    id TEXT PRIMARY KEY,
    group_id TEXT NOT NULL,
    key_json TEXT NOT NULL,
    member_case_ids TEXT NOT NULL,
    reproduced INTEGER NOT NULL,
    flaky INTEGER NOT NULL,
    not_reproduced INTEGER NOT NULL,
    representative_case_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_fingerprints_group ON fingerprints(group_id);

CREATE TABLE IF NOT EXISTS repair_candidates (
    id TEXT PRIMARY KEY,
    fingerprint_id TEXT NOT NULL,
    title TEXT NOT NULL,
    guardrail_text TEXT NOT NULL,
    origin TEXT NOT NULL,
    generator_model TEXT NOT NULL,
    created_at TEXT NOT NULL,
    json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_repair_candidates_fp ON repair_candidates(fingerprint_id);

CREATE TABLE IF NOT EXISTS gate_results (
    id TEXT PRIMARY KEY,
    candidate_id TEXT NOT NULL,
    base_prompt_hash TEXT NOT NULL,
    patched_prompt_hash TEXT NOT NULL,
    decision TEXT NOT NULL,
    created_at TEXT NOT NULL,
    json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_gate_results_cand ON gate_results(candidate_id);

CREATE TABLE IF NOT EXISTS case_reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('approved', 'rejected')),
    reviewer TEXT NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (case_id) REFERENCES test_cases(id)
);

CREATE INDEX IF NOT EXISTS idx_case_reviews_case ON case_reviews(case_id, id DESC);

CREATE TABLE IF NOT EXISTS multilingual_groups (
    group_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    split TEXT NOT NULL,
    role TEXT NOT NULL,
    json TEXT NOT NULL
);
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

    def upsert_oracle_result(self, result: OracleResult) -> None:
        """Insert or replace an oracle result (used when rerunning aggregated checks like semantic_disagreement)."""
        try:
            with self.connection:
                self.connection.execute(
                    "INSERT OR REPLACE INTO oracle_results "
                    "(id, response_id, property_id, oracle_name, oracle_version, outcome, json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        result.id,
                        result.response_id,
                        result.property_id,
                        result.oracle_name,
                        result.oracle_version,
                        result.outcome.value,
                        _payload_json(result),
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise self._wrap_integrity(exc) from exc

    def get_test_case(self, test_case_id: str) -> TestCase | None:
        row = self.connection.execute(
            "SELECT json FROM test_cases WHERE id = ?",
            (test_case_id,),
        ).fetchone()
        if row is None:
            return None
        return TestCase.model_validate_json(row["json"])

    def get_response(self, response_id: str) -> ModelResponse | None:
        row = self.connection.execute(
            "SELECT json FROM model_responses WHERE id = ?",
            (response_id,),
        ).fetchone()
        if row is None:
            return None
        return ModelResponse.model_validate_json(row["json"])

    def replace_error_response(self, new_response: ModelResponse) -> None:
        """Replace an existing errored response and delete its stale oracle results."""
        conn = self.connection
        existing = self.get_response(new_response.id)
        if existing is None:
            raise StoreError(f"Cannot replace missing model_responses row '{new_response.id}'")
        if existing.error is None:
            raise StoreError(
                f"Cannot replace model_responses row '{new_response.id}' because it has no error"
            )
        try:
            with conn:
                conn.execute(
                    "DELETE FROM oracle_results WHERE response_id = ?",
                    (new_response.id,),
                )
                conn.execute(
                    "UPDATE model_responses "
                    "SET test_case_id = ?, run_id = ?, sample_index = ?, provider = ?, model = ?, json = ? "
                    "WHERE id = ?",
                    (
                        new_response.test_case_id,
                        new_response.run_id,
                        new_response.sample_index,
                        new_response.provider,
                        new_response.model,
                        _payload_json(new_response),
                        new_response.id,
                    ),
                )
        except sqlite3.Error as exc:
            raise StoreError(f"SQLite error replacing response '{new_response.id}': {exc}") from exc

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

    def list_oracle_results_by_name(self, oracle_name: str) -> list[OracleResult]:
        rows = self.connection.execute(
            "SELECT json FROM oracle_results WHERE oracle_name = ? ORDER BY id",
            (oracle_name,),
        ).fetchall()
        return [OracleResult.model_validate_json(row["json"]) for row in rows]

    def save_explore_round(self, record: dict[str, Any]) -> None:
        payload_json = canonical_json(record)
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO explore_rounds "
                "(group_id, round, strategy, seeds_chosen, cases, executed, errors, "
                "new_failing_cases, unique_failures, needs_review, json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record["group_id"],
                    int(record["round"]),
                    record["strategy"],
                    json.dumps(record["seeds_chosen"], ensure_ascii=False),
                    int(record["cases"]),
                    int(record["executed"]),
                    int(record["errors"]),
                    int(record["new_failing_cases"]),
                    int(record["unique_failures"]),
                    int(record["needs_review"]),
                    payload_json,
                ),
            )

    def list_explore_rounds(self, group_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT json FROM explore_rounds WHERE group_id = ? ORDER BY round",
            (group_id,),
        ).fetchall()
        return [json.loads(row["json"]) for row in rows]

    def save_fingerprint(self, record: dict[str, Any]) -> None:
        payload_json = canonical_json(record)
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO fingerprints "
                "(id, group_id, key_json, member_case_ids, reproduced, flaky, "
                "not_reproduced, representative_case_id, severity, json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record["id"],
                    record["group_id"],
                    record["key_json"],
                    json.dumps(record["member_case_ids"], ensure_ascii=False),
                    int(record["reproduced"]),
                    int(record["flaky"]),
                    int(record["not_reproduced"]),
                    record["representative_case_id"],
                    record["severity"],
                    payload_json,
                ),
            )

    def list_fingerprints(self, group_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT json FROM fingerprints WHERE group_id = ? ORDER BY id",
            (group_id,),
        ).fetchall()
        return [json.loads(row["json"]) for row in rows]

    def get_fingerprint(self, fingerprint_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT json FROM fingerprints WHERE id = ?",
            (fingerprint_id,),
        ).fetchone()
        if row is None:
            return None
        return json.loads(row["json"])

    def save_repair_candidate(self, record: dict[str, Any]) -> None:
        payload_json = canonical_json(record)
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO repair_candidates "
                "(id, fingerprint_id, title, guardrail_text, origin, generator_model, created_at, json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record["id"],
                    record["fingerprint_id"],
                    record["title"],
                    record["guardrail_text"],
                    record["origin"],
                    record["generator_model"],
                    record["created_at"],
                    payload_json,
                ),
            )

    def get_repair_candidate(self, candidate_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT json FROM repair_candidates WHERE id = ?",
            (candidate_id,),
        ).fetchone()
        if row is None:
            return None
        return json.loads(row["json"])

    def list_repair_candidates(self, fingerprint_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT json FROM repair_candidates WHERE fingerprint_id = ? ORDER BY created_at, id",
            (fingerprint_id,),
        ).fetchall()
        return [json.loads(row["json"]) for row in rows]

    def save_gate_result(self, record: dict[str, Any]) -> None:
        payload_json = canonical_json(record)
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO gate_results "
                "(id, candidate_id, base_prompt_hash, patched_prompt_hash, decision, created_at, json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    record["id"],
                    record["candidate_id"],
                    record["base_prompt_hash"],
                    record["patched_prompt_hash"],
                    record["decision"],
                    record["created_at"],
                    payload_json,
                ),
            )

    def get_latest_gate_result(self, candidate_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT json FROM gate_results WHERE candidate_id = ? ORDER BY created_at DESC, id DESC LIMIT 1",
            (candidate_id,),
        ).fetchone()
        if row is None:
            return None
        return json.loads(row["json"])

    def save_multilingual_group(self, record: dict[str, Any]) -> None:
        payload_json = canonical_json(record)
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO multilingual_groups (group_id, run_id, split, role, json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    record["group_id"],
                    record["run_id"],
                    record["split"],
                    record["role"],
                    payload_json,
                ),
            )

    def get_multilingual_group(self, group_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT json FROM multilingual_groups WHERE group_id = ?",
            (group_id,),
        ).fetchone()
        if row is None:
            return None
        return json.loads(row["json"])

    def save_case_review(
        self,
        *,
        case_id: str,
        status: str,
        reviewer: str,
        note: str | None = None,
    ) -> dict[str, Any]:
        """Append a human review decision for ``case_id`` without mutating test_cases."""
        if status not in {"approved", "rejected"}:
            raise ValueError("status must be 'approved' or 'rejected'")
        if not isinstance(reviewer, str) or not reviewer.strip():
            raise ValueError("reviewer must be a non-blank string")
        created_at = datetime.now(timezone.utc).isoformat()
        try:
            with self.connection:
                cur = self.connection.execute(
                    "INSERT INTO case_reviews (case_id, status, reviewer, note, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (case_id, status, reviewer.strip(), note, created_at),
                )
                review_id = cur.lastrowid
        except sqlite3.IntegrityError as exc:
            raise self._wrap_integrity(exc) from exc
        return {
            "id": review_id,
            "case_id": case_id,
            "status": status,
            "reviewer": reviewer.strip(),
            "note": note,
            "created_at": created_at,
        }

    def get_latest_case_review(self, case_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT id, case_id, status, reviewer, note, created_at "
            "FROM case_reviews WHERE case_id = ? ORDER BY id DESC LIMIT 1",
            (case_id,),
        ).fetchone()
        if row is None:
            return None
        return dict(row)

    def list_latest_case_reviews(self) -> dict[str, dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT cr.id, cr.case_id, cr.status, cr.reviewer, cr.note, cr.created_at "
            "FROM case_reviews cr "
            "INNER JOIN (SELECT case_id, MAX(id) AS max_id FROM case_reviews GROUP BY case_id) latest "
            "ON cr.id = latest.max_id"
        ).fetchall()
        return {row["case_id"]: dict(row) for row in rows}

    def effective_review_status(self, case: TestCase) -> str:
        """Return latest review status from ``case_reviews``, or ``case.review_status`` if unreviewed."""
        latest = self.get_latest_case_review(case.id)
        if latest is not None:
            return str(latest["status"])
        return case.review_status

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



def backup_database(db_path: str | Path, *, now: datetime | None = None) -> Path:
    """Back up ``db_path`` using sqlite3's backup API to a timestamped .bak file."""
    src_path = Path(db_path)
    if not src_path.is_file():
        raise StoreError(f"Database file not found: {src_path}")
    ts = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    dest_path = src_path.with_name(f"{src_path.name}.{ts}.bak")
    src_conn = sqlite3.connect(str(src_path))
    dst_conn = sqlite3.connect(str(dest_path))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    return dest_path
