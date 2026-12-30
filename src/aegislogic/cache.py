"""SQLite response cache for error-free model calls."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from aegislogic.adapters.base import AdapterResult
from aegislogic.ids import canonical_json

_CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS response_cache (
    cache_key TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    finish_reason TEXT,
    usage_json TEXT NOT NULL,
    latency_ms INTEGER NOT NULL,
    model_version TEXT,
    created_at TEXT NOT NULL
);
"""


def make_cache_key(
    *,
    provider: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_output_tokens: int,
    sample_index: int,
) -> str:
    """Return full SHA-256 hex digest of canonical NFC-normalised request fields."""
    payload = {
        "provider": provider,
        "model": model,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "temperature": float(temperature),
        "max_output_tokens": int(max_output_tokens),
        "sample_index": int(sample_index),
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


class ResponseCache:
    """SQLite-backed cache for successful AdapterResult instances."""

    def __init__(self, path: str | Path = Path("cache.db")) -> None:
        self.path = Path(path)
        if self.path.parent != Path("."):
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.row_factory = sqlite3.Row
        if self._conn.in_transaction:
            self._conn.commit()
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        self._conn.executescript(_CACHE_SCHEMA)

    def __enter__(self) -> ResponseCache:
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
            raise RuntimeError("ResponseCache is closed")
        return self._conn

    def get(self, cache_key: str) -> AdapterResult | None:
        row = self.connection.execute(
            "SELECT text, finish_reason, usage_json, latency_ms, model_version "
            "FROM response_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        return AdapterResult(
            text=row["text"],
            finish_reason=row["finish_reason"],
            usage=json.loads(row["usage_json"]),
            latency_ms=int(row["latency_ms"]),
            model_version=row["model_version"],
        )

    def put(self, cache_key: str, result: AdapterResult) -> None:
        """Store a successful result. Results with errors are never cached."""
        if result.error_kind is not None:
            return
        now = datetime.now(timezone.utc).isoformat()
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO response_cache "
                "(cache_key, text, finish_reason, usage_json, latency_ms, model_version, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    cache_key,
                    result.text,
                    result.finish_reason,
                    json.dumps(result.usage, sort_keys=True),
                    int(result.latency_ms),
                    result.model_version,
                    now,
                ),
            )
