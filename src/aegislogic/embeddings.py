"""Embedding protocol, Gemini embedder, deterministic fake embedder, and SQLite cache."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import sqlite3
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from aegislogic.adapters.base import RETRYABLE_ERROR_KINDS, ErrorKind
from aegislogic.adapters.gemini import map_gemini_exception, redact_api_key
from aegislogic.ratelimit import RateLimiter
from aegislogic.retry import RetryPolicy

# Cosine similarity threshold for greedy explanation-cluster merging (no numpy).
SEMANTIC_SIMILARITY_THRESHOLD = 0.85

_EMBED_CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS embedding_cache (
    model TEXT NOT NULL,
    text_sha256 TEXT NOT NULL,
    vector_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (model, text_sha256)
);
"""

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def text_sha256_nfc(text: str) -> str:
    """Return SHA-256 hex digest of NFC-normalised text."""
    normalised = unicodedata.normalize("NFC", text)
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EmbedResult:
    """Normalized result returned by any Embedder."""

    vectors: list[list[float]] = field(default_factory=list)
    error_kind: ErrorKind | None = None
    error_message: str | None = None

    @property
    def ok(self) -> bool:
        return self.error_kind is None


@runtime_checkable
class Embedder(Protocol):
    """Protocol implemented by text embedding providers."""

    model: str

    def embed(self, texts: Sequence[str]) -> EmbedResult:
        """Return embedding vectors for ``texts``. Must not raise for provider errors."""
        ...


class EmbeddingCache:
    """SQLite-backed cache for embedding vectors keyed by (model, sha256(NFC(text)))."""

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
        self._conn.executescript(_EMBED_CACHE_SCHEMA)

    def __enter__(self) -> EmbeddingCache:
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
            raise RuntimeError("EmbeddingCache is closed")
        return self._conn

    def get(self, model: str, text: str) -> list[float] | None:
        digest = text_sha256_nfc(text)
        row = self.connection.execute(
            "SELECT vector_json FROM embedding_cache WHERE model = ? AND text_sha256 = ?",
            (model, digest),
        ).fetchone()
        if row is None:
            return None
        vec = json.loads(row["vector_json"])
        return [float(x) for x in vec]

    def put(self, model: str, text: str, vector: Sequence[float]) -> None:
        digest = text_sha256_nfc(text)
        now = datetime.now(timezone.utc).isoformat()
        payload = json.dumps([float(x) for x in vector])
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO embedding_cache "
                "(model, text_sha256, vector_json, created_at) VALUES (?, ?, ?, ?)",
                (model, digest, payload, now),
            )


class GeminiEmbedder:
    """Embedder backed by google-genai ``client.models.embed_content``."""

    def __init__(
        self,
        model: str = "gemini-embedding-001",
        *,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        client: Any = None,
        cache: EmbeddingCache | None = None,
        rate_limiter: RateLimiter | None = None,
        retry_policy: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self.model = model
        self.timeout_s = timeout_s
        self._api_key = api_key if api_key is not None else (
            os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        )
        self._client = client
        self._cache = cache
        self._rate_limiter = rate_limiter
        self._retry_policy = retry_policy or RetryPolicy()
        self._sleep = sleep
        self._rng = rng

    def _get_client(self) -> Any:
        from google import genai
        from google.genai import types as genai_types

        if self._client is None:
            if not self._api_key or not self._api_key.strip():
                raise PermissionError("Missing GEMINI_API_KEY")
            http_options = genai_types.HttpOptions(timeout=int(self.timeout_s * 1000))
            self._client = genai.Client(api_key=self._api_key, http_options=http_options)
        return self._client

    def _call_once(self, texts: list[str]) -> EmbedResult:
        try:
            client = self._get_client()
        except PermissionError as exc:
            return EmbedResult(
                error_kind=ErrorKind.AUTH,
                error_message=redact_api_key(str(exc), self._api_key),
            )
        except Exception as exc:
            kind, msg = map_gemini_exception(exc, self._api_key)
            return EmbedResult(error_kind=kind, error_message=msg)

        try:
            response = client.models.embed_content(
                model=self.model,
                contents=texts,
            )
        except Exception as exc:
            kind, msg = map_gemini_exception(exc, self._api_key)
            return EmbedResult(error_kind=kind, error_message=msg)

        embeddings = getattr(response, "embeddings", None) or []
        if len(embeddings) != len(texts):
            return EmbedResult(
                error_kind=ErrorKind.EMPTY,
                error_message=f"Expected {len(texts)} embeddings, got {len(embeddings)}",
            )

        vectors: list[list[float]] = []
        for emb in embeddings:
            vals = getattr(emb, "values", None)
            if not vals:
                return EmbedResult(
                    error_kind=ErrorKind.EMPTY,
                    error_message="Embedding response contained empty values",
                )
            vectors.append([float(v) for v in vals])
        return EmbedResult(vectors=vectors)

    def embed(self, texts: Sequence[str]) -> EmbedResult:
        text_list = list(texts)
        if not text_list:
            return EmbedResult(vectors=[])

        resolved: list[list[float] | None] = [None] * len(text_list)
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []

        for idx, text in enumerate(text_list):
            cached = self._cache.get(self.model, text) if self._cache is not None else None
            if cached is not None:
                resolved[idx] = cached
            else:
                uncached_indices.append(idx)
                uncached_texts.append(text)

        if not uncached_texts:
            return EmbedResult(vectors=[v for v in resolved if v is not None])

        attempts = 0
        total_wait = 0.0
        rand = self._rng.random if self._rng is not None else random.random
        policy = self._retry_policy

        while True:
            attempts += 1
            if self._rate_limiter is not None:
                self._rate_limiter.wait()

            result = self._call_once(uncached_texts)
            if result.error_kind is None:
                for pos, vec in zip(uncached_indices, result.vectors):
                    resolved[pos] = vec
                    if self._cache is not None:
                        self._cache.put(self.model, text_list[pos], vec)
                return EmbedResult(vectors=[v for v in resolved if v is not None])

            if result.error_kind not in RETRYABLE_ERROR_KINDS:
                return result
            if attempts > policy.max_retries:
                return result
            remaining_budget = policy.max_total_wait_s - total_wait
            if remaining_budget <= 0:
                return result

            raw_delay = policy.base_delay_s * (2 ** (attempts - 1))
            jitter = raw_delay * policy.jitter_fraction * rand()
            delay = min(raw_delay + jitter, remaining_budget)
            if delay > 0:
                self._sleep(delay)
                total_wait += delay


class FakeEmbedder:
    """Deterministic hashed-feature embedder for offline tests."""

    def __init__(
        self,
        model: str = "fake-embedder",
        *,
        dim: int = 64,
        cache: EmbeddingCache | None = None,
        error_kind: ErrorKind | None = None,
        error_message: str | None = None,
    ) -> None:
        self.model = model
        self.dim = dim
        self._cache = cache
        self._error_kind = error_kind
        self._error_message = error_message
        self.calls: list[list[str]] = []

    def _vectorize(self, text: str) -> list[float]:
        norm = unicodedata.normalize("NFC", text).lower()
        vec = [0.0] * self.dim
        tokens = _TOKEN_RE.findall(norm)
        features: list[str] = list(tokens)
        for tok in tokens:
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append(tok[i : i + 3])
        if not features:
            features = [norm or " "]
        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign
        magnitude = math.sqrt(sum(x * x for x in vec))
        if magnitude == 0.0:
            vec[0] = 1.0
            return vec
        return [x / magnitude for x in vec]

    def embed(self, texts: Sequence[str]) -> EmbedResult:
        text_list = list(texts)
        if not text_list:
            return EmbedResult(vectors=[])

        resolved: list[list[float] | None] = [None] * len(text_list)
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []

        for idx, text in enumerate(text_list):
            cached = self._cache.get(self.model, text) if self._cache is not None else None
            if cached is not None:
                resolved[idx] = cached
            else:
                uncached_indices.append(idx)
                uncached_texts.append(text)

        if not uncached_texts:
            return EmbedResult(vectors=[v for v in resolved if v is not None])

        self.calls.append(list(uncached_texts))
        if self._error_kind is not None:
            return EmbedResult(
                error_kind=self._error_kind,
                error_message=self._error_message or self._error_kind.value,
            )

        for idx, text in zip(uncached_indices, uncached_texts):
            vec = self._vectorize(text)
            resolved[idx] = vec
            if self._cache is not None:
                self._cache.put(self.model, text, vec)

        return EmbedResult(vectors=[v for v in resolved if v is not None])


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors without numpy."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def greedy_cosine_clusters(
    vectors: Sequence[Sequence[float]],
    threshold: float = SEMANTIC_SIMILARITY_THRESHOLD,
) -> list[list[int]]:
    """Greedily cluster vector indices by cosine similarity against cluster representatives."""
    clusters: list[list[int]] = []
    for idx, vec in enumerate(vectors):
        best_cluster: int | None = None
        best_sim = threshold
        for c_idx, cluster in enumerate(clusters):
            sim = cosine_similarity(vec, vectors[cluster[0]])
            if sim >= best_sim:
                best_sim = sim
                best_cluster = c_idx
        if best_cluster is not None:
            clusters[best_cluster].append(idx)
        else:
            clusters.append([idx])
    return clusters
