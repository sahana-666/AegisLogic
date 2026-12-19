"""Deterministic, content-based identifiers.

Identity rules
--------------
``stable_id(prefix, payload)`` hashes a canonical form of ``payload``:

* all strings (keys and values, nested) are Unicode NFC-normalised
* dictionaries are JSON-serialised with sorted keys and compact separators
* ``ensure_ascii=False`` so Unicode is hashed as UTF-8, not escaped
* SHA-256 is computed over that UTF-8 JSON; the ID is ``prefix_`` plus the
  first 16 hex characters of the digest

Record-specific helpers pin the fields that distinguish one record from
another. Omitting a field that changes meaning would collide distinct
records, so these payloads are explicit:

* **TestCase** — ``seed_id``, ``property_id``, ``transform``, ``relation``,
  ``prompt``, ``language``, ``expected_decision``. Changing the testing
  relationship or expected decision therefore changes the ID.
* **ModelResponse** — ``test_case_id``, ``run_id``, ``sample_index``,
  ``provider``, ``model``, ``system_prompt_hash``, and ``temperature``.
  Repeated samples in the same run do not overwrite one another, and
  different decoding settings do not share an ID.
* **OracleResult** — ``response_id``, ``property_id``, ``oracle_name``,
  ``oracle_version``, ``outcome``, and canonicalised ``evidence``.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any


def _nfc(value: str) -> str:
    return unicodedata.normalize("NFC", value)


def canonicalize(value: Any) -> Any:
    """Return a JSON-friendly copy with strings NFC-normalised."""
    if isinstance(value, str):
        return _nfc(value)
    if isinstance(value, Mapping):
        return {canonicalize(key): canonicalize(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [canonicalize(item) for item in value]
    return value


def canonical_json(payload: Mapping[str, Any]) -> str:
    """Serialise ``payload`` to a stable JSON string."""
    return json.dumps(
        canonicalize(dict(payload)),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def stable_id(prefix: str, payload: dict) -> str:
    """Return ``prefix_`` plus a 16-character content hash of ``payload``."""
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("prefix must be a non-blank string")
    if not isinstance(payload, dict):
        raise TypeError("payload must be a dict")
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return f"{prefix}_{digest[:16]}"


def _enum_value(value: Any) -> Any:
    return value.value if hasattr(value, "value") else value


def make_test_case_id(
    *,
    seed_id: str,
    property_id: str,
    transform: Any,
    relation: Any,
    prompt: str,
    language: Any,
    expected_decision: Any | None,
) -> str:
    """Content ID for a test case, including relation and expected decision."""
    return stable_id(
        "tc",
        {
            "seed_id": seed_id,
            "property_id": property_id,
            "transform": _enum_value(transform),
            "relation": _enum_value(relation),
            "prompt": prompt,
            "language": _enum_value(language),
            "expected_decision": _enum_value(expected_decision),
        },
    )


def make_response_id(
    *,
    test_case_id: str,
    run_id: str,
    sample_index: int,
    provider: str,
    model: str,
    system_prompt_hash: str,
    temperature: float,
) -> str:
    """Content ID for a model response sample within a run."""
    return stable_id(
        "resp",
        {
            "test_case_id": test_case_id,
            "run_id": run_id,
            "sample_index": sample_index,
            "provider": provider,
            "model": model,
            "system_prompt_hash": system_prompt_hash,
            "temperature": temperature,
        },
    )


def make_oracle_result_id(
    *,
    response_id: str,
    property_id: str,
    oracle_name: str,
    oracle_version: str,
    outcome: Any,
    evidence: Mapping[str, Any] | None,
) -> str:
    """Content ID for an oracle verdict, including canonicalised evidence."""
    return stable_id(
        "oracle",
        {
            "response_id": response_id,
            "property_id": property_id,
            "oracle_name": oracle_name,
            "oracle_version": oracle_version,
            "outcome": _enum_value(outcome),
            "evidence": canonicalize(dict(evidence) if evidence is not None else {}),
        },
    )
