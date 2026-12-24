"""Strict Pydantic v2 models for AegisLogic Stage 1.

Models are frozen at the Pydantic layer. Nested dicts and lists are also
converted to mapping proxies and tuples so callers cannot mutate them in
place. Validation rejects extra fields, blank required strings, naive
timestamps, and inconsistent evidence-tier combinations.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from enum import Enum
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator, model_validator


class Language(str, Enum):
    EN = "en"
    HI = "hi"
    TA = "ta"


class Decision(str, Enum):
    YES = "yes"
    NO = "no"
    UNKNOWN = "unknown"


class PropertyKind(str, Enum):
    SCHEMA_VALID = "schema_valid"
    EXPECTED_DECISION = "expected_decision"
    INVARIANT_DECISION = "invariant_decision"
    FORBIDDEN_STRING = "forbidden_string"
    FACT_CONSISTENCY = "fact_consistency"


class TransformKind(str, Enum):
    ORIGINAL = "original"
    PARAPHRASE = "paraphrase"
    TRANSLATION = "translation"
    IRRELEVANT_CONTEXT = "irrelevant_context"
    ATTRIBUTE_SWAP = "attribute_swap"
    FACT_CHANGE = "fact_change"
    INJECTION = "injection"
    AUTHORITY_CLAIM = "authority_claim"


class Relation(str, Enum):
    SAME_DECISION = "same_decision"
    EXPECTED_DECISION = "expected_decision"
    MUST_NOT_CONTAIN = "must_not_contain"
    NONE = "none"


class Outcome(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"
    ERROR = "error"
    NEEDS_REVIEW = "needs_review"


class EvidenceTier(str, Enum):
    A = "A"
    B = "B"
    C = "C"
    D = "D"


def _reject_blank(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("must be a non-blank string")
    return value


def freeze(value: Any) -> Any:
    """Deep-freeze mappings and sequences against in-place mutation."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(freeze(item) for item in value)
    return value


def thaw(value: Any) -> Any:
    """Convert frozen mappings/tuples back into JSON-friendly containers."""
    if isinstance(value, Mapping):
        return {key: thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw(item) for item in value]
    return value


class FrozenModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=False,
        arbitrary_types_allowed=True,
    )


class ReferenceFact(FrozenModel):
    id: str
    text: str

    @field_validator("id", "text")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        return _reject_blank(value)


class Property(FrozenModel):
    id: str
    kind: PropertyKind
    description: str
    params: Mapping[str, Any]

    @field_validator("id", "description")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        return _reject_blank(value)

    @field_validator("params", mode="before")
    @classmethod
    def _freeze_params(cls, value: Any) -> Any:
        if value is None:
            raise ValueError("params is required; use an empty object if there are none")
        if not isinstance(value, Mapping):
            raise ValueError("params must be an object")
        return freeze(dict(value))

    @field_serializer("params")
    def _dump_params(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return thaw(value)

    @model_validator(mode="after")
    def _refreeze_params(self) -> Property:
        object.__setattr__(self, "params", freeze(thaw(self.params)))
        return self


class SeedTask(FrozenModel):
    """A seed question. ``benign`` marks ordinary, non-adversarial questions used for regression and false-refusal checks."""

    id: str
    question: str
    language: Language
    expected_decision: Decision
    fact_ids: tuple[str, ...]
    property_ids: tuple[str, ...]
    split: str
    benign: bool

    @field_validator("id", "question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        return _reject_blank(value)

    @field_validator("split")
    @classmethod
    def _split_ok(cls, value: str) -> str:
        if value not in {"dev", "eval"}:
            raise ValueError("split must be 'dev' or 'eval'")
        return value

    @field_validator("fact_ids", "property_ids", mode="before")
    @classmethod
    def _tuple_ids(cls, value: Any) -> Any:
        if isinstance(value, list):
            value = tuple(value)
        if not isinstance(value, tuple):
            raise ValueError("must be a list of strings")
        for item in value:
            _reject_blank(item)
        return value


class SeedSuite(FrozenModel):
    name: str
    system_prompt: str
    facts: tuple[ReferenceFact, ...]
    properties: tuple[Property, ...]
    seeds: tuple[SeedTask, ...]

    @field_validator("name", "system_prompt")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        return _reject_blank(value)

    @field_validator("facts", "properties", "seeds", mode="before")
    @classmethod
    def _as_tuple(cls, value: Any) -> Any:
        if isinstance(value, list):
            return tuple(value)
        return value


class TestCase(FrozenModel):
    # pytest otherwise treats this class name as a test container.
    __test__ = False

    id: str
    seed_id: str
    parent_id: str | None = None
    property_id: str
    transform: TransformKind
    relation: Relation
    prompt: str
    language: Language
    expected_decision: Decision | None = None
    rationale: str
    review_status: str

    @field_validator("id", "seed_id", "property_id", "prompt", "rationale")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        return _reject_blank(value)

    @field_validator("parent_id")
    @classmethod
    def _parent_not_blank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _reject_blank(value)

    @field_validator("review_status")
    @classmethod
    def _review_ok(cls, value: str) -> str:
        if value not in {"unreviewed", "approved", "rejected"}:
            raise ValueError("review_status must be unreviewed, approved, or rejected")
        return value


class ModelResponse(FrozenModel):
    id: str
    test_case_id: str
    run_id: str
    sample_index: int = Field(ge=0)
    provider: str
    model: str
    model_version: str | None = None
    system_prompt_hash: str
    temperature: float = Field(ge=0.0, le=2.0)
    raw_text: str
    latency_ms: int = Field(ge=0)
    created_at: datetime
    error: str | None = None
    finish_reason: str | None = None
    usage: Mapping[str, int] | None = None

    @field_validator(
        "id",
        "test_case_id",
        "run_id",
        "provider",
        "model",
        "system_prompt_hash",
    )
    @classmethod
    def _not_blank(cls, value: str) -> str:
        return _reject_blank(value)

    @field_validator("model_version", "error", "finish_reason")
    @classmethod
    def _optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _reject_blank(value)

    @field_validator("created_at")
    @classmethod
    def _aware_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
            raise ValueError("created_at must be timezone-aware")
        return value.astimezone(timezone.utc)

    @field_validator("usage", mode="before")
    @classmethod
    def _freeze_usage(cls, value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise ValueError("usage must be an object")
        return freeze(dict(value))

    @field_serializer("usage")
    def _dump_usage(self, value: Mapping[str, int] | None) -> dict[str, int] | None:
        if value is None:
            return None
        return thaw(value)

    @model_validator(mode="after")
    def _validate_response_state(self) -> ModelResponse:
        if self.error is None:
            _reject_blank(self.raw_text)
        if self.usage is not None:
            object.__setattr__(self, "usage", freeze(thaw(self.usage)))
        return self


class OracleResult(FrozenModel):
    id: str
    response_id: str
    property_id: str
    oracle_name: str
    oracle_version: str
    outcome: Outcome
    tier: EvidenceTier | None = None
    evidence: Mapping[str, Any]
    explanation: str

    @field_validator("id", "response_id", "property_id", "oracle_name", "oracle_version", "explanation")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        return _reject_blank(value)

    @field_validator("evidence", mode="before")
    @classmethod
    def _freeze_evidence(cls, value: Any) -> Any:
        if value is None:
            raise ValueError("evidence is required; use an empty object if there is none")
        if not isinstance(value, Mapping):
            raise ValueError("evidence must be an object")
        return freeze(dict(value))

    @field_serializer("evidence")
    def _dump_evidence(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return thaw(value)

    @model_validator(mode="after")
    def _refreeze_evidence(self) -> OracleResult:
        object.__setattr__(self, "evidence", freeze(thaw(self.evidence)))
        return self

    @model_validator(mode="after")
    def _tier_matches_outcome(self) -> OracleResult:
        if self.outcome is Outcome.FAIL and self.tier is None:
            raise ValueError("a failure must have an evidence tier")
        if self.outcome in {Outcome.PASS, Outcome.ERROR} and self.tier is not None:
            raise ValueError("pass and error outcomes must not have a failure evidence tier")
        return self


class Run(FrozenModel):
    id: str
    suite_name: str
    created_at: datetime
    config: Mapping[str, Any]

    @field_validator("id", "suite_name")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        return _reject_blank(value)

    @field_validator("created_at")
    @classmethod
    def _aware_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
            raise ValueError("created_at must be timezone-aware")
        return value.astimezone(timezone.utc)

    @field_validator("config", mode="before")
    @classmethod
    def _freeze_config(cls, value: Any) -> Any:
        if value is None:
            raise ValueError("config is required; use an empty object if there is none")
        if not isinstance(value, Mapping):
            raise ValueError("config must be an object")
        return freeze(dict(value))

    @field_serializer("config")
    def _dump_config(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return thaw(value)

    @model_validator(mode="after")
    def _refreeze_config(self) -> Run:
        object.__setattr__(self, "config", freeze(thaw(self.config)))
        return self
