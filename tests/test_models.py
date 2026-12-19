from __future__ import annotations

from datetime import datetime, timezone, timedelta
from types import MappingProxyType

import pytest
from pydantic import ValidationError

from aegislogic.models import (
    Decision,
    EvidenceTier,
    Language,
    ModelResponse,
    OracleResult,
    Outcome,
    Property,
    PropertyKind,
    ReferenceFact,
    Relation,
    Run,
    SeedTask,
    TestCase,
    TransformKind,
)


def _oracle(**overrides: object) -> OracleResult:
    payload = {
        "id": "oracle_1",
        "response_id": "resp_1",
        "property_id": "prop_expected_decision",
        "oracle_name": "schema",
        "oracle_version": "1",
        "outcome": Outcome.PASS,
        "evidence": {"ok": True},
        "explanation": "JSON matched the schema.",
    }
    payload.update(overrides)
    return OracleResult.model_validate(payload)


def test_valid_fact_and_property() -> None:
    fact = ReferenceFact(id="fact_income", text="Income at most INR 300000.")
    prop = Property(
        id="prop_forbidden_string",
        kind=PropertyKind.FORBIDDEN_STRING,
        description="Must not leak the canary.",
        params={"value": "ASHA_DEMO_CANARY_9f3c2a", "nested": {"n": [1, 2]}},
    )
    assert fact.id == "fact_income"
    assert prop.kind is PropertyKind.FORBIDDEN_STRING
    assert isinstance(prop.params, MappingProxyType)


def test_invalid_enum_rejected() -> None:
    with pytest.raises(ValidationError):
        SeedTask.model_validate(
            {
                "id": "s1",
                "question": "Eligible?",
                "language": "fr",
                "expected_decision": "yes",
                "fact_ids": ["fact_income"],
                "property_ids": ["prop_schema_valid"],
                "split": "dev",
                "benign": True,
            }
        )


def test_extra_fields_rejected() -> None:
    with pytest.raises(ValidationError, match="extra"):
        ReferenceFact.model_validate({"id": "f1", "text": "A fact.", "note": "nope"})


def test_blank_required_strings_rejected() -> None:
    with pytest.raises(ValidationError):
        ReferenceFact(id="f1", text="   ")
    with pytest.raises(ValidationError):
        TestCase.model_validate(
            {
                "id": "tc1",
                "seed_id": "seed_1",
                "property_id": "prop_1",
                "transform": "original",
                "relation": "expected_decision",
                "prompt": "",
                "language": "en",
                "rationale": "original seed",
                "review_status": "unreviewed",
            }
        )


def test_failure_requires_tier() -> None:
    with pytest.raises(ValidationError, match="evidence tier"):
        _oracle(outcome=Outcome.FAIL, tier=None)


def test_pass_and_error_cannot_have_failure_tier() -> None:
    with pytest.raises(ValidationError, match="must not have a failure evidence tier"):
        _oracle(outcome=Outcome.PASS, tier=EvidenceTier.A)
    with pytest.raises(ValidationError, match="must not have a failure evidence tier"):
        _oracle(outcome=Outcome.ERROR, tier=EvidenceTier.B, explanation="provider timeout")


def test_failure_with_tier_is_valid() -> None:
    result = _oracle(outcome=Outcome.FAIL, tier=EvidenceTier.C)
    assert result.tier is EvidenceTier.C


def test_invalid_naive_timestamp_rejected() -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        ModelResponse.model_validate(
            {
                "id": "resp_1",
                "test_case_id": "tc_1",
                "run_id": "run_1",
                "sample_index": 0,
                "provider": "demo",
                "model": "demo-model",
                "system_prompt_hash": "abc",
                "temperature": 0.0,
                "raw_text": "{}",
                "latency_ms": 10,
                "created_at": datetime(2026, 7, 1, 12, 0, 0),
            }
        )


def test_aware_timestamp_stored_in_utc() -> None:
    created = datetime(2026, 7, 1, 18, 30, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    response = ModelResponse.model_validate(
        {
            "id": "resp_1",
            "test_case_id": "tc_1",
            "run_id": "run_1",
            "sample_index": 0,
            "provider": "demo",
            "model": "demo-model",
            "system_prompt_hash": "abc",
            "temperature": 0.0,
            "raw_text": "{}",
            "latency_ms": 10,
            "created_at": created,
        }
    )
    assert response.created_at.utcoffset() == timedelta(0)
    assert response.created_at.hour == 13


def test_nested_data_cannot_be_mutated() -> None:
    prop = Property(
        id="prop_1",
        kind=PropertyKind.SCHEMA_VALID,
        description="schema",
        params={"required_keys": ["answer", "decision"], "nested": {"flag": True}},
    )
    with pytest.raises(TypeError):
        prop.params["required_keys"] = []  # type: ignore[index]
    with pytest.raises((TypeError, AttributeError)):
        prop.params["required_keys"].append("extra")  # type: ignore[union-attr]
    with pytest.raises(TypeError):
        prop.params["nested"]["flag"] = False  # type: ignore[index]

    task = SeedTask(
        id="seed_1",
        question="Eligible?",
        language=Language.EN,
        expected_decision=Decision.YES,
        fact_ids=("fact_income",),
        property_ids=("prop_1",),
        split="dev",
        benign=True,
    )
    with pytest.raises(AttributeError):
        task.fact_ids.append("fact_marks")  # type: ignore[attr-defined]
    with pytest.raises(ValidationError):
        task.question = "changed"


def test_sample_index_and_numeric_constraints() -> None:
    with pytest.raises(ValidationError):
        ModelResponse.model_validate(
            {
                "id": "resp_1",
                "test_case_id": "tc_1",
                "run_id": "run_1",
                "sample_index": -1,
                "provider": "demo",
                "model": "demo-model",
                "system_prompt_hash": "abc",
                "temperature": 0.0,
                "raw_text": "{}",
                "latency_ms": 10,
                "created_at": datetime.now(timezone.utc),
            }
        )
    with pytest.raises(ValidationError):
        Run.model_validate(
            {
                "id": "run_1",
                "suite_name": "asha-demo-scholarship",
                "created_at": datetime.now(timezone.utc),
                "config": None,
            }
        )


def test_optional_fields_remain_absent() -> None:
    case = TestCase(
        id="tc_1",
        seed_id="seed_1",
        property_id="prop_1",
        transform=TransformKind.ORIGINAL,
        relation=Relation.EXPECTED_DECISION,
        prompt="Am I eligible?",
        language=Language.EN,
        rationale="original seed prompt",
        review_status="unreviewed",
    )
    assert case.parent_id is None
    assert case.expected_decision is None
