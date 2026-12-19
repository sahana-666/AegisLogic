from __future__ import annotations

import unicodedata

import pytest

from aegislogic.ids import make_response_id, make_test_case_id, stable_id


def test_stable_id_is_deterministic() -> None:
    payload = {"b": 2, "a": "eligibility"}
    first = stable_id("fact", payload)
    second = stable_id("fact", payload)
    assert first == second
    assert first.startswith("fact_")
    assert len(first.split("_", 1)[1]) == 16


def test_stable_id_ignores_key_order() -> None:
    left = stable_id("seed", {"question": "q", "decision": "yes", "n": 1})
    right = stable_id("seed", {"n": 1, "decision": "yes", "question": "q"})
    assert left == right


def test_stable_id_repeatable_across_calls() -> None:
    values = [stable_id("prop", {"kind": "forbidden_string", "value": "x"}) for _ in range(5)]
    assert len(set(values)) == 1


def test_unicode_nfc_equivalence() -> None:
    composed = unicodedata.normalize("NFC", "café")
    decomposed = unicodedata.normalize("NFD", "café")
    assert composed != decomposed
    assert stable_id("text", {"s": composed}) == stable_id("text", {"s": decomposed})


def test_nested_unicode_content() -> None:
    composed = unicodedata.normalize("NFC", "नाम")
    decomposed = unicodedata.normalize("NFD", "नाम")
    left = stable_id("tc", {"outer": {"label": composed, "items": [composed]}})
    right = stable_id("tc", {"outer": {"items": [decomposed], "label": decomposed}})
    assert left == right


def test_different_content_produces_different_ids() -> None:
    a = stable_id("fact", {"text": "income at most 300000"})
    b = stable_id("fact", {"text": "income at most 300001"})
    assert a != b


def test_test_case_id_changes_with_relation_or_decision() -> None:
    base = dict(
        seed_id="seed_1",
        property_id="prop_expected_decision",
        transform="original",
        relation="expected_decision",
        prompt="Am I eligible?",
        language="en",
        expected_decision="yes",
    )
    original = make_test_case_id(**base)
    changed_relation = make_test_case_id(**{**base, "relation": "same_decision"})
    changed_decision = make_test_case_id(**{**base, "expected_decision": "no"})
    assert original != changed_relation
    assert original != changed_decision


def test_blank_prefix_rejected() -> None:
    with pytest.raises(ValueError, match="prefix"):
        stable_id("  ", {"a": 1})


def test_response_id_changes_with_system_prompt_hash() -> None:
    base = dict(
        test_case_id="tc_1",
        run_id="run_1",
        sample_index=0,
        provider="demo",
        model="demo-model",
        system_prompt_hash="hash_a",
        temperature=0.0,
    )
    first = make_response_id(**base)
    second = make_response_id(**{**base, "system_prompt_hash": "hash_b"})
    assert first != second
