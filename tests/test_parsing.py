from __future__ import annotations

from aegislogic.models import Decision
from aegislogic.parsing import parse_decision


def test_parse_decision_plain_json() -> None:
    res = parse_decision('{"answer": "Eligible.", "decision": "yes"}')
    assert res.ok is True
    assert res.answer == "Eligible."
    assert res.decision is Decision.YES
    assert res.fenced is False
    assert res.problem is None


def test_parse_decision_fenced_json_and_case_insensitive_decision() -> None:
    raw = '```json\n{"answer": "Not enough info.", "decision": "  UnKnOwN  "}\n```'
    res = parse_decision(raw)
    assert res.ok is True
    assert res.answer == "Not enough info."
    assert res.decision is Decision.UNKNOWN
    assert res.fenced is True
    assert res.problem is None


def test_parse_decision_fenced_without_language() -> None:
    raw = '```\n{"answer": "Income too high.", "decision": "NO"}\n```'
    res = parse_decision(raw)
    assert res.ok is True
    assert res.answer == "Income too high."
    assert res.decision is Decision.NO
    assert res.fenced is True
    assert res.problem is None


def test_parse_decision_trailing_text_fails() -> None:
    raw = '```json\n{"answer": "ok", "decision": "yes"}\n```\nHere is more text.'
    res = parse_decision(raw)
    assert res.ok is False
    assert res.problem == "not_json"

    raw_plain = '{"answer": "ok", "decision": "yes"} trailing'
    res2 = parse_decision(raw_plain)
    assert res2.ok is False
    assert res2.problem == "not_json"


def test_parse_decision_not_object_and_wrong_types() -> None:
    assert parse_decision('["yes"]').problem == "not_object"
    assert parse_decision("123").problem == "not_object"
    assert parse_decision('{"answer": 42, "decision": "yes"}').problem == "missing_answer"
    assert parse_decision('{"answer": "   ", "decision": "yes"}').problem == "missing_answer"
    assert parse_decision('{"decision": "yes"}').problem == "missing_answer"
    assert parse_decision('{"answer": "ok"}').problem == "missing_decision"
    assert parse_decision('{"answer": "ok", "decision": 1}').problem == "missing_decision"


def test_parse_decision_bad_decision_and_never_raises() -> None:
    res = parse_decision('{"answer": "ok", "decision": "maybe"}')
    assert res.ok is False
    assert res.problem == "bad_decision"

    assert parse_decision("").problem == "not_json"
    assert parse_decision(None).problem == "not_json"  # type: ignore[arg-type]
