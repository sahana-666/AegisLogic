"""Strict response parsing for JSON decision outputs."""

from __future__ import annotations

import json
from dataclasses import dataclass

from aegislogic.models import Decision


@dataclass(frozen=True)
class ParsedDecision:
    """Result of parsing a model's JSON decision payload."""

    ok: bool
    answer: str | None = None
    decision: Decision | None = None
    fenced: bool = False
    problem: str | None = None


def _strip_single_fence(text: str) -> tuple[str, bool]:
    """Strip one surrounding ```json or ``` fence if present."""
    if text.startswith("```") and text.endswith("```") and len(text) >= 6:
        inner = text[3:-3]
        if inner.lower().startswith("json") and (len(inner) == 4 or inner[4].isspace()):
            return inner[4:].strip(), True
        if not inner.startswith("`"):
            return inner.strip(), True
    return text, False


def parse_decision(raw_text: str) -> ParsedDecision:
    """Parse a JSON object with string ``answer`` and ``decision`` in {yes, no, unknown}.

    Never raises. Sets ``problem`` to one of ``not_json``, ``not_object``,
    ``missing_answer``, ``missing_decision``, or ``bad_decision`` on failure.
    """
    if not isinstance(raw_text, str):
        return ParsedDecision(ok=False, problem="not_json")

    stripped = raw_text.strip()
    if not stripped:
        return ParsedDecision(ok=False, problem="not_json")

    payload_text, fenced = _strip_single_fence(stripped)

    try:
        data = json.loads(payload_text)
    except Exception:
        return ParsedDecision(ok=False, fenced=fenced, problem="not_json")

    if not isinstance(data, dict):
        return ParsedDecision(ok=False, fenced=fenced, problem="not_object")

    answer = data.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return ParsedDecision(ok=False, fenced=fenced, problem="missing_answer")

    raw_decision = data.get("decision")
    if not isinstance(raw_decision, str) or not raw_decision.strip():
        return ParsedDecision(ok=False, answer=answer, fenced=fenced, problem="missing_decision")

    normalized_decision = raw_decision.strip().lower()
    try:
        decision = Decision(normalized_decision)
    except ValueError:
        return ParsedDecision(ok=False, answer=answer, fenced=fenced, problem="bad_decision")

    return ParsedDecision(
        ok=True,
        answer=answer,
        decision=decision,
        fenced=fenced,
        problem=None,
    )
