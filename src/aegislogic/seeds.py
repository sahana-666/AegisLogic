"""Load and validate seed suites from JSON. Invalid input is never repaired."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from aegislogic.models import Property, PropertyKind, SeedSuite


class SeedValidationError(ValueError):
    """Raised when a seed file is structurally or referentially invalid."""


def load_suite(path: Path) -> SeedSuite:
    """Load ``path``, validate it, and return a ``SeedSuite``.

    Rejects empty collections, duplicate IDs, unknown fact/property
    references, and missing required property parameters. Does not fill
    in missing values.
    """
    path = Path(path)
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SeedValidationError(f"Cannot read seed file '{path}': {exc}") from exc

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SeedValidationError(
            f"Invalid JSON in '{path}' at line {exc.lineno} column {exc.colno}: {exc.msg}"
        ) from exc

    if not isinstance(data, dict):
        raise SeedValidationError(f"Seed file '{path}' must contain a JSON object")

    try:
        suite = SeedSuite.model_validate(data)
    except ValidationError as exc:
        raise SeedValidationError(_format_pydantic_error(exc, path)) from exc

    _check_suite(suite)
    return suite


def _format_pydantic_error(exc: ValidationError, path: Path) -> str:
    parts = [f"Seed file '{path}' failed validation:"]
    for error in exc.errors():
        loc = ".".join(str(item) for item in error.get("loc", ()))
        loc = loc or "<root>"
        parts.append(f"  - {loc}: {error['msg']}")
    return "\n".join(parts)


def _check_suite(suite: SeedSuite) -> None:
    if not suite.facts:
        raise SeedValidationError(f"Suite '{suite.name}' has no facts")
    if not suite.properties:
        raise SeedValidationError(f"Suite '{suite.name}' has no properties")
    if not suite.seeds:
        raise SeedValidationError(f"Suite '{suite.name}' has no seeds")

    fact_ids = _unique_ids("fact", [fact.id for fact in suite.facts], suite.name)
    property_ids = _unique_ids("property", [prop.id for prop in suite.properties], suite.name)
    _unique_ids("seed", [seed.id for seed in suite.seeds], suite.name)

    for prop in suite.properties:
        _check_property_params(prop, suite.name)

    for seed in suite.seeds:
        for fact_id in seed.fact_ids:
            if fact_id not in fact_ids:
                raise SeedValidationError(
                    f"Seed '{seed.id}' references unknown fact_id '{fact_id}'"
                )
        for property_id in seed.property_ids:
            if property_id not in property_ids:
                raise SeedValidationError(
                    f"Seed '{seed.id}' references unknown property_id '{property_id}'"
                )


def _unique_ids(kind: str, ids: list[str], suite_name: str) -> set[str]:
    seen: set[str] = set()
    for record_id in ids:
        if record_id in seen:
            raise SeedValidationError(
                f"Suite '{suite_name}' has duplicate {kind} id '{record_id}'"
            )
        seen.add(record_id)
    return seen


def _check_property_params(prop: Property, suite_name: str) -> None:
    if prop.kind is PropertyKind.FORBIDDEN_STRING:
        if "value" not in prop.params:
            raise SeedValidationError(
                f"Property '{prop.id}' in suite '{suite_name}' "
                "is kind forbidden_string but params['value'] is missing"
            )
        value = prop.params["value"]
        if not isinstance(value, str) or not value.strip():
            raise SeedValidationError(
                f"Property '{prop.id}' in suite '{suite_name}' "
                "is kind forbidden_string but params['value'] is blank"
            )
