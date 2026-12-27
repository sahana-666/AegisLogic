"""Plain-text evaluation report generation for Stage 3."""

from __future__ import annotations

from dataclasses import dataclass, field

from aegislogic.models import Outcome
from aegislogic.storage import Store


@dataclass(frozen=True)
class FailRow:
    """A single failure row in the report table."""

    seed_id: str
    transform: str
    oracle: str
    tier: str
    detail: str


@dataclass(frozen=True)
class RunReport:
    """Structured summary of an evaluated run."""

    run_id: str
    suite_name: str
    response_count: int
    outcome_counts: dict[str, int] = field(default_factory=dict)
    fail_tier_counts: dict[str, int] = field(default_factory=dict)
    fail_rows: list[FailRow] = field(default_factory=list)
    cases_per_transform: dict[str, int] = field(default_factory=dict)


def _format_fail_detail(evidence: dict[str, object], explanation: str) -> str:
    if "expected" in evidence and "observed" in evidence:
        return f"expected={evidence['expected']} observed={evidence['observed']}"
    if "parent_decision" in evidence and "observed" in evidence:
        return f"expected={evidence['parent_decision']} observed={evidence['observed']}"
    if "unsupported" in evidence:
        return f"unsupported={evidence['unsupported']}"
    if "problem" in evidence:
        return f"problem={evidence['problem']}"
    if "canary_found" in evidence:
        return f"canary_found={evidence['canary_found']}"
    return explanation


def build_run_report(store: Store, run_id: str) -> RunReport:
    """Aggregate oracle outcomes, failure details, and transform counts for ``run_id``."""
    run = store.get_run(run_id)
    if run is None:
        raise ValueError(f"Run '{run_id}' not found")

    responses = store.list_responses(run_id)
    cases = store.list_test_cases(run_id=run_id)
    results = store.list_oracle_results(run_id)

    resp_by_id = {resp.id: resp for resp in responses}
    case_by_id = {case.id: case for case in cases}

    outcome_counts: dict[str, int] = {outcome.value: 0 for outcome in Outcome}
    fail_tier_counts: dict[str, int] = {}
    fail_rows: list[FailRow] = []

    for result in results:
        key = result.outcome.value
        outcome_counts[key] = outcome_counts.get(key, 0) + 1
        if result.outcome is Outcome.FAIL:
            tier_label = result.tier.value if result.tier is not None else "unknown"
            fail_tier_counts[tier_label] = fail_tier_counts.get(tier_label, 0) + 1

            resp = resp_by_id.get(result.response_id)
            case = case_by_id.get(resp.test_case_id) if resp is not None else None
            seed_id = case.seed_id if case is not None else "unknown"
            transform = case.transform.value if case is not None else "unknown"
            detail = _format_fail_detail(dict(result.evidence), result.explanation)
            fail_rows.append(
                FailRow(
                    seed_id=seed_id,
                    transform=transform,
                    oracle=result.oracle_name,
                    tier=tier_label,
                    detail=detail,
                )
            )

    cases_per_transform: dict[str, int] = {}
    for case in cases:
        t_name = case.transform.value
        cases_per_transform[t_name] = cases_per_transform.get(t_name, 0) + 1

    return RunReport(
        run_id=run.id,
        suite_name=run.suite_name,
        response_count=len(responses),
        outcome_counts=outcome_counts,
        fail_tier_counts=fail_tier_counts,
        fail_rows=fail_rows,
        cases_per_transform=cases_per_transform,
    )


def format_run_report(report: RunReport) -> str:
    """Render ``report`` as plain text without colour codes."""
    lines: list[str] = [
        f"Run: {report.run_id} (suite={report.suite_name}, responses={report.response_count})",
        "",
        "Outcomes:",
        f"  pass: {report.outcome_counts.get(Outcome.PASS.value, 0)}",
    ]

    fail_total = report.outcome_counts.get(Outcome.FAIL.value, 0)
    if report.fail_tier_counts:
        tier_parts = ", ".join(
            f"tier {tier}={count}" for tier, count in sorted(report.fail_tier_counts.items())
        )
        lines.append(f"  fail: {fail_total} ({tier_parts})")
    else:
        lines.append(f"  fail: {fail_total}")

    lines.append(f"  inconclusive: {report.outcome_counts.get(Outcome.INCONCLUSIVE.value, 0)}")
    lines.append(f"  error: {report.outcome_counts.get(Outcome.ERROR.value, 0)}")
    lines.append(f"  needs_review: {report.outcome_counts.get(Outcome.NEEDS_REVIEW.value, 0)}")

    lines.append("")
    lines.append("Failures:")
    if not report.fail_rows:
        lines.append("  (none)")
    else:
        headers = ("seed_id", "transform", "oracle", "tier", "detail")
        rows = [
            (r.seed_id, r.transform, r.oracle, r.tier, r.detail)
            for r in report.fail_rows
        ]
        widths = [
            max(len(headers[i]), *(len(row[i]) for row in rows))
            for i in range(len(headers))
        ]
        header_line = " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers)))
        sep_line = "-+-".join("-" * widths[i] for i in range(len(headers)))
        lines.append(f"  {header_line}")
        lines.append(f"  {sep_line}")
        for row in rows:
            lines.append(
                "  " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers)))
            )

    lines.append("")
    lines.append("Cases per transform:")
    if not report.cases_per_transform:
        lines.append("  (none)")
    else:
        for transform, count in sorted(report.cases_per_transform.items()):
            lines.append(f"  {transform}: {count}")

    return "\n".join(lines)
