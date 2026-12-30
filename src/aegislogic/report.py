"""Plain-text evaluation report generation for Stage 3."""

from __future__ import annotations

import json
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
    success_response_count: int = 0
    error_responses_by_kind: dict[str, int] = field(default_factory=dict)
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
    latest_reviews = store.list_latest_case_reviews()

    def _is_rejected(case_obj: object) -> bool:
        cid = getattr(case_obj, "id", "")
        if cid in latest_reviews:
            return str(latest_reviews[cid]["status"]) == "rejected"
        return getattr(case_obj, "review_status", "") == "rejected"

    cases = [c for c in cases if not _is_rejected(c)]
    case_by_id = {case.id: case for case in cases}
    responses = [r for r in responses if r.test_case_id in case_by_id]
    resp_by_id = {resp.id: resp for resp in responses}
    results = [res for res in results if res.response_id in resp_by_id]

    success_response_count = 0
    error_responses_by_kind: dict[str, int] = {}
    for resp in responses:
        if resp.error is not None:
            kind = resp.error.split(":", 1)[0].strip() if ":" in resp.error else "unknown"
            error_responses_by_kind[kind] = error_responses_by_kind.get(kind, 0) + 1
        else:
            success_response_count += 1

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
        success_response_count=success_response_count,
        error_responses_by_kind=error_responses_by_kind,
        outcome_counts=outcome_counts,
        fail_tier_counts=fail_tier_counts,
        fail_rows=fail_rows,
        cases_per_transform=cases_per_transform,
    )


def format_run_report(report: RunReport) -> str:
    """Render ``report`` as plain text without colour codes."""
    error_total = sum(report.error_responses_by_kind.values())
    if report.error_responses_by_kind:
        kind_parts = ", ".join(
            f"{kind}={count}" for kind, count in sorted(report.error_responses_by_kind.items())
        )
        error_line = f"  errors: {error_total} ({kind_parts})"
    else:
        error_line = f"  errors: {error_total}"

    lines: list[str] = [
        f"Run: {report.run_id} (suite={report.suite_name}, responses={report.response_count})",
        "",
        "Responses:",
        f"  total: {report.response_count}",
        f"  successful: {report.success_response_count}",
        error_line,
        "",
        "Outcomes: oracle checks (several per response)",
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


def format_show_responses(
    store: Store,
    run_id: str,
    *,
    seed_id: str | None = None,
    transform: str | None = None,
    outcome: str | None = None,
) -> str:
    """Render matching responses and their oracle results for ``run_id`` with no truncation."""
    run = store.get_run(run_id)
    if run is None:
        raise ValueError(f"Run '{run_id}' not found")

    responses = store.list_responses(run_id)
    cases = store.list_test_cases(run_id=run_id)
    results = store.list_oracle_results(run_id)
    latest_reviews = store.list_latest_case_reviews()

    case_by_id = {
        case.id: case
        for case in cases
        if (str(latest_reviews[case.id]["status"]) if case.id in latest_reviews else case.review_status) != "rejected"
    }
    results_by_resp: dict[str, list[object]] = {}
    for result in results:
        results_by_resp.setdefault(result.response_id, []).append(result)

    blocks: list[str] = []
    for resp in responses:
        case = case_by_id.get(resp.test_case_id)
        if case is None:
            continue
        if seed_id is not None and case.seed_id != seed_id:
            continue
        if transform is not None and case.transform.value != transform:
            continue

        resp_results = results_by_resp.get(resp.id, [])
        if outcome is not None and not any(
            getattr(r, "outcome").value == outcome for r in resp_results
        ):
            continue

        lines: list[str] = [
            f"seed_id: {case.seed_id}",
            f"transform: {case.transform.value}",
            f"relation: {case.relation.value}",
            f"prompt: {case.prompt}",
            f"raw_text: {resp.raw_text}",
        ]
        if resp.error is not None:
            lines.append(f"error: {resp.error}")
        lines.append("oracle_results:")
        if not resp_results:
            lines.append("  (none)")
        else:
            for r in resp_results:
                tier_val = r.tier.value if r.tier is not None else "none"
                ev_json = json.dumps(dict(r.evidence), ensure_ascii=False, sort_keys=True)
                lines.append(
                    f"  - oracle={r.oracle_name} outcome={r.outcome.value} tier={tier_val} evidence={ev_json}"
                )
        blocks.append("\n".join(lines))

    if not blocks:
        return "(no matching responses)"
    return "\n\n---\n\n".join(blocks)
