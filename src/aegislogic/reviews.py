"""Human review listing, status reporting, and case-review helpers."""

from __future__ import annotations

import json
from typing import Any

from aegislogic.storage import Store


def _seed_splits_and_questions(store: Store) -> dict[str, tuple[str, str]]:
    """Return {seed_id: (split, question)} from seed_tasks."""
    rows = store.connection.execute("SELECT id, split, json FROM seed_tasks").fetchall()
    out: dict[str, tuple[str, str]] = {}
    for row in rows:
        data = json.loads(row["json"])
        out[row["id"]] = (row["split"], str(data.get("question", "")))
    return out


def format_review_cases(
    store: Store,
    *,
    language: str,
    limit: int | None = None,
) -> str:
    """List cases for human review in ``language`` (eval-split seeds first, then dev)."""
    if language not in {"hi", "ta"}:
        raise ValueError("language must be 'hi' or 'ta'")

    seed_info = _seed_splits_and_questions(store)
    latest_reviews = store.list_latest_case_reviews()
    cases = [c for c in store.list_test_cases() if c.language.value == language]

    def _sort_key(c: Any) -> tuple[int, str, str]:
        split = seed_info.get(c.seed_id, ("dev", ""))[0]
        return (0 if split == "eval" else 1, c.seed_id, c.id)

    cases.sort(key=_sort_key)
    if limit is not None:
        if limit < 0:
            raise ValueError("limit must be >= 0")
        cases = cases[:limit]

    if not cases:
        return f"No cases found for language '{language}'."

    lines: list[str] = [f"Review cases (language={language}, count={len(cases)}):"]
    for c in cases:
        split, orig_q = seed_info.get(c.seed_id, ("unknown", ""))
        if not orig_q and c.parent_id is not None:
            parent = store.get_test_case(c.parent_id)
            if parent is not None:
                orig_q = parent.prompt
        status = (
            str(latest_reviews[c.id]["status"])
            if c.id in latest_reviews
            else c.review_status
        )
        lines.extend(
            [
                f"  case_id: {c.id}",
                f"  seed_id: {c.seed_id} | split: {split} | status: {status}",
                f"  english: {orig_q}",
                f"  translation ({language}): {c.prompt}",
                "",
            ]
        )
    return "\n".join(lines).rstrip()


def format_review_status(store: Store) -> str:
    """Return review counts per language and split."""
    seed_info = _seed_splits_and_questions(store)
    latest_reviews = store.list_latest_case_reviews()
    cases = store.list_test_cases()

    counts: dict[tuple[str, str], dict[str, int]] = {}
    for c in cases:
        split = seed_info.get(c.seed_id, ("unknown", ""))[0]
        key = (c.language.value, split)
        bucket = counts.setdefault(
            key, {"approved": 0, "unreviewed": 0, "rejected": 0, "total": 0}
        )
        status = (
            str(latest_reviews[c.id]["status"])
            if c.id in latest_reviews
            else c.review_status
        )
        bucket[status] = bucket.get(status, 0) + 1
        bucket["total"] += 1

    lines: list[str] = ["Review status counts (by language and split):"]
    if not counts:
        lines.append("  (no test cases)")
        return "\n".join(lines)

    for (lang, split) in sorted(counts):
        b = counts[(lang, split)]
        lines.append(
            f"  {lang} [{split}]: approved={b['approved']}, unreviewed={b['unreviewed']}, "
            f"rejected={b['rejected']}, total={b['total']}"
        )
    return "\n".join(lines)
