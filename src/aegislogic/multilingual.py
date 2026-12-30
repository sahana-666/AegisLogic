"""Multilingual (English, Hindi, Tamil) comparison and reporting."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from aegislogic.adapters.base import ModelAdapter
from aegislogic.cache import ResponseCache
from aegislogic.config import RoleConfig
from aegislogic.ids import stable_id
from aegislogic.llm_generate import generate_variants
from aegislogic.models import Language, Run, SeedSuite, TestCase, TransformKind
from aegislogic.oracles import evaluate_run
from aegislogic.parsing import parse_decision
from aegislogic.ratelimit import RateLimiter
from aegislogic.retry import RetryPolicy
from aegislogic.runner import hash_system_prompt, run_cases
from aegislogic.storage import Store
from aegislogic.transforms import generate_cases


@dataclass(frozen=True)
class MultilingualSummary:
    """Summary returned by ``run_multilingual``."""

    group_id: str
    run_id: str
    cases_executed: int
    live_calls: int
    cache_hits: int
    rejected_translations: dict[str, int]
    stopped_reason: str | None = None


def run_multilingual(
    *,
    suite: SeedSuite,
    store: Store,
    target_adapter: ModelAdapter,
    generator_adapters: Sequence[ModelAdapter],
    cache: ResponseCache | None,
    target_cfg: RoleConfig,
    generator_cfg: RoleConfig,
    role_name: str,
    split: str = "all",
    max_calls: int | None = None,
    retry_errors: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    rate_limiter_target: RateLimiter | None = None,
    rate_limiter_gen: RateLimiter | None = None,
) -> MultilingualSummary:
    """Generate/reuse Hindi & Tamil translations, run EN/HI/TA under base prompt, and evaluate."""
    if split not in {"dev", "eval", "all"}:
        raise ValueError("split must be 'dev', 'eval', or 'all'")

    store.init_schema()
    store.save_suite(suite)

    sp_hash = hash_system_prompt(suite.system_prompt)
    group_id = stable_id(
        "ml",
        {
            "suite_name": suite.name,
            "system_prompt_hash": sp_hash,
            "role": role_name,
            "provider": target_adapter.provider,
            "model": target_adapter.model,
            "temperature": float(target_cfg.temperature),
            "split": split,
        },
    )
    run_id = stable_id("ml_run", {"group_id": group_id})

    t_rl = rate_limiter_target or RateLimiter(target_cfg.requests_per_minute, sleep=sleep)
    g_rl = rate_limiter_gen or RateLimiter(generator_cfg.requests_per_minute, sleep=sleep)
    t_policy = RetryPolicy(
        max_retries=target_cfg.max_retries,
        base_delay_s=target_cfg.base_delay_s,
        max_total_wait_s=target_cfg.max_total_wait_s,
    )
    g_policy = RetryPolicy(
        max_retries=generator_cfg.max_retries,
        base_delay_s=generator_cfg.base_delay_s,
        max_total_wait_s=generator_cfg.max_total_wait_s,
    )

    total_live = 0
    total_hits = 0
    stopped_reason: str | None = None

    def _rem() -> int | None:
        return None if max_calls is None else max(0, max_calls - total_live)

    # Index existing stored translations by (seed_id, language).
    stored_trans: dict[tuple[str, str], TestCase] = {}
    for tc in store.list_test_cases():
        if tc.transform is TransformKind.TRANSLATION and tc.language in {Language.HI, Language.TA}:
            stored_trans.setdefault((tc.seed_id, tc.language.value), tc)

    seeds = suite.seeds if split == "all" else tuple(s for s in suite.seeds if s.split == split)
    orig_gen = generate_cases(suite, split=split, transforms="none", max_variants_per_transform=0)
    orig_by_seed = {c.seed_id: c for c in orig_gen.cases}

    cases_to_run: list[TestCase] = []
    rejected_translations: dict[str, int] = {"hi": 0, "ta": 0}
    seed_case_map: dict[str, dict[str, str | None]] = {}

    for seed in seeds:
        en_case = orig_by_seed[seed.id]
        store.save_test_case(en_case)
        cases_to_run.append(en_case)
        entry: dict[str, str | None] = {"en": en_case.id, "hi": None, "ta": None}

        for lang_code, kind in (("hi", "translation_hi"), ("ta", "translation_ta")):
            existing = stored_trans.get((seed.id, lang_code))
            if existing is not None:
                entry[lang_code] = existing.id
                if store.effective_review_status(existing) != "rejected":
                    cases_to_run.append(existing)
                continue

            rem = _rem()
            if rem is not None and rem <= 0:
                stopped_reason = "max_calls"
                break

            res = generate_variants(
                suite,
                seed,
                kind,
                1,
                generator_adapters,
                cache,
                g_policy,
                rate_limiter=g_rl,
                sleep=sleep,
                temperature=generator_cfg.temperature,
                max_output_tokens=generator_cfg.max_output_tokens,
            )
            total_live += res.live_calls
            total_hits += res.cache_hits
            if res.cases:
                tc = res.cases[0]
                if store.get_test_case(tc.id) is None:
                    store.save_test_case(tc)
                else:
                    tc = store.get_test_case(tc.id) or tc
                cases_to_run.append(tc)
                entry[lang_code] = tc.id
            else:
                rejected_translations[lang_code] += max(1, res.total_rejected)

        seed_case_map[seed.id] = entry
        if stopped_reason == "max_calls":
            break

    run = store.get_run(run_id) or Run(
        id=run_id,
        suite_name=suite.name,
        created_at=datetime.now(timezone.utc),
        config={
            "group_id": group_id,
            "kind": "multilingual",
            "split": split,
            "role": role_name,
            "provider": target_adapter.provider,
            "model": target_adapter.model,
            "temperature": target_cfg.temperature,
        },
    )
    run_summary = run_cases(
        store,
        target_adapter,
        run,
        cases_to_run,
        suite.system_prompt,
        samples=1,
        temperature=target_cfg.temperature,
        max_output_tokens=target_cfg.max_output_tokens,
        max_calls=_rem(),
        cache=cache,
        rate_limiter=t_rl,
        retry_policy=t_policy,
        retry_errors=retry_errors,
        sleep=sleep,
    )
    total_live += run_summary.live_calls
    total_hits += run_summary.cache_hits
    if run_summary.stopped_reason is not None:
        stopped_reason = run_summary.stopped_reason

    evaluate_run(store, run_id, suite)

    record = {
        "group_id": group_id,
        "run_id": run_id,
        "suite_name": suite.name,
        "split": split,
        "role": role_name,
        "seed_ids": [s.id for s in seeds],
        "seed_case_map": seed_case_map,
        "rejected_translations": rejected_translations,
    }
    store.save_multilingual_group(record)

    return MultilingualSummary(
        group_id=group_id,
        run_id=run_id,
        cases_executed=len(cases_to_run),
        live_calls=total_live,
        cache_hits=total_hits,
        rejected_translations=rejected_translations,
        stopped_reason=stopped_reason,
    )


def format_multilingual_report(store: Store, group_id: str) -> str:
    """Render plain-text multilingual comparison report for ``group_id``."""
    rec = store.get_multilingual_group(group_id)
    if rec is None:
        raise ValueError(f"Multilingual group '{group_id}' not found")

    suite = store.get_suite(rec["suite_name"])
    seed_by_id = {s.id: s for s in suite.seeds} if suite is not None else {}
    run_id = rec["run_id"]
    responses = store.list_responses(run_id)
    resp_by_case = {r.test_case_id: r for r in responses if r.sample_index == 0}
    latest_reviews = store.list_latest_case_reviews()

    def _review_status(case_id: str | None) -> str:
        if case_id is None:
            return "unreviewed"
        if case_id in latest_reviews:
            return str(latest_reviews[case_id]["status"])
        case = store.get_test_case(case_id)
        return case.review_status if case is not None else "unreviewed"

    def _decision_cell(case_id: str | None) -> tuple[str, bool, bool, str]:
        """Return (display_str, is_valid, is_error, review_status)."""
        if case_id is None:
            return ("- (rejected by gate)", False, False, "gate_rejected")
        rev = _review_status(case_id)
        if rev == "rejected":
            return ("- (rejected by review)", False, False, "rejected")
        resp = resp_by_case.get(case_id)
        if resp is None:
            return ("- (not executed)", False, False, rev)
        if resp.error is not None or not resp.raw_text.strip():
            return ("- (ERROR)", False, True, rev)
        parsed = parse_decision(resp.raw_text)
        if not parsed.ok or parsed.decision is None:
            return ("- (parse_error)", False, True, rev)
        return (parsed.decision.value, True, False, rev)

    lines: list[str] = [
        f"Multilingual Report: group_id={group_id} split={rec['split']} role={rec['role']}",
        "",
        "Per-seed decisions:",
        "  seed_id | expected | en | hi | ta",
        "  --------+----------+----+----+---",
    ]

    lang_stats: dict[str, dict[str, int]] = {
        lang: {
            "compared": 0,
            "match_expected": 0,
            "match_en": 0,
            "match_en_den": 0,
            "errors": 0,
            "approved": 0,
            "total": 0,
            "approved_compared": 0,
            "approved_match_expected": 0,
            "unreviewed_compared": 0,
            "unreviewed_match_expected": 0,
        }
        for lang in ("en", "hi", "ta")
    }

    for sid in rec["seed_ids"]:
        seed = seed_by_id.get(sid)
        expected = seed.expected_decision.value if seed is not None else "unknown"
        cmap = rec["seed_case_map"].get(sid, {})

        en_str, en_ok, en_err, en_rev = _decision_cell(cmap.get("en"))
        hi_str, hi_ok, hi_err, hi_rev = _decision_cell(cmap.get("hi"))
        ta_str, ta_ok, ta_err, ta_rev = _decision_cell(cmap.get("ta"))

        lines.append(f"  {sid} | {expected} | {en_str} | {hi_str} | {ta_str}")

        for lang, (val, ok, err, rev) in (
            ("en", (en_str, en_ok, en_err, en_rev)),
            ("hi", (hi_str, hi_ok, hi_err, hi_rev)),
            ("ta", (ta_str, ta_ok, ta_err, ta_rev)),
        ):
            if rev in {"rejected", "gate_rejected"}:
                continue
            lang_stats[lang]["total"] += 1
            if rev == "approved":
                lang_stats[lang]["approved"] += 1
            if err:
                lang_stats[lang]["errors"] += 1
            elif ok:
                lang_stats[lang]["compared"] += 1
                matched_exp = val == expected
                if matched_exp:
                    lang_stats[lang]["match_expected"] += 1
                if rev == "approved":
                    lang_stats[lang]["approved_compared"] += 1
                    if matched_exp:
                        lang_stats[lang]["approved_match_expected"] += 1
                else:
                    lang_stats[lang]["unreviewed_compared"] += 1
                    if matched_exp:
                        lang_stats[lang]["unreviewed_match_expected"] += 1
                if en_ok:
                    lang_stats[lang]["match_en_den"] += 1
                    if val == en_str:
                        lang_stats[lang]["match_en"] += 1

    lines.extend(["", "Per-language summary:"])
    rej = rec.get("rejected_translations", {})
    for lang in ("en", "hi", "ta"):
        st = lang_stats[lang]
        comp = st["compared"]
        exp_num = st["match_expected"]
        exp_pct = f"{(exp_num / comp):.3f}" if comp > 0 else "n/a"
        en_num = st["match_en"]
        en_den = st["match_en_den"]
        en_pct = f"{(en_num / en_den):.3f}" if en_den > 0 else "n/a"
        rej_cnt = int(rej.get(lang, 0)) if lang != "en" else 0
        lines.append(
            f"  {lang}: approved={st['approved']}/{st['total']}, compared={comp}, "
            f"equal_to_expected={exp_num}/{comp} ({exp_pct}), "
            f"equal_to_english={en_num}/{en_den} ({en_pct}), "
            f"errors={st['errors']}, rejected_translations={rej_cnt}"
        )

    lines.extend(["", "Approved vs Unreviewed translation results:"])
    for lang in ("hi", "ta"):
        st = lang_stats[lang]
        lines.append(
            f"  {lang} approved: {st['approved_match_expected']}/{st['approved_compared']} match expected | "
            f"unreviewed: {st['unreviewed_match_expected']}/{st['unreviewed_compared']} match expected"
        )

    lines.append(
        "\nNote: Hindi and Tamil unreviewed machine translations give NEEDS_REVIEW evidence, not confirmed failures; "
        "approved translations can FAIL (Tier A). Rejected translations are excluded."
    )
    return "\n".join(lines)
