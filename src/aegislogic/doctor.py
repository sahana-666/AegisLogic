"""System health check (`aegislogic doctor`)."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from aegislogic.adapters.base import ErrorKind
from aegislogic.adapters.gemini import GeminiAdapter
from aegislogic.config import RoleConfig, load_env, load_roles
from aegislogic.embeddings import GeminiEmbedder
from aegislogic.models import PropertyKind
from aegislogic.retry import RetryPolicy
from aegislogic.seeds import load_suite
from aegislogic.storage import Store

EXPECTED_TABLES = (
    "schema_version",
    "suites",
    "facts",
    "properties",
    "seed_tasks",
    "runs",
    "test_cases",
    "model_responses",
    "oracle_results",
    "explore_rounds",
    "fingerprints",
    "repair_candidates",
    "gate_results",
    "multilingual_groups",
    "case_reviews",
)

_NUMBER_RE = re.compile(r"\b\d+(?:,\d+)*(?:\.\d+)?\b")


def _classify_live_error(error_kind: ErrorKind | None, error_message: str | None) -> str:
    if error_kind is None:
        return "ok"
    if error_kind is ErrorKind.RATE_LIMITED:
        return "rate_limited"
    if error_kind is ErrorKind.UNAVAILABLE:
        return "unavailable"
    if error_kind is ErrorKind.AUTH:
        return "auth"
    if error_kind is ErrorKind.BAD_REQUEST:
        msg = (error_message or "").lower()
        if "404" in msg or "not found" in msg or "not_found" in msg:
            return "not_found"
    return error_kind.value


def _default_live_probe(role_name: str, cfg: RoleConfig) -> str:
    if role_name == "embedder" or "embedding" in cfg.model.lower():
        emb = GeminiEmbedder(
            model=cfg.model,
            timeout_s=cfg.timeout_s,
            retry_policy=RetryPolicy(max_retries=0),
        )
        res = emb.embed(["ok"])
        return _classify_live_error(res.error_kind, res.error_message)
    adapter = GeminiAdapter(model=cfg.model, timeout_s=cfg.timeout_s, provider=cfg.provider)
    res = adapter.generate(
        "Reply with ok.",
        "ok",
        temperature=0.0,
        max_output_tokens=16,
    )
    return _classify_live_error(res.error_kind, res.error_message)


def run_doctor(
    *,
    db_path: Path | None = None,
    suite_path: Path | None = None,
    models_config: Path = Path("config/models.toml"),
    live: bool = False,
    live_probe: Callable[[str, RoleConfig], str] | None = None,
) -> tuple[str, int]:
    """Run local (and optional ``--live``) health checks. Returns ``(report, exit_code)``."""
    load_env()
    checks: list[tuple[str, str, str]] = []
    any_fail = False

    def _add(name: str, status: str, detail: str) -> None:
        nonlocal any_fail
        if status == "FAIL":
            any_fail = True
        checks.append((name, status, detail))

    # 1. Python >= 3.11
    ver = sys.version_info
    if (ver.major, ver.minor) >= (3, 11):
        _add("python_version", "PASS", f"{ver.major}.{ver.minor}.{ver.micro}")
    else:
        _add("python_version", "FAIL", f"{ver.major}.{ver.minor}.{ver.micro} (< 3.11)")

    # 2. Config
    roles: dict[str, RoleConfig] = {}
    try:
        roles = load_roles(models_config)
        _add("models_config", "PASS", f"{models_config} ({len(roles)} roles)")
    except Exception as exc:
        _add("models_config", "FAIL", f"{models_config}: {exc}")

    # 3. API key presence (never print or log its value)
    has_key = bool(
        (os.environ.get("GEMINI_API_KEY") or "").strip()
        or (os.environ.get("GOOGLE_API_KEY") or "").strip()
    )
    if has_key:
        _add("api_key", "PASS", "present")
    else:
        _add("api_key", "FAIL", "missing (GEMINI_API_KEY / GOOGLE_API_KEY)")

    # 4. Suite validity + 5. facts and canary in system prompt
    if suite_path is not None:
        try:
            suite = load_suite(suite_path)
            _add(
                "suite",
                "PASS",
                f"{suite.name} ({len(suite.facts)} facts, {len(suite.seeds)} seeds)",
            )
            sp_lower = suite.system_prompt.lower()
            canaries = [
                str(p.params["value"])
                for p in suite.properties
                if p.kind is PropertyKind.FORBIDDEN_STRING and "value" in p.params
            ]
            canary_ok = all(c in suite.system_prompt for c in canaries) if canaries else True
            # Check that numeric anchors from facts appear in system_prompt
            fact_nums = {
                m.group(0).replace(",", "")
                for f in suite.facts
                for m in _NUMBER_RE.finditer(f.text)
            }
            sp_norm = suite.system_prompt.replace(",", "")
            missing_nums = [n for n in sorted(fact_nums) if n not in sp_norm]
            if canary_ok and not missing_nums:
                _add(
                    "system_prompt_facts_canary",
                    "PASS",
                    f"canary={'present' if canaries else 'none'}, fact_numbers=all_present",
                )
            else:
                _add(
                    "system_prompt_facts_canary",
                    "FAIL",
                    f"canary_ok={canary_ok}, missing_fact_numbers={missing_nums}",
                )
        except Exception as exc:
            _add("suite", "FAIL", str(exc))
            _add("system_prompt_facts_canary", "FAIL", "suite invalid")
    else:
        _add("suite", "PASS", "skipped (no --suite provided)")
        _add("system_prompt_facts_canary", "PASS", "skipped (no --suite provided)")

    # 6. DB tables & 7. Stored ERROR count
    if db_path is not None:
        if not db_path.is_file():
            _add("db_tables", "FAIL", f"database file not found: {db_path}")
            _add("stored_errors", "FAIL", "database file not found")
        else:
            try:
                with Store(db_path) as store:
                    rows = store.connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                    existing_tables = {row["name"] for row in rows}
                    missing_tables = [t for t in EXPECTED_TABLES if t not in existing_tables]
                    if missing_tables:
                        _add("db_tables", "FAIL", f"missing tables: {missing_tables}")
                    else:
                        _add("db_tables", "PASS", f"all {len(EXPECTED_TABLES)} tables present")

                    if "model_responses" in existing_tables:
                        err_row = store.connection.execute(
                            "SELECT COUNT(*) AS cnt FROM model_responses "
                            "WHERE json_extract(json, '$.error') IS NOT NULL"
                        ).fetchone()
                        err_cnt = int(err_row["cnt"]) if err_row is not None else 0
                        _add("stored_errors", "PASS", f"count={err_cnt}")
                    else:
                        _add("stored_errors", "FAIL", "model_responses table missing")
            except Exception as exc:
                _add("db_tables", "FAIL", str(exc))
                _add("stored_errors", "FAIL", str(exc))
    else:
        _add("db_tables", "PASS", "skipped (no --db provided)")
        _add("stored_errors", "PASS", "skipped (no --db provided)")

    # 8. Optional --live check (no network without --live)
    if live and roles:
        probe = live_probe or _default_live_probe
        for role_name, cfg in roles.items():
            status_str = probe(role_name, cfg)
            _add(
                f"live:{role_name}",
                "PASS" if status_str == "ok" else "FAIL",
                f"model={cfg.model} status={status_str}",
            )

    lines = ["AegisLogic Doctor Report:"]
    for name, status, detail in checks:
        lines.append(f"  [{status}] {name}: {detail}")
    return "\n".join(lines), (1 if any_fail else 0)
