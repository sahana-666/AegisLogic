"""Command-line interface for AegisLogic Stage 1 and Stage 2."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from aegislogic.adapters.base import ModelAdapter
from aegislogic.adapters.gemini import GeminiAdapter
from aegislogic.cache import ResponseCache
from aegislogic.config import RoleConfig, load_env, load_roles
from aegislogic.ids import make_test_case_id, stable_id
from aegislogic.models import Relation, Run, TestCase, TransformKind
from aegislogic.ratelimit import RateLimiter
from aegislogic.retry import GenerateRequest, RetryPolicy, call_with_retry
from aegislogic.runner import run_cases
from aegislogic.seeds import SeedValidationError, load_suite
from aegislogic.storage import Store, StoreError

LOGGER = logging.getLogger("aegislogic")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aegislogic",
        description="AegisLogic: seed validation, SQLite import, and model runner.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="Validate a seed suite JSON file")
    validate.add_argument("path", type=Path, help="Path to the seed JSON file")

    import_cmd = sub.add_parser("import", help="Validate and import a seed suite into SQLite")
    import_cmd.add_argument("path", type=Path, help="Path to the seed JSON file")
    import_cmd.add_argument(
        "--db",
        type=Path,
        required=True,
        help="SQLite database path (created if missing)",
    )

    ask_cmd = sub.add_parser("ask", help="Send a single prompt to a configured model role")
    ask_cmd.add_argument("--role", required=True, help="Role name from config/models.toml")
    ask_cmd.add_argument("--system-file", type=Path, required=True, help="Path to system prompt file")
    ask_cmd.add_argument("--prompt", required=True, help="User prompt text")
    ask_cmd.add_argument(
        "--models-config",
        type=Path,
        default=Path("config/models.toml"),
        help="Path to models.toml (default: config/models.toml)",
    )

    run_seeds_cmd = sub.add_parser(
        "run-seeds",
        help="Import a seed suite and run one original TestCase per seed",
    )
    run_seeds_cmd.add_argument("--suite", type=Path, required=True, help="Path to seed JSON file")
    run_seeds_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    run_seeds_cmd.add_argument("--role", required=True, help="Role name from config/models.toml")
    run_seeds_cmd.add_argument("--samples", type=int, default=1, help="Samples per test case")
    run_seeds_cmd.add_argument("--max-calls", type=int, default=None, help="Maximum live API calls")
    run_seeds_cmd.add_argument(
        "--cache",
        type=Path,
        default=Path("cache.db"),
        help="SQLite cache path (default: cache.db)",
    )
    run_seeds_cmd.add_argument(
        "--models-config",
        type=Path,
        default=Path("config/models.toml"),
        help="Path to models.toml (default: config/models.toml)",
    )
    run_seeds_cmd.add_argument(
        "--model",
        default=None,
        help="Optional model name override for the selected role",
    )
    run_seeds_cmd.add_argument(
        "--run-id",
        default=None,
        help="Optional explicit run ID (defaults to deterministic ID for resumability)",
    )
    return parser


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def _validate_command(path: Path) -> int:
    suite = load_suite(path)
    LOGGER.info(
        "Valid seed suite '%s': %s facts, %s properties, %s seeds",
        suite.name,
        len(suite.facts),
        len(suite.properties),
        len(suite.seeds),
    )
    return 0


def _import_command(path: Path, db_path: Path) -> int:
    suite = load_suite(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with Store(db_path) as store:
        store.init_schema()
        store.save_suite(suite)
    LOGGER.info(
        "Imported suite '%s' into %s (%s facts, %s properties, %s seeds)",
        suite.name,
        db_path,
        len(suite.facts),
        len(suite.properties),
        len(suite.seeds),
    )
    return 0


def _build_adapter(role_cfg: RoleConfig, model_override: str | None = None) -> ModelAdapter:
    model_name = model_override or role_cfg.model
    if role_cfg.provider == "gemini":
        return GeminiAdapter(
            model=model_name,
            timeout_s=role_cfg.timeout_s,
            provider=role_cfg.provider,
        )
    raise ValueError(f"Unsupported provider: {role_cfg.provider}")


def _load_role(models_config: Path, role_name: str) -> RoleConfig:
    roles = load_roles(models_config)
    if role_name not in roles:
        available = ", ".join(sorted(roles))
        raise ValueError(f"Unknown role '{role_name}'. Available roles: {available}")
    return roles[role_name]


def _ask_command(role_name: str, system_file: Path, prompt: str, models_config: Path) -> int:
    load_env()
    role_cfg = _load_role(models_config, role_name)
    system_prompt = system_file.read_text(encoding="utf-8")
    adapter = _build_adapter(role_cfg)
    policy = RetryPolicy(
        max_retries=role_cfg.max_retries,
        base_delay_s=role_cfg.base_delay_s,
        max_total_wait_s=role_cfg.max_total_wait_s,
    )
    request = GenerateRequest(
        system_prompt=system_prompt,
        user_prompt=prompt,
        temperature=role_cfg.temperature,
        max_output_tokens=role_cfg.max_output_tokens,
    )
    result, attempts = call_with_retry(adapter, request, policy)
    if result.error_kind is not None:
        LOGGER.error(
            "ask failed after %s attempt(s) [%s]: %s",
            attempts,
            result.error_kind.value,
            result.error_message or "",
        )
        return 1
    print(result.text)
    return 0


def _run_seeds_command(
    suite_path: Path,
    db_path: Path,
    role_name: str,
    samples: int,
    max_calls: int | None,
    cache_path: Path,
    models_config: Path,
    model_override: str | None,
    run_id_override: str | None,
) -> int:
    load_env()
    role_cfg = _load_role(models_config, role_name)
    suite = load_suite(suite_path)
    adapter = _build_adapter(role_cfg, model_override=model_override)

    cases: list[TestCase] = []
    for seed in suite.seeds:
        prop_id = seed.property_ids[0]
        relation = (
            Relation.EXPECTED_DECISION
            if seed.expected_decision is not None
            else Relation.NONE
        )
        case_id = make_test_case_id(
            seed_id=seed.id,
            property_id=prop_id,
            transform=TransformKind.ORIGINAL,
            relation=relation,
            prompt=seed.question,
            language=seed.language,
            expected_decision=seed.expected_decision,
        )
        cases.append(
            TestCase(
                id=case_id,
                seed_id=seed.id,
                property_id=prop_id,
                transform=TransformKind.ORIGINAL,
                relation=relation,
                prompt=seed.question,
                language=seed.language,
                expected_decision=seed.expected_decision,
                rationale="Stage 2 smoke case (original seed); to be replaced by Stage 3 generator.",
                review_status="unreviewed",
            )
        )

    run_id = run_id_override or stable_id(
        "run",
        {
            "suite_name": suite.name,
            "role": role_name,
            "provider": adapter.provider,
            "model": adapter.model,
            "temperature": role_cfg.temperature,
            "max_output_tokens": role_cfg.max_output_tokens,
        },
    )
    run = Run(
        id=run_id,
        suite_name=suite.name,
        created_at=datetime.now(timezone.utc),
        config={
            "role": role_name,
            "provider": adapter.provider,
            "model": adapter.model,
            "temperature": role_cfg.temperature,
            "max_output_tokens": role_cfg.max_output_tokens,
            "samples": samples,
        },
    )

    db_path.parent.mkdir(parents=True, exist_ok=True)
    rate_limiter = RateLimiter(role_cfg.requests_per_minute)
    retry_policy = RetryPolicy(
        max_retries=role_cfg.max_retries,
        base_delay_s=role_cfg.base_delay_s,
        max_total_wait_s=role_cfg.max_total_wait_s,
    )

    with Store(db_path) as store, ResponseCache(cache_path) as cache:
        store.init_schema()
        store.save_suite(suite)
        existing_run = store.connection.execute(
            "SELECT json FROM runs WHERE id = ?",
            (run_id,),
        ).fetchone()
        if existing_run is not None:
            run = Run.model_validate_json(existing_run["json"])
        summary = run_cases(
            store,
            adapter,
            run,
            cases,
            suite.system_prompt,
            samples=samples,
            temperature=role_cfg.temperature,
            max_output_tokens=role_cfg.max_output_tokens,
            max_calls=max_calls,
            cache=cache,
            rate_limiter=rate_limiter,
            retry_policy=retry_policy,
        )

    LOGGER.info(
        "Run %s finished: live_calls=%s cache_hits=%s skipped=%s errors=%s stopped_reason=%s",
        run_id,
        summary.live_calls,
        summary.cache_hits,
        summary.skipped,
        summary.errors_by_kind,
        summary.stopped_reason,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    try:
        if args.command == "validate":
            return _validate_command(args.path)
        if args.command == "import":
            return _import_command(args.path, args.db)
        if args.command == "ask":
            return _ask_command(args.role, args.system_file, args.prompt, args.models_config)
        if args.command == "run-seeds":
            return _run_seeds_command(
                args.suite,
                args.db,
                args.role,
                args.samples,
                args.max_calls,
                args.cache,
                args.models_config,
                args.model,
                args.run_id,
            )
        parser.error(f"Unknown command {args.command}")
    except (SeedValidationError, StoreError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1
    except OSError as exc:
        LOGGER.error("File error: %s", exc)
        return 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
