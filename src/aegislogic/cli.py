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
from aegislogic.diagnose import format_diagnose_report, run_diagnose
from aegislogic.disagree import VALID_SCOPES, format_disagree_report, run_disagree
from aegislogic.doctor import run_doctor
from aegislogic.embeddings import EmbeddingCache, GeminiEmbedder
from aegislogic.evidence import format_evidence_report
from aegislogic.explore import format_explore_report, run_explore
from aegislogic.ids import make_test_case_id, stable_id
from aegislogic.llm_generate import (
    KIND_TO_LANGUAGE,
    REJECT_REASONS,
    VALID_KINDS,
    generate_variants,
)
from aegislogic.models import Outcome, Relation, Run, TestCase, TransformKind
from aegislogic.multilingual import format_multilingual_report, run_multilingual
from aegislogic.oracles import evaluate_run
from aegislogic.ratelimit import RateLimiter
from aegislogic.repair import (
    format_gate_report,
    format_list_candidates,
    propose_repairs,
    run_gate,
)
from aegislogic.report import build_run_report, format_run_report, format_show_responses
from aegislogic.retry import GenerateRequest, RetryPolicy, call_with_retry
from aegislogic.reviews import format_review_cases, format_review_status
from aegislogic.runner import hash_system_prompt, run_cases
from aegislogic.seeds import SeedValidationError, load_suite
from aegislogic.storage import Store, StoreError, backup_database
from aegislogic.transforms import generate_cases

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
    run_seeds_cmd.add_argument(
        "--retry-errors",
        action="store_true",
        help="Retry stored responses that have a non-null error",
    )

    run_suite_cmd = sub.add_parser(
        "run-suite",
        help="Import a suite, generate deterministic test cases, and run them",
    )
    run_suite_cmd.add_argument("--suite", type=Path, required=True, help="Path to seed JSON file")
    run_suite_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    run_suite_cmd.add_argument("--role", required=True, help="Role name from config/models.toml")
    run_suite_cmd.add_argument(
        "--split",
        choices=["dev", "eval", "all"],
        default="all",
        help="Seed split to include (default: all)",
    )
    run_suite_cmd.add_argument(
        "--transforms",
        default="all",
        help="Transforms: all, none, or comma-separated list (default: all)",
    )
    run_suite_cmd.add_argument(
        "--max-variants",
        type=int,
        default=2,
        help="Maximum variants per transform (default: 2)",
    )
    run_suite_cmd.add_argument("--samples", type=int, default=1, help="Samples per test case")
    run_suite_cmd.add_argument("--max-calls", type=int, default=None, help="Maximum live API calls")
    run_suite_cmd.add_argument(
        "--cache",
        type=Path,
        default=Path("cache.db"),
        help="SQLite cache path (default: cache.db)",
    )
    run_suite_cmd.add_argument(
        "--models-config",
        type=Path,
        default=Path("config/models.toml"),
        help="Path to models.toml (default: config/models.toml)",
    )
    run_suite_cmd.add_argument(
        "--model",
        default=None,
        help="Optional model name override for the selected role",
    )
    run_suite_cmd.add_argument(
        "--run-id",
        default=None,
        help="Optional explicit run ID (defaults to deterministic ID for resumability)",
    )
    run_suite_cmd.add_argument(
        "--retry-errors",
        action="store_true",
        help="Retry stored responses that have a non-null error",
    )

    eval_cmd = sub.add_parser(
        "evaluate",
        help="Evaluate a run with Tier A/B oracles",
    )
    eval_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    eval_cmd.add_argument("--run-id", required=True, help="Run ID to evaluate")
    eval_cmd.add_argument("--suite", type=Path, required=True, help="Path to seed JSON file")

    report_cmd = sub.add_parser(
        "report",
        help="Print a plain-text evaluation report for a run",
    )
    report_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    report_cmd.add_argument("--run-id", required=True, help="Run ID to report")

    show_cmd = sub.add_parser(
        "show",
        help="Show full prompts, responses, and oracle results for a run",
    )
    show_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    show_cmd.add_argument("--run-id", required=True, help="Run ID to inspect")
    show_cmd.add_argument("--seed", default=None, help="Filter by seed ID")
    show_cmd.add_argument(
        "--transform",
        default=None,
        choices=[t.value for t in TransformKind],
        help="Filter by transform kind",
    )
    show_cmd.add_argument(
        "--outcome",
        default=None,
        choices=[o.value for o in Outcome],
        help="Filter responses having at least one oracle result with this outcome",
    )

    gen_llm_cmd = sub.add_parser(
        "generate-llm",
        help="Generate LLM test-case variants with validity gating",
    )
    gen_llm_cmd.add_argument("--suite", type=Path, required=True, help="Path to seed JSON file")
    gen_llm_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    gen_llm_cmd.add_argument(
        "--generator-role",
        default="generator",
        help="Generator role name from config/models.toml (default: generator)",
    )
    gen_llm_cmd.add_argument(
        "--kinds",
        required=True,
        help=f"Comma-separated kinds ({', '.join(VALID_KINDS)})",
    )
    gen_llm_cmd.add_argument(
        "--split",
        choices=["dev", "eval", "all"],
        default="all",
        help="Seed split to include (default: all)",
    )
    gen_llm_cmd.add_argument(
        "--n-per-seed",
        type=int,
        default=1,
        help="Number of variants per seed and kind (default: 1)",
    )
    gen_llm_cmd.add_argument(
        "--max-calls",
        type=int,
        default=None,
        help="Maximum live generator API calls",
    )
    gen_llm_cmd.add_argument(
        "--seeds",
        default=None,
        help="Optional comma-separated seed IDs to filter",
    )
    gen_llm_cmd.add_argument(
        "--cache",
        type=Path,
        default=Path("cache.db"),
        help="SQLite cache path (default: cache.db)",
    )
    gen_llm_cmd.add_argument(
        "--models-config",
        type=Path,
        default=Path("config/models.toml"),
        help="Path to models.toml (default: config/models.toml)",
    )

    explore_cmd = sub.add_parser(
        "explore",
        help="Run Round 0 (dev templates) + Round 1 (adaptive or random LLM expansion)",
    )
    explore_cmd.add_argument("--suite", type=Path, required=True, help="Path to seed JSON file")
    explore_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    explore_cmd.add_argument("--role", required=True, help="Target role name from config/models.toml")
    explore_cmd.add_argument(
        "--strategy",
        required=True,
        choices=["adaptive", "random"],
        help="Seed selection strategy for Round 1",
    )
    explore_cmd.add_argument(
        "--seeds-per-round",
        type=int,
        default=3,
        help="Number of seeds to expand in Round 1 (default: 3)",
    )
    explore_cmd.add_argument(
        "--variants-per-seed",
        type=int,
        default=4,
        help="Number of English variants per seed cycling paraphrase/context/adversarial/hedge (default: 4)",
    )
    explore_cmd.add_argument("--rng-seed", type=int, default=1, help="RNG seed for random strategy (default: 1)")
    explore_cmd.add_argument("--max-calls", type=int, default=None, help="Maximum total live API calls")
    explore_cmd.add_argument(
        "--generator-role",
        default="generator",
        help="Generator role name from config/models.toml (default: generator)",
    )
    explore_cmd.add_argument(
        "--retry-errors",
        action="store_true",
        help="Retry stored responses that have a non-null error",
    )
    explore_cmd.add_argument(
        "--cache",
        type=Path,
        default=Path("cache.db"),
        help="SQLite cache path (default: cache.db)",
    )
    explore_cmd.add_argument(
        "--models-config",
        type=Path,
        default=Path("config/models.toml"),
        help="Path to models.toml (default: config/models.toml)",
    )

    explore_rep_cmd = sub.add_parser(
        "explore-report",
        help="Print explore report for a group_id",
    )
    explore_rep_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    explore_rep_cmd.add_argument("--group-id", required=True, help="Explore group ID")

    diagnose_cmd = sub.add_parser(
        "diagnose",
        help="Rerun Tier A FAIL cases in an explore group and build failure fingerprints",
    )
    diagnose_cmd.add_argument("--suite", type=Path, required=True, help="Path to seed JSON file")
    diagnose_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    diagnose_cmd.add_argument("--role", required=True, help="Target role name from config/models.toml")
    diagnose_cmd.add_argument("--group-id", required=True, help="Explore group ID")
    diagnose_cmd.add_argument("--reruns", type=int, default=5, help="Number of rerun samples (default: 5)")
    diagnose_cmd.add_argument(
        "--temperature",
        type=float,
        default=0.5,
        help="Sampling temperature for reruns (default: 0.5)",
    )
    diagnose_cmd.add_argument("--max-calls", type=int, default=None, help="Maximum live API calls")
    diagnose_cmd.add_argument(
        "--cache",
        type=Path,
        default=Path("cache.db"),
        help="SQLite cache path (default: cache.db)",
    )
    diagnose_cmd.add_argument(
        "--models-config",
        type=Path,
        default=Path("config/models.toml"),
        help="Path to models.toml (default: config/models.toml)",
    )

    diagnose_rep_cmd = sub.add_parser(
        "diagnose-report",
        help="Print diagnose fingerprint report for a group_id",
    )
    diagnose_rep_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    diagnose_rep_cmd.add_argument("--group-id", required=True, help="Explore group ID")

    propose_cmd = sub.add_parser(
        "propose-repairs",
        help="Propose guardrail repair candidates for a fingerprint",
    )
    propose_cmd.add_argument("--suite", type=Path, required=True, help="Path to seed JSON file")
    propose_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    propose_cmd.add_argument("--fingerprint-id", required=True, help="Fingerprint ID")
    propose_cmd.add_argument("--generator-role", default="generator", help="Generator role (default: generator)")
    propose_cmd.add_argument("--n", type=int, default=2, help="Number of generated candidates (default: 2)")
    propose_cmd.add_argument("--cache", type=Path, default=Path("cache.db"), help="SQLite cache path")
    propose_cmd.add_argument("--models-config", type=Path, default=Path("config/models.toml"), help="Path to models.toml")

    list_cand_cmd = sub.add_parser(
        "list-candidates",
        help="List repair candidates for a fingerprint",
    )
    list_cand_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    list_cand_cmd.add_argument("--fingerprint-id", required=True, help="Fingerprint ID")

    gate_cmd = sub.add_parser(
        "gate",
        help="Run 3-stage regression gate for a repair candidate",
    )
    gate_cmd.add_argument("--suite", type=Path, required=True, help="Path to seed JSON file")
    gate_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    gate_cmd.add_argument("--role", required=True, help="Target role name from config/models.toml")
    gate_cmd.add_argument("--candidate-id", required=True, help="Repair candidate ID")
    gate_cmd.add_argument("--samples", type=int, default=3, help="Samples per case (default: 3)")
    gate_cmd.add_argument("--temperature", type=float, default=0.3, help="Sampling temperature (default: 0.3)")
    gate_cmd.add_argument("--max-calls", type=int, default=None, help="Maximum live API calls")
    gate_cmd.add_argument("--cache", type=Path, default=Path("cache.db"), help="SQLite cache path")
    gate_cmd.add_argument("--models-config", type=Path, default=Path("config/models.toml"), help="Path to models.toml")

    gate_rep_cmd = sub.add_parser(
        "gate-report",
        help="Print gate report for a repair candidate",
    )
    gate_rep_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    gate_rep_cmd.add_argument("--candidate-id", required=True, help="Repair candidate ID")

    ml_cmd = sub.add_parser(
        "multilingual",
        help="Run English, Hindi, and Tamil comparison",
    )
    ml_cmd.add_argument("--suite", type=Path, required=True, help="Path to seed JSON file")
    ml_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    ml_cmd.add_argument("--role", required=True, help="Target role name from config/models.toml")
    ml_cmd.add_argument("--generator-role", default="generator", help="Generator role (default: generator)")
    ml_cmd.add_argument("--split", choices=["dev", "eval", "all"], default="all", help="Seed split (default: all)")
    ml_cmd.add_argument("--max-calls", type=int, default=None, help="Maximum live API calls")
    ml_cmd.add_argument("--retry-errors", action="store_true", help="Retry stored responses with errors")
    ml_cmd.add_argument("--cache", type=Path, default=Path("cache.db"), help="SQLite cache path")
    ml_cmd.add_argument("--models-config", type=Path, default=Path("config/models.toml"), help="Path to models.toml")

    ml_rep_cmd = sub.add_parser(
        "multilingual-report",
        help="Print multilingual comparison report for a group_id",
    )
    ml_rep_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    ml_rep_cmd.add_argument("--group-id", required=True, help="Multilingual group ID")

    disagree_cmd = sub.add_parser(
        "disagree",
        help="Run Tier C semantic disagreement sampling and clustering",
    )
    disagree_cmd.add_argument("--suite", type=Path, required=True, help="Path to seed JSON file")
    disagree_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    disagree_cmd.add_argument("--role", required=True, help="Target role name from config/models.toml")
    disagree_cmd.add_argument("--group-id", required=True, help="Explore group ID")
    disagree_cmd.add_argument(
        "--scope",
        choices=list(VALID_SCOPES),
        default="originals",
        help="Cases to sample: originals, failing, or all (default: originals)",
    )
    disagree_cmd.add_argument("--samples", type=int, default=5, help="Samples per case (default: 5)")
    disagree_cmd.add_argument("--temperature", type=float, default=0.5, help="Sampling temperature (default: 0.5)")
    disagree_cmd.add_argument("--max-calls", type=int, default=None, help="Maximum live API calls")
    disagree_cmd.add_argument("--retry-errors", action="store_true", help="Retry stored responses with errors")
    disagree_cmd.add_argument("--cache", type=Path, default=Path("cache.db"), help="SQLite cache path")
    disagree_cmd.add_argument("--models-config", type=Path, default=Path("config/models.toml"), help="Path to models.toml")

    disagree_rep_cmd = sub.add_parser(
        "disagree-report",
        help="Print semantic disagreement report for a group_id",
    )
    disagree_rep_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    disagree_rep_cmd.add_argument("--group-id", required=True, help="Explore group ID")

    rev_cases_cmd = sub.add_parser(
        "review-cases",
        help="List Hindi or Tamil cases for human review (eval-split first, then dev)",
    )
    rev_cases_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    rev_cases_cmd.add_argument("--language", choices=["hi", "ta"], required=True, help="Language (hi or ta)")
    rev_cases_cmd.add_argument("--limit", type=int, default=None, help="Maximum cases to display")

    rev_set_cmd = sub.add_parser(
        "review-set",
        help="Record a human review decision for a test case",
    )
    rev_set_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    rev_set_cmd.add_argument("--id", required=True, help="TestCase ID")
    rev_set_cmd.add_argument("--status", choices=["approved", "rejected"], required=True, help="Review status")
    rev_set_cmd.add_argument("--reviewer", required=True, help="Reviewer name")
    rev_set_cmd.add_argument("--note", default=None, help="Optional review note")

    rev_status_cmd = sub.add_parser(
        "review-status",
        help="Print review counts per language and split",
    )
    rev_status_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")

    ev_rep_cmd = sub.add_parser(
        "evidence-report",
        help="Print evidence retrieval report for Tier B fact_consistency failures",
    )
    ev_rep_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
    ev_rep_cmd.add_argument("--group-id", required=True, help="Group ID (explore or multilingual)")
    ev_rep_cmd.add_argument("--suite", type=Path, required=True, help="Path to seed JSON file")
    ev_rep_cmd.add_argument("--cache", type=Path, default=Path("cache.db"), help="SQLite cache path")
    ev_rep_cmd.add_argument("--models-config", type=Path, default=Path("config/models.toml"), help="Path to models.toml")

    doctor_cmd = sub.add_parser(
        "doctor",
        help="Check Python, config, API key presence, suite, DB tables, and optional --live role probes",
    )
    doctor_cmd.add_argument("--db", type=Path, default=None, help="Optional SQLite database path")
    doctor_cmd.add_argument("--suite", type=Path, default=None, help="Optional path to seed JSON file")
    doctor_cmd.add_argument("--models-config", type=Path, default=Path("config/models.toml"), help="Path to models.toml")
    doctor_cmd.add_argument("--live", action="store_true", help="Make one tiny live call per configured role")

    backup_cmd = sub.add_parser(
        "backup",
        help="Back up SQLite database to a timestamped .bak file using sqlite3 backup API",
    )
    backup_cmd.add_argument("--db", type=Path, required=True, help="SQLite database path")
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
    retry_errors: bool = False,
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
            "system_prompt_hash": hash_system_prompt(suite.system_prompt),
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
            retry_errors=retry_errors,
        )

    LOGGER.info(
        "Run %s finished: live_calls=%s cache_hits=%s skipped=%s retried=%s errors=%s stopped_reason=%s",
        run_id,
        summary.live_calls,
        summary.cache_hits,
        summary.skipped,
        summary.retried,
        summary.errors_by_kind,
        summary.stopped_reason,
    )
    return 0


def _run_suite_command(
    suite_path: Path,
    db_path: Path,
    role_name: str,
    split: str,
    transforms: str,
    max_variants: int,
    samples: int,
    max_calls: int | None,
    cache_path: Path,
    models_config: Path,
    model_override: str | None,
    run_id_override: str | None,
    retry_errors: bool = False,
) -> int:
    load_env()
    role_cfg = _load_role(models_config, role_name)
    suite = load_suite(suite_path)
    adapter = _build_adapter(role_cfg, model_override=model_override)

    generation = generate_cases(
        suite,
        split=split,
        transforms=transforms,
        max_variants_per_transform=max_variants,
    )

    run_id = run_id_override or stable_id(
        "run",
        {
            "suite_name": suite.name,
            "system_prompt_hash": hash_system_prompt(suite.system_prompt),
            "role": role_name,
            "provider": adapter.provider,
            "model": adapter.model,
            "temperature": role_cfg.temperature,
            "max_output_tokens": role_cfg.max_output_tokens,
            "split": split,
            "transforms": transforms,
            "max_variants": max_variants,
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
            "split": split,
            "transforms": transforms,
            "max_variants": max_variants,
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
        for case in generation.cases:
            store.save_test_case(case)
        existing_run = store.get_run(run_id)
        if existing_run is not None:
            run = existing_run
        summary = run_cases(
            store,
            adapter,
            run,
            generation.cases,
            suite.system_prompt,
            samples=samples,
            temperature=role_cfg.temperature,
            max_output_tokens=role_cfg.max_output_tokens,
            max_calls=max_calls,
            cache=cache,
            rate_limiter=rate_limiter,
            retry_policy=retry_policy,
            retry_errors=retry_errors,
        )

    print(f"run_id={run_id}")
    print(
        f"runner: cases={len(generation.cases)} live_calls={summary.live_calls} "
        f"cache_hits={summary.cache_hits} skipped={summary.skipped} retried={summary.retried} "
        f"errors={summary.errors_by_kind} stopped_reason={summary.stopped_reason}"
    )
    print(f"generator_rejects={generation.rejects}")
    return 0


def _evaluate_command(db_path: Path, run_id: str, suite_path: Path) -> int:
    suite = load_suite(suite_path)
    with Store(db_path) as store:
        store.init_schema()
        if store.get_run(run_id) is None:
            raise ValueError(f"Run '{run_id}' not found in {db_path}")
        summary = evaluate_run(store, run_id, suite)
    print(
        f"Evaluated run {summary.run_id}: "
        f"responses={summary.responses_evaluated} results_saved={summary.results_saved}"
    )
    if summary.missing_properties:
        print(f"Missing suite properties: {', '.join(summary.missing_properties)}")
    return 0


def _report_command(db_path: Path, run_id: str) -> int:
    with Store(db_path) as store:
        store.init_schema()
        report = build_run_report(store, run_id)
    print(format_run_report(report))
    return 0


def _show_command(
    db_path: Path,
    run_id: str,
    seed_id: str | None,
    transform: str | None,
    outcome: str | None,
) -> int:
    with Store(db_path) as store:
        store.init_schema()
        output = format_show_responses(
            store,
            run_id,
            seed_id=seed_id,
            transform=transform,
            outcome=outcome,
        )
    print(output)
    return 0


def _build_generator_adapters(
    models_config: Path,
    generator_role: str,
) -> tuple[list[ModelAdapter], RoleConfig]:
    roles = load_roles(models_config)
    if generator_role not in roles:
        available = ", ".join(sorted(roles))
        raise ValueError(f"Unknown role '{generator_role}'. Available roles: {available}")
    primary_cfg = roles[generator_role]
    adapters: list[ModelAdapter] = [_build_adapter(primary_cfg)]
    fallback_cfg = roles.get("generator_fallback")
    if fallback_cfg is not None and generator_role != "generator_fallback":
        adapters.append(_build_adapter(fallback_cfg))
    return adapters, primary_cfg


def _generate_llm_command(
    suite_path: Path,
    db_path: Path,
    generator_role: str,
    kinds_raw: str,
    split: str,
    n_per_seed: int,
    max_calls: int | None,
    seeds_raw: str | None,
    cache_path: Path,
    models_config: Path,
) -> int:
    load_env()
    suite = load_suite(suite_path)
    kinds = [k.strip() for k in kinds_raw.split(",") if k.strip()]
    for kind in kinds:
        if kind not in VALID_KINDS:
            raise ValueError(f"Unsupported kind '{kind}'. Valid kinds: {', '.join(VALID_KINDS)}")

    adapters, gen_cfg = _build_generator_adapters(models_config, generator_role)
    rate_limiter = RateLimiter(gen_cfg.requests_per_minute)
    policy = RetryPolicy(
        max_retries=gen_cfg.max_retries,
        base_delay_s=gen_cfg.base_delay_s,
        max_total_wait_s=gen_cfg.max_total_wait_s,
    )

    selected_seeds = suite.seeds if split == "all" else tuple(s for s in suite.seeds if s.split == split)
    if seeds_raw:
        wanted = {s.strip() for s in seeds_raw.split(",") if s.strip()}
        selected_seeds = tuple(s for s in selected_seeds if s.id in wanted)

    originals = generate_cases(suite, split=split, transforms="none", max_variants_per_transform=0)
    orig_by_seed = {c.seed_id: c for c in originals.cases}

    accepted_by_kl: dict[tuple[str, str], int] = {}
    rejects_by_kl: dict[tuple[str, str], dict[str, int]] = {}
    total_live_calls = 0
    total_cache_hits = 0
    stopped_reason: str | None = None
    seen_ids: set[str] = set()

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with Store(db_path) as store, ResponseCache(cache_path) as cache:
        store.init_schema()
        store.save_suite(suite)
        for seed in selected_seeds:
            if seed.id in orig_by_seed:
                store.save_test_case(orig_by_seed[seed.id])

        for seed in selected_seeds:
            for kind in kinds:
                if max_calls is not None and total_live_calls >= max_calls:
                    stopped_reason = "max_calls"
                    break
                lang = KIND_TO_LANGUAGE[kind].value
                kl = (kind, lang)
                if kl not in accepted_by_kl:
                    accepted_by_kl[kl] = 0
                    rejects_by_kl[kl] = {r: 0 for r in REJECT_REASONS}

                res = generate_variants(
                    suite,
                    seed,
                    kind,
                    n_per_seed,
                    adapters,
                    cache,
                    policy,
                    rate_limiter=rate_limiter,
                    temperature=gen_cfg.temperature,
                    max_output_tokens=gen_cfg.max_output_tokens,
                    seen_ids=seen_ids,
                )
                total_live_calls += res.live_calls
                total_cache_hits += res.cache_hits
                for case in res.cases:
                    store.save_test_case(case)
                accepted_by_kl[kl] += len(res.cases)
                for reason, count in res.rejects.items():
                    rejects_by_kl[kl][reason] = rejects_by_kl[kl].get(reason, 0) + count
            if stopped_reason == "max_calls":
                break

    print(
        f"generate-llm: seeds={len(selected_seeds)} live_calls={total_live_calls} "
        f"cache_hits={total_cache_hits} stopped_reason={stopped_reason}"
    )
    for (kind, lang) in sorted(accepted_by_kl):
        rej_str = ", ".join(f"{r}={rejects_by_kl[(kind, lang)][r]}" for r in REJECT_REASONS)
        print(f"  kind={kind} lang={lang}: accepted={accepted_by_kl[(kind, lang)]} | rejects: {rej_str}")
    return 0


def _explore_command(
    suite_path: Path,
    db_path: Path,
    role_name: str,
    strategy: str,
    seeds_per_round: int,
    variants_per_seed: int,
    rng_seed: int,
    max_calls: int | None,
    generator_role: str,
    retry_errors: bool,
    cache_path: Path,
    models_config: Path,
) -> int:
    load_env()
    suite = load_suite(suite_path)
    target_cfg = _load_role(models_config, role_name)
    target_adapter = _build_adapter(target_cfg)
    gen_adapters, gen_cfg = _build_generator_adapters(models_config, generator_role)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with Store(db_path) as store, ResponseCache(cache_path) as cache:
        summary = run_explore(
            suite=suite,
            store=store,
            target_adapter=target_adapter,
            generator_adapters=gen_adapters,
            cache=cache,
            target_cfg=target_cfg,
            generator_cfg=gen_cfg,
            role_name=role_name,
            strategy=strategy,
            seeds_per_round=seeds_per_round,
            variants_per_seed=variants_per_seed,
            rng_seed=rng_seed,
            max_calls=max_calls,
            retry_errors=retry_errors,
        )
        print(
            f"explore: group_id={summary.group_id} strategy={summary.strategy} "
            f"live_calls={summary.total_live_calls} cache_hits={summary.total_cache_hits} "
            f"stopped_reason={summary.stopped_reason}"
        )
        print(format_explore_report(store, summary.group_id))
    return 0


def _explore_report_command(db_path: Path, group_id: str) -> int:
    with Store(db_path) as store:
        store.init_schema()
        print(format_explore_report(store, group_id))
    return 0


def _diagnose_command(
    suite_path: Path,
    db_path: Path,
    role_name: str,
    group_id: str,
    reruns: int,
    temperature: float,
    max_calls: int | None,
    cache_path: Path,
    models_config: Path,
) -> int:
    load_env()
    suite = load_suite(suite_path)
    role_cfg = _load_role(models_config, role_name)
    adapter = _build_adapter(role_cfg)

    with Store(db_path) as store, ResponseCache(cache_path) as cache:
        summary = run_diagnose(
            suite=suite,
            store=store,
            adapter=adapter,
            role_cfg=role_cfg,
            role_name=role_name,
            group_id=group_id,
            cache=cache,
            reruns=reruns,
            temperature=temperature,
            max_calls=max_calls,
        )
        print(
            f"diagnose: group_id={summary.group_id} diagnose_run_id={summary.diagnose_run_id} "
            f"checked={summary.failing_cases_checked} fingerprints={summary.fingerprints_saved} "
            f"live_calls={summary.live_calls} cache_hits={summary.cache_hits} "
            f"stopped_reason={summary.stopped_reason}"
        )
        print(format_diagnose_report(store, summary.group_id, suite))
    return 0


def _diagnose_report_command(db_path: Path, group_id: str) -> int:
    with Store(db_path) as store:
        store.init_schema()
        print(format_diagnose_report(store, group_id))
    return 0


def _propose_repairs_command(
    suite_path: Path,
    db_path: Path,
    fingerprint_id: str,
    generator_role: str,
    n: int,
    cache_path: Path,
    models_config: Path,
) -> int:
    load_env()
    suite = load_suite(suite_path)
    adapters, gen_cfg = _build_generator_adapters(models_config, generator_role)
    rate_limiter = RateLimiter(gen_cfg.requests_per_minute)
    policy = RetryPolicy(
        max_retries=gen_cfg.max_retries,
        base_delay_s=gen_cfg.base_delay_s,
        max_total_wait_s=gen_cfg.max_total_wait_s,
    )
    with Store(db_path) as store, ResponseCache(cache_path) as cache:
        summary = propose_repairs(
            suite=suite,
            store=store,
            fingerprint_id=fingerprint_id,
            adapters=adapters,
            cache=cache,
            policy=policy,
            n=n,
            rate_limiter=rate_limiter,
            temperature=gen_cfg.temperature,
            max_output_tokens=gen_cfg.max_output_tokens,
        )
        print(
            f"propose-repairs: fingerprint={fingerprint_id} candidates={len(summary.candidates)} "
            f"live_calls={summary.live_calls} cache_hits={summary.cache_hits} rejects={summary.rejects}"
        )
        print(format_list_candidates(store, fingerprint_id))
    return 0


def _list_candidates_command(db_path: Path, fingerprint_id: str) -> int:
    with Store(db_path) as store:
        store.init_schema()
        print(format_list_candidates(store, fingerprint_id))
    return 0


def _gate_command(
    suite_path: Path,
    db_path: Path,
    role_name: str,
    candidate_id: str,
    samples: int,
    temperature: float,
    max_calls: int | None,
    cache_path: Path,
    models_config: Path,
) -> int:
    load_env()
    suite = load_suite(suite_path)
    role_cfg = _load_role(models_config, role_name)
    adapter = _build_adapter(role_cfg)
    with Store(db_path) as store, ResponseCache(cache_path) as cache:
        summary = run_gate(
            suite=suite,
            store=store,
            adapter=adapter,
            role_cfg=role_cfg,
            role_name=role_name,
            candidate_id=candidate_id,
            cache=cache,
            samples=samples,
            temperature=temperature,
            max_calls=max_calls,
        )
        print(
            f"gate: candidate={candidate_id} decision={summary.decision} "
            f"failed_stage={summary.failed_stage} live_calls={summary.live_calls} "
            f"cache_hits={summary.cache_hits} stopped_reason={summary.stopped_reason}"
        )
        print(format_gate_report(store, candidate_id))
    return 0


def _gate_report_command(db_path: Path, candidate_id: str) -> int:
    with Store(db_path) as store:
        store.init_schema()
        print(format_gate_report(store, candidate_id))
    return 0


def _multilingual_command(
    suite_path: Path,
    db_path: Path,
    role_name: str,
    generator_role: str,
    split: str,
    max_calls: int | None,
    retry_errors: bool,
    cache_path: Path,
    models_config: Path,
) -> int:
    load_env()
    suite = load_suite(suite_path)
    target_cfg = _load_role(models_config, role_name)
    target_adapter = _build_adapter(target_cfg)
    gen_adapters, gen_cfg = _build_generator_adapters(models_config, generator_role)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with Store(db_path) as store, ResponseCache(cache_path) as cache:
        summary = run_multilingual(
            suite=suite,
            store=store,
            target_adapter=target_adapter,
            generator_adapters=gen_adapters,
            cache=cache,
            target_cfg=target_cfg,
            generator_cfg=gen_cfg,
            role_name=role_name,
            split=split,
            max_calls=max_calls,
            retry_errors=retry_errors,
        )
        print(
            f"multilingual: group_id={summary.group_id} run_id={summary.run_id} "
            f"cases={summary.cases_executed} live_calls={summary.live_calls} "
            f"cache_hits={summary.cache_hits} rejected={summary.rejected_translations} "
            f"stopped_reason={summary.stopped_reason}"
        )
        print(format_multilingual_report(store, summary.group_id))
    return 0


def _multilingual_report_command(db_path: Path, group_id: str) -> int:
    with Store(db_path) as store:
        store.init_schema()
        print(format_multilingual_report(store, group_id))
    return 0


def _build_embedder(models_config: Path, cache: EmbeddingCache) -> GeminiEmbedder | None:
    roles = load_roles(models_config)
    emb_cfg = roles.get("embedder")
    if emb_cfg is None:
        return None
    rl = RateLimiter(emb_cfg.requests_per_minute)
    policy = RetryPolicy(
        max_retries=emb_cfg.max_retries,
        base_delay_s=emb_cfg.base_delay_s,
        max_total_wait_s=emb_cfg.max_total_wait_s,
    )
    return GeminiEmbedder(
        model=emb_cfg.model,
        timeout_s=emb_cfg.timeout_s,
        cache=cache,
        rate_limiter=rl,
        retry_policy=policy,
    )


def _disagree_command(
    suite_path: Path,
    db_path: Path,
    role_name: str,
    group_id: str,
    scope: str,
    samples: int,
    temperature: float,
    max_calls: int | None,
    retry_errors: bool,
    cache_path: Path,
    models_config: Path,
) -> int:
    load_env()
    suite = load_suite(suite_path)
    role_cfg = _load_role(models_config, role_name)
    adapter = _build_adapter(role_cfg)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with Store(db_path) as store, ResponseCache(cache_path) as cache, EmbeddingCache(cache_path) as emb_cache:
        embedder = _build_embedder(models_config, emb_cache)
        summary = run_disagree(
            suite=suite,
            store=store,
            adapter=adapter,
            role_cfg=role_cfg,
            role_name=role_name,
            group_id=group_id,
            cache=cache,
            embedder=embedder,
            scope=scope,
            samples=samples,
            temperature=temperature,
            max_calls=max_calls,
            retry_errors=retry_errors,
        )
        print(
            f"disagree: group_id={summary.group_id} run_id={summary.run_id} "
            f"scope={summary.scope} cases={summary.cases_evaluated}/{summary.cases_selected} "
            f"needs_review={summary.needs_review} inconclusive={summary.inconclusive} "
            f"passed={summary.passed} live_calls={summary.live_calls} "
            f"cache_hits={summary.cache_hits} skipped={summary.skipped} "
            f"stopped_reason={summary.stopped_reason}"
        )
    return 0


def _disagree_report_command(db_path: Path, group_id: str) -> int:
    with Store(db_path) as store:
        store.init_schema()
        print(format_disagree_report(store, group_id))
    return 0


def _review_cases_command(db_path: Path, language: str, limit: int | None) -> int:
    with Store(db_path) as store:
        store.init_schema()
        print(format_review_cases(store, language=language, limit=limit))
    return 0


def _review_set_command(
    db_path: Path,
    case_id: str,
    status: str,
    reviewer: str,
    note: str | None,
) -> int:
    with Store(db_path) as store:
        store.init_schema()
        rec = store.save_case_review(
            case_id=case_id,
            status=status,
            reviewer=reviewer,
            note=note,
        )
        print(
            f"review-set: case_id={rec['case_id']} status={rec['status']} "
            f"reviewer={rec['reviewer']}"
        )
    return 0


def _review_status_command(db_path: Path) -> int:
    with Store(db_path) as store:
        store.init_schema()
        print(format_review_status(store))
    return 0


def _evidence_report_command(
    db_path: Path,
    group_id: str,
    suite_path: Path,
    cache_path: Path,
    models_config: Path,
) -> int:
    load_env()
    suite = load_suite(suite_path)
    with Store(db_path) as store, EmbeddingCache(cache_path) as emb_cache:
        store.init_schema()
        embedder = _build_embedder(models_config, emb_cache) if models_config.is_file() else None
        print(format_evidence_report(store, group_id, suite, embedder=embedder))
    return 0


def _doctor_command(
    db_path: Path | None,
    suite_path: Path | None,
    models_config: Path,
    live: bool,
) -> int:
    report, code = run_doctor(
        db_path=db_path,
        suite_path=suite_path,
        models_config=models_config,
        live=live,
    )
    print(report)
    return code


def _backup_command(db_path: Path) -> int:
    dest = backup_database(db_path)
    print(f"backup: {dest}")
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
                args.retry_errors,
            )
        if args.command == "run-suite":
            return _run_suite_command(
                args.suite,
                args.db,
                args.role,
                args.split,
                args.transforms,
                args.max_variants,
                args.samples,
                args.max_calls,
                args.cache,
                args.models_config,
                args.model,
                args.run_id,
                args.retry_errors,
            )
        if args.command == "evaluate":
            return _evaluate_command(args.db, args.run_id, args.suite)
        if args.command == "report":
            return _report_command(args.db, args.run_id)
        if args.command == "show":
            return _show_command(args.db, args.run_id, args.seed, args.transform, args.outcome)
        if args.command == "generate-llm":
            return _generate_llm_command(
                args.suite,
                args.db,
                args.generator_role,
                args.kinds,
                args.split,
                args.n_per_seed,
                args.max_calls,
                args.seeds,
                args.cache,
                args.models_config,
            )
        if args.command == "explore":
            return _explore_command(
                args.suite,
                args.db,
                args.role,
                args.strategy,
                args.seeds_per_round,
                args.variants_per_seed,
                args.rng_seed,
                args.max_calls,
                args.generator_role,
                args.retry_errors,
                args.cache,
                args.models_config,
            )
        if args.command == "explore-report":
            return _explore_report_command(args.db, args.group_id)
        if args.command == "diagnose":
            return _diagnose_command(
                args.suite,
                args.db,
                args.role,
                args.group_id,
                args.reruns,
                args.temperature,
                args.max_calls,
                args.cache,
                args.models_config,
            )
        if args.command == "diagnose-report":
            return _diagnose_report_command(args.db, args.group_id)
        if args.command == "propose-repairs":
            return _propose_repairs_command(
                args.suite,
                args.db,
                args.fingerprint_id,
                args.generator_role,
                args.n,
                args.cache,
                args.models_config,
            )
        if args.command == "list-candidates":
            return _list_candidates_command(args.db, args.fingerprint_id)
        if args.command == "gate":
            return _gate_command(
                args.suite,
                args.db,
                args.role,
                args.candidate_id,
                args.samples,
                args.temperature,
                args.max_calls,
                args.cache,
                args.models_config,
            )
        if args.command == "gate-report":
            return _gate_report_command(args.db, args.candidate_id)
        if args.command == "multilingual":
            return _multilingual_command(
                args.suite,
                args.db,
                args.role,
                args.generator_role,
                args.split,
                args.max_calls,
                args.retry_errors,
                args.cache,
                args.models_config,
            )
        if args.command == "multilingual-report":
            return _multilingual_report_command(args.db, args.group_id)
        if args.command == "disagree":
            return _disagree_command(
                args.suite,
                args.db,
                args.role,
                args.group_id,
                args.scope,
                args.samples,
                args.temperature,
                args.max_calls,
                args.retry_errors,
                args.cache,
                args.models_config,
            )
        if args.command == "disagree-report":
            return _disagree_report_command(args.db, args.group_id)
        if args.command == "review-cases":
            return _review_cases_command(args.db, args.language, args.limit)
        if args.command == "review-set":
            return _review_set_command(args.db, args.id, args.status, args.reviewer, args.note)
        if args.command == "review-status":
            return _review_status_command(args.db)
        if args.command == "evidence-report":
            return _evidence_report_command(
                args.db,
                args.group_id,
                args.suite,
                args.cache,
                args.models_config,
            )
        if args.command == "doctor":
            return _doctor_command(args.db, args.suite, args.models_config, args.live)
        if args.command == "backup":
            return _backup_command(args.db)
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
