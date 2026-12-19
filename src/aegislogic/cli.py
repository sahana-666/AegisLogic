"""Stage 1 command-line interface: validate and import seed suites."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from aegislogic.seeds import SeedValidationError, load_suite
from aegislogic.storage import Store, StoreError

LOGGER = logging.getLogger("aegislogic")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aegislogic",
        description="AegisLogic Stage 1: seed validation and SQLite import.",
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


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    try:
        if args.command == "validate":
            return _validate_command(args.path)
        if args.command == "import":
            return _import_command(args.path, args.db)
        parser.error(f"Unknown command {args.command}")
    except SeedValidationError as exc:
        LOGGER.error("%s", exc)
        return 1
    except StoreError as exc:
        LOGGER.error("%s", exc)
        return 1
    except OSError as exc:
        LOGGER.error("File error: %s", exc)
        return 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
