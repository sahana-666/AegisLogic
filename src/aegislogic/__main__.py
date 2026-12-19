"""Allow `python -m aegislogic` to run the Stage 1 CLI."""

from aegislogic.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
