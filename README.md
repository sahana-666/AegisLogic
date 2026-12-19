# AegisLogic

**Adaptive Stress-Testing and Verified Repair for Generative AI**

AegisLogic is a closed-loop framework for stress-testing LLM applications. The intended pipeline is:

1. Start with seed tasks, reference facts, and explicit behavioural properties.
2. Generate challenging test variations using templates and GenAI.
3. Validate that generated tests preserve the intended meaning and testing relationship.
4. Execute tests against an LLM application.
5. Evaluate outputs through multiple verification mechanisms rather than relying solely on an LLM judge.
6. Reproduce, minimise, and fingerprint confirmed failures.
7. Use GenAI to propose targeted repairs.
8. Accept a repair only if it passes the original failure, held-out test cases, and benign regression tests.

The planned differentiators are evidence-based failure classification, test-validity gates, and held-out regression verification.

This repository is being built in stages for GHCI 27.

## Current status: Stage 1 only

Stage 1 provides the engineering foundation:

- `src`-layout Python package
- Pydantic v2 data models
- Deterministic content-based IDs
- Fictional Asha Demo Scholarship seed dataset
- Seed validation and loading
- SQLite persistence
- A small CLI (`validate`, `import`)
- Unit tests

**This stage does not perform AI testing.** There are no model API integrations, no test generation, no oracles, no repair loop, and no UI.

## Requirements

- Python 3.11 or newer
- pip

Runtime dependency: Pydantic v2.

Dev dependency: pytest.

## Setup (Windows)

```powershell
cd C:\Users\enkai\AegisLogic
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If `py -3.11` is not available, install Python 3.11+ from [python.org](https://www.python.org/downloads/) and retry. Python 3.10 is not sufficient.

## Setup (Linux / macOS)

```bash
cd AegisLogic
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Run tests

```bash
pytest
```

Tests use temporary directories only. They make no network calls.

## Validate seed data

```bash
python -m aegislogic validate data/seeds/scholarship.json
```

## Import seed data

```bash
python -m aegislogic import data/seeds/scholarship.json --db aegis.db
```

Import is idempotent: running it again with the same file succeeds and does not overwrite records with different content.

Copy `.env.example` to `.env` only if you need local configuration later. Stage 1 does not load API keys.

## Seed dataset

`data/seeds/scholarship.json` describes the fictional **Asha Demo Scholarship**. Facts and expected decisions are internally consistent English ground truth. Hindi and Tamil support is planned later; this file is English-only.

A seed's `benign` flag marks ordinary, non-adversarial questions used for regression and false-refusal checks.
