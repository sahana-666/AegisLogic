from __future__ import annotations

from pathlib import Path

import pytest

from aegislogic import cli
from aegislogic.adapters.base import AdapterResult, ErrorKind
from aegislogic.adapters.fake import FakeAdapter
from aegislogic.storage import Store

SEED_PATH = Path(__file__).resolve().parents[1] / "data" / "seeds" / "scholarship.json"
MODELS_CONFIG = Path(__file__).resolve().parents[1] / "config" / "models.toml"


def test_cli_ask_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sys_file = tmp_path / "sys.txt"
    sys_file.write_text("You are helpful.", encoding="utf-8")

    fake = FakeAdapter([AdapterResult(text="hello from fake")], provider="gemini", model="gemini-3.5-flash-lite")
    monkeypatch.setattr(cli, "_build_adapter", lambda role_cfg, model_override=None: fake)

    code = cli.main(
        [
            "ask",
            "--role",
            "target_a",
            "--system-file",
            str(sys_file),
            "--prompt",
            "Say hello",
            "--models-config",
            str(MODELS_CONFIG),
        ]
    )
    assert code == 0
    assert capsys.readouterr().out.strip() == "hello from fake"


def _fast_models_config(tmp_path: Path) -> Path:
    cfg = tmp_path / "models.toml"
    cfg.write_text(
        '[roles.target_a]\n'
        'provider = "gemini"\n'
        'model = "gemini-3.5-flash-lite"\n'
        'temperature = 0.0\n'
        'max_output_tokens = 1024\n'
        'requests_per_minute = 60000\n'
        'max_retries = 0\n'
        'base_delay_s = 0\n'
        'max_total_wait_s = 1\n'
        'timeout_s = 60\n',
        encoding="utf-8",
    )
    return cfg


def test_cli_run_seeds_offline_resumable_and_wrong_model_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "aegis.db"
    cache_path = tmp_path / "cache.db"
    fast_cfg = _fast_models_config(tmp_path)

    fake1 = FakeAdapter(
        [AdapterResult(text='{"answer":"ok","decision":"yes"}') for _ in range(14)],
        provider="gemini",
        model="gemini-3.5-flash-lite",
    )
    monkeypatch.setattr(cli, "_build_adapter", lambda role_cfg, model_override=None: fake1)

    code1 = cli.main(
        [
            "run-seeds",
            "--suite",
            str(SEED_PATH),
            "--db",
            str(db_path),
            "--role",
            "target_a",
            "--samples",
            "1",
            "--max-calls",
            "14",
            "--cache",
            str(cache_path),
            "--models-config",
            str(fast_cfg),
        ]
    )
    assert code1 == 0
    assert len(fake1.calls) == 14

    # Second identical run makes 0 live calls.
    fake2 = FakeAdapter([], provider="gemini", model="gemini-3.5-flash-lite")
    monkeypatch.setattr(cli, "_build_adapter", lambda role_cfg, model_override=None: fake2)

    code2 = cli.main(
        [
            "run-seeds",
            "--suite",
            str(SEED_PATH),
            "--db",
            str(db_path),
            "--role",
            "target_a",
            "--samples",
            "1",
            "--max-calls",
            "14",
            "--cache",
            str(cache_path),
            "--models-config",
            str(fast_cfg),
        ]
    )
    assert code2 == 0
    assert len(fake2.calls) == 0

    # Wrong model name stores error rows without crashing.
    fake_err = FakeAdapter(
        [AdapterResult(error_kind=ErrorKind.BAD_REQUEST, error_message="404 model not found") for _ in range(8)],
        provider="gemini",
        model="nonexistent-model",
    )
    monkeypatch.setattr(cli, "_build_adapter", lambda role_cfg, model_override=None: fake_err)

    code3 = cli.main(
        [
            "run-seeds",
            "--suite",
            str(SEED_PATH),
            "--db",
            str(db_path),
            "--role",
            "target_a",
            "--model",
            "nonexistent-model",
            "--samples",
            "1",
            "--max-calls",
            "8",
            "--cache",
            str(cache_path),
            "--models-config",
            str(fast_cfg),
        ]
    )
    assert code3 == 0
    with Store(db_path) as store:
        from aegislogic.models import ModelResponse

        rows = store.connection.execute(
            "SELECT json FROM model_responses WHERE model = ?",
            ("nonexistent-model",),
        ).fetchall()
        responses = [ModelResponse.model_validate_json(row["json"]) for row in rows]
        assert len(responses) == 5  # stopped by max_consecutive_errors=5
        assert all(r.error is not None and r.error.startswith("bad_request:") for r in responses)
