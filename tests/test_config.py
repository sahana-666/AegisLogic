from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from aegislogic.config import load_env, load_roles


def test_load_env_parsing_and_no_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXISTING_KEY", "keep-me")
    monkeypatch.delenv("PLAIN_KEY", raising=False)
    monkeypatch.delenv("DOUBLE_QUOTED", raising=False)
    monkeypatch.delenv("SINGLE_QUOTED", raising=False)
    monkeypatch.delenv("EXPORTED_KEY", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# comment line",
                "   ",
                "EXISTING_KEY=should-not-override",
                "PLAIN_KEY=plain_val",
                'DOUBLE_QUOTED="hello world"',
                "SINGLE_QUOTED='single val'",
                "export EXPORTED_KEY=exported_val",
            ]
        ),
        encoding="utf-8",
    )

    loaded = load_env(env_file)
    assert "EXISTING_KEY" not in loaded
    assert loaded == {
        "PLAIN_KEY": "plain_val",
        "DOUBLE_QUOTED": "hello world",
        "SINGLE_QUOTED": "single val",
        "EXPORTED_KEY": "exported_val",
    }
    import os

    assert os.environ["EXISTING_KEY"] == "keep-me"
    assert os.environ["PLAIN_KEY"] == "plain_val"
    assert os.environ["DOUBLE_QUOTED"] == "hello world"
    assert os.environ["SINGLE_QUOTED"] == "single val"
    assert os.environ["EXPORTED_KEY"] == "exported_val"


def test_load_env_missing_file_returns_empty(tmp_path: Path) -> None:
    assert load_env(tmp_path / "missing.env") == {}


def test_load_roles_from_project_config() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "models.toml"
    roles = load_roles(config_path)
    assert set(roles) == {"target_a", "target_b", "generator", "generator_fallback", "embedder"}
    assert roles["target_a"].provider == "gemini"
    assert roles["target_a"].model == "gemini-3.5-flash-lite"
    assert roles["target_b"].model == "gemma-4-26b-a4b-it"
    assert roles["generator"].model == "gemini-4-hydrogen"
    assert roles["generator_fallback"].provider == "gemini"
    assert roles["generator_fallback"].model == "gemma-4-26b-a4b-it"
    assert roles["embedder"].provider == "gemini"
    assert roles["embedder"].model == "gemini-embedding-001"
    for name, role in roles.items():
        assert role.base_delay_s == 4
        assert role.timeout_s == 60
        if name in {"generator", "generator_fallback"}:
            assert role.requests_per_minute == 4
            assert role.temperature == 0.7
            assert role.max_output_tokens == 2048
            assert role.max_retries == 5
            assert role.max_total_wait_s == 120
        elif name == "embedder":
            assert role.requests_per_minute == 20
            assert role.temperature == 0.0
            assert role.max_output_tokens == 1024
            assert role.max_retries == 5
            assert role.max_total_wait_s == 120
        elif name == "target_b":
            assert role.requests_per_minute == 10
            assert role.temperature == 0.0
            assert role.max_output_tokens == 2048
            assert role.max_retries == 8
            assert role.max_total_wait_s == 300
        else:
            assert role.requests_per_minute == 10
            assert role.temperature == 0.0
            assert role.max_output_tokens == 1024
            assert role.max_retries == 5
            assert role.max_total_wait_s == 120
        with pytest.raises(ValidationError):
            role.temperature = 0.5  # type: ignore[misc]
