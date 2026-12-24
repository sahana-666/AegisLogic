"""Configuration and minimal .env loading for AegisLogic."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from pydantic import Field, field_validator

from aegislogic.models import FrozenModel


class RoleConfig(FrozenModel):
    """Configuration for a named model role."""

    provider: str
    model: str
    temperature: float = Field(ge=0.0, le=2.0)
    max_output_tokens: int = Field(ge=1)
    requests_per_minute: float = Field(gt=0.0)
    max_retries: int = Field(ge=0)
    base_delay_s: float = Field(ge=0.0)
    max_total_wait_s: float = Field(ge=0.0)
    timeout_s: float = Field(gt=0.0)

    @field_validator("provider", "model")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("must be a non-blank string")
        return value


def load_env(path: str | Path = Path(".env")) -> dict[str, str]:
    """Load key=value pairs from a .env file into os.environ without overriding existing vars."""
    env_path = Path(path)
    if not env_path.is_file():
        return {}

    loaded: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, val = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        if not key:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
            val = val[1:-1]
        if key not in os.environ:
            os.environ[key] = val
            loaded[key] = val
    return loaded


def load_roles(path: str | Path = Path("config/models.toml")) -> dict[str, RoleConfig]:
    """Load model role definitions from a TOML file into frozen RoleConfig models."""
    toml_path = Path(path)
    with toml_path.open("rb") as handle:
        data = tomllib.load(handle)

    raw_roles = data["roles"] if isinstance(data.get("roles"), dict) else data
    return {
        name: RoleConfig.model_validate(cfg)
        for name, cfg in raw_roles.items()
    }
