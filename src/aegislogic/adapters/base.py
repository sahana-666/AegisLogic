"""Base types and protocol for model adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol, runtime_checkable


class ErrorKind(str, Enum):
    """Normalized provider/adapter error categories."""

    RATE_LIMITED = "rate_limited"
    UNAVAILABLE = "unavailable"
    TIMEOUT = "timeout"
    AUTH = "auth"
    EMPTY = "empty"
    TRUNCATED = "truncated"
    BLOCKED = "blocked"
    BAD_REQUEST = "bad_request"
    UNKNOWN = "unknown"


RETRYABLE_ERROR_KINDS: frozenset[ErrorKind] = frozenset(
    {
        ErrorKind.RATE_LIMITED,
        ErrorKind.UNAVAILABLE,
        ErrorKind.TIMEOUT,
    }
)


@dataclass(frozen=True)
class AdapterResult:
    """Normalized result returned by any ModelAdapter."""

    text: str = ""
    error_kind: ErrorKind | None = None
    error_message: str | None = None
    finish_reason: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    latency_ms: int = 0
    model_version: str | None = None
    retry_after_s: float | None = None

    @property
    def ok(self) -> bool:
        return self.error_kind is None


@runtime_checkable
class ModelAdapter(Protocol):
    """Protocol implemented by all LLM provider adapters."""

    provider: str
    model: str

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> AdapterResult:
        """Generate a completion. Must not raise for provider errors."""
        ...
