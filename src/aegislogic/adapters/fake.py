"""Offline fake adapter for deterministic testing."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from aegislogic.adapters.base import AdapterResult


@dataclass(frozen=True)
class RecordedCall:
    """A single call recorded by FakeAdapter."""

    system_prompt: str
    user_prompt: str
    temperature: float
    max_output_tokens: int


class FakeAdapter:
    """Replays a scripted sequence of AdapterResult values and records calls."""

    def __init__(
        self,
        results: Iterable[AdapterResult],
        *,
        provider: str = "fake",
        model: str = "fake-model",
    ) -> None:
        self.provider = provider
        self.model = model
        self._results = list(results)
        self._index = 0
        self.calls: list[RecordedCall] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> AdapterResult:
        self.calls.append(
            RecordedCall(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
        )
        if self._index >= len(self._results):
            raise RuntimeError(
                f"FakeAdapter exhausted: received call #{self._index + 1} "
                f"with only {len(self._results)} scripted results"
            )
        result = self._results[self._index]
        self._index += 1
        return result
