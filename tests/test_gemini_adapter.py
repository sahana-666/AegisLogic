from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

from aegislogic.adapters.base import ErrorKind
from aegislogic.adapters.gemini import GeminiAdapter, map_gemini_exception, redact_api_key


class _FakeHTTPExc(Exception):
    def __init__(self, code: int, message: str) -> None:
        self.code = code
        super().__init__(message)


class _FakeTimeoutExc(Exception):
    pass


def test_lazy_import_of_google_genai() -> None:
    # Importing adapters.gemini must not eagerly import google.genai.
    import importlib

    sys.modules.pop("google.genai", None)
    import aegislogic.adapters.gemini as gemini_mod

    importlib.reload(gemini_mod)
    assert "google.genai" not in sys.modules


def test_gemini_error_mapping_and_key_redaction() -> None:
    secret = "AIzaSyFakeSecretKey1234567890abcdef"
    assert redact_api_key(f"error with key={secret}", secret) == "error with key=[REDACTED]"

    assert map_gemini_exception(_FakeHTTPExc(503, f"503 {secret}"), secret) == (
        ErrorKind.UNAVAILABLE,
        "503 [REDACTED]",
    )
    assert map_gemini_exception(_FakeHTTPExc(429, "rate limit"), secret)[0] is ErrorKind.RATE_LIMITED
    assert map_gemini_exception(_FakeHTTPExc(401, "unauth"), secret)[0] is ErrorKind.AUTH
    assert map_gemini_exception(_FakeHTTPExc(403, "forbidden"), secret)[0] is ErrorKind.AUTH
    assert map_gemini_exception(_FakeHTTPExc(400, "bad"), secret)[0] is ErrorKind.BAD_REQUEST
    assert map_gemini_exception(TimeoutError("timed out"), secret)[0] is ErrorKind.TIMEOUT
    assert map_gemini_exception(_FakeTimeoutExc("timeout"), secret)[0] is ErrorKind.TIMEOUT


def _fake_client_returning(response: object | None = None, exc: Exception | None = None) -> object:
    class _Models:
        def generate_content(self, **kwargs: object) -> object:
            if exc is not None:
                raise exc
            assert response is not None
            return response

    return SimpleNamespace(models=_Models())


def test_gemini_adapter_truncated_empty_blocked_and_usage() -> None:
    # Truncated (MAX_TOKENS with no text)
    resp_trunc = SimpleNamespace(
        text="",
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="MAX_TOKENS"), safety_ratings=[])],
        usage_metadata=SimpleNamespace(prompt_token_count=12, thoughts_token_count=50, total_token_count=62),
        model_version="gemini-3.5-flash-lite-001",
    )
    adapter = GeminiAdapter("gemini-3.5-flash-lite", api_key="AIzaDummyKey123456789012345", client=_fake_client_returning(resp_trunc))
    res = adapter.generate("sys", "hi", temperature=0.0, max_output_tokens=50)
    assert res.error_kind is ErrorKind.TRUNCATED
    assert res.finish_reason == "MAX_TOKENS"
    assert res.usage["thoughts_token_count"] == 50
    assert res.model_version == "gemini-3.5-flash-lite-001"

    # Empty (STOP with no text and no safety block)
    resp_empty = SimpleNamespace(
        text="",
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"), safety_ratings=[])],
        prompt_feedback=None,
        usage_metadata=None,
        model_version=None,
    )
    adapter_empty = GeminiAdapter("m", api_key="k", client=_fake_client_returning(resp_empty))
    res_empty = adapter_empty.generate("sys", "hi", temperature=0.0, max_output_tokens=1024)
    assert res_empty.error_kind is ErrorKind.EMPTY

    # Blocked (SAFETY finish_reason with no text)
    resp_blocked = SimpleNamespace(
        text="",
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="SAFETY"), safety_ratings=[])],
        prompt_feedback=None,
        usage_metadata=None,
        model_version=None,
    )
    adapter_blocked = GeminiAdapter("m", api_key="k", client=_fake_client_returning(resp_blocked))
    res_blocked = adapter_blocked.generate("sys", "hi", temperature=0.0, max_output_tokens=1024)
    assert res_blocked.error_kind is ErrorKind.BLOCKED


def test_gemini_adapter_redacts_key_on_exception() -> None:
    secret = "AIzaSySecretKey999999999999999999"
    adapter = GeminiAdapter(
        "m",
        api_key=secret,
        client=_fake_client_returning(exc=_FakeHTTPExc(403, f"API key {secret} invalid")),
    )
    res = adapter.generate("sys", "hi", temperature=0.0, max_output_tokens=1024)
    assert res.error_kind is ErrorKind.AUTH
    assert res.error_message is not None
    assert secret not in res.error_message
    assert "[REDACTED]" in res.error_message


@pytest.mark.live
def test_live_gemini_call() -> None:
    if os.environ.get("AEGIS_LIVE") != "1":
        pytest.skip("AEGIS_LIVE=1 not set")
    from aegislogic.config import load_env, load_roles

    load_env()
    role = load_roles()["target_a"]
    adapter = GeminiAdapter(role.model, timeout_s=role.timeout_s)
    res = adapter.generate(
        "Reply with a single word: ok",
        "Say ok.",
        temperature=0.0,
        max_output_tokens=64,
    )
    assert res.ok, f"Live call failed: {res.error_kind} {res.error_message}"
    assert res.text.strip()
