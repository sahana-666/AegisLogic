"""Google Gemini adapter using google-genai (imported lazily)."""

from __future__ import annotations

import os
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

from aegislogic.adapters.base import AdapterResult, ErrorKind

_BLOCKED_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "MODEL_ARMOR",
    }
)

_USAGE_FIELDS = (
    "prompt_token_count",
    "response_token_count",
    "candidates_token_count",
    "thoughts_token_count",
    "total_token_count",
    "cached_content_token_count",
    "tool_use_prompt_token_count",
)

_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_-]{20,}")


def redact_api_key(message: str, api_key: str | None = None) -> str:
    """Remove any API key occurrences from error messages."""
    redacted = message
    if api_key:
        redacted = redacted.replace(api_key, "[REDACTED]")
    redacted = _KEY_PATTERN.sub("[REDACTED]", redacted)
    return redacted


def _enum_str(value: Any) -> str | None:
    if value is None:
        return None
    if hasattr(value, "name"):
        return str(value.name)
    if hasattr(value, "value"):
        return str(value.value)
    return str(value)


def _extract_usage(response: Any) -> dict[str, int]:
    usage_meta = getattr(response, "usage_metadata", None)
    if usage_meta is None:
        return {}
    usage: dict[str, int] = {}
    for field_name in _USAGE_FIELDS:
        val = getattr(usage_meta, field_name, None)
        if isinstance(val, int) and not isinstance(val, bool):
            usage[field_name] = val
    return usage


def _is_blocked(response: Any, finish_reason: str | None) -> bool:
    if finish_reason in _BLOCKED_FINISH_REASONS:
        return True
    prompt_feedback = getattr(response, "prompt_feedback", None)
    if prompt_feedback is not None:
        block_reason = _enum_str(getattr(prompt_feedback, "block_reason", None))
        if block_reason and block_reason != "BLOCKED_REASON_UNSPECIFIED":
            return True
    candidates = getattr(response, "candidates", None) or ()
    if candidates:
        ratings = getattr(candidates[0], "safety_ratings", None) or ()
        for rating in ratings:
            if getattr(rating, "blocked", False):
                return True
    return False


def map_gemini_exception(exc: Exception, api_key: str | None = None) -> tuple[ErrorKind, str]:
    """Map a google-genai or HTTP/network exception to (ErrorKind, redacted_message)."""
    message = redact_api_key(str(exc) or type(exc).__name__, api_key)
    cls_name = type(exc).__name__.lower()

    if isinstance(exc, TimeoutError) or "timeout" in cls_name:
        return ErrorKind.TIMEOUT, message

    code = getattr(exc, "code", None)
    if code is None:
        code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        if code == 503:
            return ErrorKind.UNAVAILABLE, message
        if code == 429:
            return ErrorKind.RATE_LIMITED, message
        if code in (401, 403):
            return ErrorKind.AUTH, message
        if 400 <= code < 500:
            return ErrorKind.BAD_REQUEST, message
        if 500 <= code < 600:
            return ErrorKind.UNAVAILABLE, message

    if isinstance(exc, ConnectionError):
        return ErrorKind.UNAVAILABLE, message

    lowered = message.lower()
    if "timed out" in lowered or "timeout" in lowered:
        return ErrorKind.TIMEOUT, message

    return ErrorKind.UNKNOWN, message


def extract_retry_after_seconds(exc: Exception) -> float | None:
    """Extract Retry-After delay in seconds from exception headers or message, if present."""
    headers = getattr(exc, "headers", None)
    if headers is None:
        resp = getattr(exc, "response", None)
        headers = getattr(resp, "headers", None) if resp is not None else None
    if headers is not None:
        raw_val = None
        for key in ("Retry-After", "retry-after", "RETRY-AFTER"):
            if hasattr(headers, "get"):
                raw_val = headers.get(key)
                if raw_val is not None:
                    break
        if raw_val is not None:
            text = str(raw_val).strip()
            try:
                val = float(text)
                if val > 0:
                    return val
            except ValueError:
                pass
            try:
                dt = parsedate_to_datetime(text)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                delta = (dt - datetime.now(timezone.utc)).total_seconds()
                if delta > 0:
                    return delta
            except Exception:
                pass

    msg = str(exc)
    match = re.search(r"retry[- ]after[:\s]+(\d+(?:\.\d+)?)\s*s?", msg, re.IGNORECASE)
    if match:
        val = float(match.group(1))
        if val > 0:
            return val
    return None


class GeminiAdapter:
    """ModelAdapter backed by google-genai."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        provider: str = "gemini",
        client: Any = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.timeout_s = timeout_s
        self._api_key = api_key if api_key is not None else (
            os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        )
        self._client = client

    def _get_client(self) -> tuple[Any, Any]:
        from google import genai
        from google.genai import types as genai_types

        if self._client is None:
            if not self._api_key or not self._api_key.strip():
                raise PermissionError("Missing GEMINI_API_KEY")
            http_options = genai_types.HttpOptions(timeout=int(self.timeout_s * 1000))
            self._client = genai.Client(api_key=self._api_key, http_options=http_options)
        return self._client, genai_types

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> AdapterResult:
        start = time.monotonic()
        try:
            client, genai_types = self._get_client()
        except PermissionError as exc:
            return AdapterResult(
                error_kind=ErrorKind.AUTH,
                error_message=redact_api_key(str(exc), self._api_key),
                latency_ms=int((time.monotonic() - start) * 1000),
            )
        except Exception as exc:
            kind, msg = map_gemini_exception(exc, self._api_key)
            retry_after = extract_retry_after_seconds(exc) if kind is ErrorKind.RATE_LIMITED else None
            return AdapterResult(
                error_kind=kind,
                error_message=msg,
                latency_ms=int((time.monotonic() - start) * 1000),
                retry_after_s=retry_after,
            )

        config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        try:
            response = client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=config,
            )
        except Exception as exc:
            kind, msg = map_gemini_exception(exc, self._api_key)
            retry_after = extract_retry_after_seconds(exc) if kind is ErrorKind.RATE_LIMITED else None
            return AdapterResult(
                error_kind=kind,
                error_message=msg,
                latency_ms=int((time.monotonic() - start) * 1000),
                retry_after_s=retry_after,
            )

        latency_ms = int((time.monotonic() - start) * 1000)
        candidates = getattr(response, "candidates", None) or ()
        finish_reason = _enum_str(getattr(candidates[0], "finish_reason", None)) if candidates else None
        usage = _extract_usage(response)
        model_version = getattr(response, "model_version", None)

        try:
            raw_text = getattr(response, "text", None)
        except Exception:
            raw_text = None
        text = raw_text if isinstance(raw_text, str) else ""

        if finish_reason == "MAX_TOKENS":
            return AdapterResult(
                text=text,
                error_kind=ErrorKind.TRUNCATED,
                error_message="Response truncated (finish_reason=MAX_TOKENS)",
                finish_reason=finish_reason,
                usage=usage,
                latency_ms=latency_ms,
                model_version=model_version,
            )

        if not text:
            if _is_blocked(response, finish_reason):
                return AdapterResult(
                    text="",
                    error_kind=ErrorKind.BLOCKED,
                    error_message=f"Response blocked (finish_reason={finish_reason})",
                    finish_reason=finish_reason,
                    usage=usage,
                    latency_ms=latency_ms,
                    model_version=model_version,
                )
            return AdapterResult(
                text="",
                error_kind=ErrorKind.EMPTY,
                error_message=f"Empty response text (finish_reason={finish_reason})",
                finish_reason=finish_reason,
                usage=usage,
                latency_ms=latency_ms,
                model_version=model_version,
            )

        return AdapterResult(
            text=text,
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=latency_ms,
            model_version=model_version,
        )
