"""Model adapter interfaces and implementations."""

from aegislogic.adapters.base import (
    RETRYABLE_ERROR_KINDS,
    AdapterResult,
    ErrorKind,
    ModelAdapter,
)
from aegislogic.adapters.fake import FakeAdapter, RecordedCall

__all__ = [
    "AdapterResult",
    "ErrorKind",
    "FakeAdapter",
    "ModelAdapter",
    "RETRYABLE_ERROR_KINDS",
    "RecordedCall",
]
