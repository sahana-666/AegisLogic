"""AegisLogic Stage 1: data models, seed loading, and SQLite persistence."""

from aegislogic.ids import (
    make_oracle_result_id,
    make_response_id,
    make_test_case_id,
    stable_id,
)
from aegislogic.models import (
    Decision,
    EvidenceTier,
    Language,
    ModelResponse,
    OracleResult,
    Outcome,
    Property,
    PropertyKind,
    ReferenceFact,
    Relation,
    Run,
    SeedSuite,
    SeedTask,
    TestCase,
    TransformKind,
)
from aegislogic.seeds import SeedValidationError, load_suite
from aegislogic.storage import RecordConflictError, Store, StoreError

__version__ = "0.1.0"

__all__ = [
    "Decision",
    "EvidenceTier",
    "Language",
    "ModelResponse",
    "OracleResult",
    "Outcome",
    "Property",
    "PropertyKind",
    "RecordConflictError",
    "ReferenceFact",
    "Relation",
    "Run",
    "SeedSuite",
    "SeedTask",
    "SeedValidationError",
    "Store",
    "StoreError",
    "TestCase",
    "TransformKind",
    "load_suite",
    "make_oracle_result_id",
    "make_response_id",
    "make_test_case_id",
    "stable_id",
]
