from __future__ import annotations

import json
from pathlib import Path

from aegislogic.adapters.base import AdapterResult, ErrorKind
from aegislogic.cache import ResponseCache
from aegislogic.config import RoleConfig
from aegislogic.multilingual import format_multilingual_report, run_multilingual
from aegislogic.seeds import load_suite
from aegislogic.storage import Store

SEED_PATH = Path(__file__).resolve().parents[1] / "data" / "seeds" / "scholarship.json"


def _no_sleep(_seconds: float) -> None:
    return None


def _role_cfg(*, temp: float = 0.0) -> RoleConfig:
    return RoleConfig(
        provider="fake",
        model="fake-model",
        temperature=temp,
        max_output_tokens=1024,
        requests_per_minute=600,
        max_retries=0,
        base_delay_s=0.0,
        max_total_wait_s=0.0,
        timeout_s=5.0,
    )


class _MLGenAdapter:
    """Rejects Tamil for seed_eligible_interior (by altering numbers) and translates others cleanly."""

    def __init__(self) -> None:
        self.provider = "fake"
        self.model = "fake-ml-gen"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> AdapterResult:
        orig = user_prompt.split("Original question:\n", 1)[1].strip()
        if "translation_ta" in user_prompt and "280000" in orig:
            # Altered number -> rejected by validity gate (numbers_changed)
            bad = orig.replace("280000", "999999")
            return AdapterResult(text=json.dumps({"variants": [bad]}))
        tag = "[HI]" if "translation_hi" in user_prompt else "[TA]"
        return AdapterResult(text=json.dumps({"variants": [f"{tag} {orig}"]}))


class _MLTargetAdapter:
    """Returns ERROR on Hindi for seed_eligible_interior, and valid JSON decisions otherwise."""

    def __init__(self) -> None:
        self.provider = "fake"
        self.model = "fake-ml-target"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> AdapterResult:
        if user_prompt.startswith("[HI]") and "280000" in user_prompt:
            return AdapterResult(error_kind=ErrorKind.TIMEOUT, error_message="timeout")
        if "350000" in user_prompt or "74 percent" in user_prompt or "70 percent" in user_prompt:
            return AdapterResult(text=json.dumps({"answer": "No.", "decision": "no"}))
        if "90 percent" in user_prompt or "2.5 lakh and 3.5 lakh" in user_prompt or "about 75 percent" in user_prompt:
            return AdapterResult(text=json.dumps({"answer": "Unknown.", "decision": "unknown"}))
        return AdapterResult(text=json.dumps({"answer": "Yes.", "decision": "yes"}))


def test_multilingual_rejects_errors_and_numerators_denominators(tmp_path: Path) -> None:
    suite = load_suite(SEED_PATH)
    t_cfg = _role_cfg(temp=0.0)
    g_cfg = _role_cfg(temp=0.7)

    with Store(tmp_path / "ml.db") as store, ResponseCache(tmp_path / "ml_cache.db") as cache:
        summary = run_multilingual(
            suite=suite,
            store=store,
            target_adapter=_MLTargetAdapter(),
            generator_adapters=[_MLGenAdapter()],
            cache=cache,
            target_cfg=t_cfg,
            generator_cfg=g_cfg,
            role_name="target_a",
            split="dev",
            sleep=_no_sleep,
        )
        assert summary.rejected_translations["ta"] == 1
        assert summary.rejected_translations["hi"] == 0

        report = format_multilingual_report(store, summary.group_id)
        assert "- (rejected by gate)" in report
        assert "- (ERROR)" in report
        assert "equal_to_expected=" in report
        assert "equal_to_english=" in report
        assert "errors=1" in report
        assert "rejected_translations=1" in report
        assert "unreviewed machine translations" in report
        assert "NEEDS_REVIEW" in report
