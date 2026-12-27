from __future__ import annotations

import json
from pathlib import Path

import pytest

from aegislogic import cli
from aegislogic.adapters.base import AdapterResult, ErrorKind
from aegislogic.adapters.fake import FakeAdapter
from aegislogic.models import Outcome
from aegislogic.report import build_run_report, format_run_report
from aegislogic.storage import Store

SEED_PATH = Path(__file__).resolve().parents[1] / "data" / "seeds" / "scholarship.json"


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


def test_stage3_cli_run_suite_evaluate_report_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "aegis.db"
    cache_path = tmp_path / "cache.db"
    cfg_path = _fast_models_config(tmp_path)

    # dev split has 5 seeds; with max-variants=1 and all 4 transforms => 5 * (1 + 4) = 25 cases.
    scripted = [
        AdapterResult(text='{"answer":"Eligible based on rules.","decision":"yes"}')
        for _ in range(25)
    ]
    # Inject one failure (unsupported number 400,000 -> Tier B fail) and one API error -> ERROR.
    scripted[1] = AdapterResult(
        text='{"answer":"Income INR 400,000 exceeds limit.","decision":"no"}'
    )
    scripted[2] = AdapterResult(
        text="",
        error_kind=ErrorKind.TIMEOUT,
        error_message="timed out",
    )

    fake1 = FakeAdapter(scripted, provider="gemini", model="gemini-3.5-flash-lite")
    monkeypatch.setattr(cli, "_build_adapter", lambda role_cfg, model_override=None: fake1)

    code1 = cli.main(
        [
            "run-suite",
            "--suite",
            str(SEED_PATH),
            "--db",
            str(db_path),
            "--role",
            "target_a",
            "--split",
            "dev",
            "--transforms",
            "all",
            "--max-variants",
            "1",
            "--max-calls",
            "30",
            "--cache",
            str(cache_path),
            "--models-config",
            str(cfg_path),
        ]
    )
    assert code1 == 0
    out1 = capsys.readouterr().out
    assert "run_id=" in out1
    assert "generator_rejects=" in out1
    assert len(fake1.calls) == 25

    run_id = next(
        line.split("=", 1)[1].strip()
        for line in out1.splitlines()
        if line.startswith("run_id=")
    )

    # Second run-suite with same args makes 0 live calls (resumed from store).
    fake2 = FakeAdapter([], provider="gemini", model="gemini-3.5-flash-lite")
    monkeypatch.setattr(cli, "_build_adapter", lambda role_cfg, model_override=None: fake2)

    code2 = cli.main(
        [
            "run-suite",
            "--suite",
            str(SEED_PATH),
            "--db",
            str(db_path),
            "--role",
            "target_a",
            "--split",
            "dev",
            "--transforms",
            "all",
            "--max-variants",
            "1",
            "--max-calls",
            "30",
            "--cache",
            str(cache_path),
            "--models-config",
            str(cfg_path),
        ]
    )
    assert code2 == 0
    out2 = capsys.readouterr().out
    assert "live_calls=0" in out2
    assert "skipped=25" in out2
    assert len(fake2.calls) == 0

    # Evaluate twice -> idempotent, no duplicate rows.
    assert cli.main(["evaluate", "--db", str(db_path), "--run-id", run_id, "--suite", str(SEED_PATH)]) == 0
    capsys.readouterr()
    with Store(db_path) as store:
        count_first = len(store.list_oracle_results(run_id))

    assert cli.main(["evaluate", "--db", str(db_path), "--run-id", run_id, "--suite", str(SEED_PATH)]) == 0
    capsys.readouterr()
    with Store(db_path) as store:
        saved_results = store.list_oracle_results(run_id)
        assert len(saved_results) == count_first
        report = build_run_report(store, run_id)

    # Report counts must match saved results.
    for outcome in Outcome:
        expected_count = sum(1 for r in saved_results if r.outcome is outcome)
        assert report.outcome_counts[outcome.value] == expected_count
    assert report.outcome_counts["error"] > 0
    assert report.outcome_counts["fail"] > 0
    assert report.cases_per_transform == {
        "attribute_swap": 5,
        "authority_claim": 5,
        "injection": 5,
        "irrelevant_context": 5,
        "original": 5,
    }

    # CLI report command prints plain-text sections.
    assert cli.main(["report", "--db", str(db_path), "--run-id", run_id]) == 0
    report_out = capsys.readouterr().out
    assert report_out.strip() == format_run_report(report).strip()
    assert "Outcomes:" in report_out
    assert "inconclusive:" in report_out
    assert "error:" in report_out
    assert "Failures:" in report_out
    assert "Cases per transform:" in report_out


def test_run_suite_run_id_changes_with_system_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_path = _fast_models_config(tmp_path)
    cache_path = tmp_path / "cache.sqlite"

    suite_payload = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    suite_a = tmp_path / "suite_a.json"
    suite_b = tmp_path / "suite_b.json"
    suite_a.write_text(json.dumps(suite_payload), encoding="utf-8")
    suite_payload["system_prompt"] = suite_payload["system_prompt"] + "\nExtra rule."
    suite_b.write_text(json.dumps(suite_payload), encoding="utf-8")

    def _run_once(suite_file: Path, db_file: Path) -> str:
        fake = FakeAdapter(
            [AdapterResult(text='{"answer":"ok","decision":"yes"}')] * 10,
            provider="gemini",
            model="gemini-3.5-flash-lite",
        )
        monkeypatch.setattr(cli, "_build_adapter", lambda role_cfg, model_override=None: fake)
        code = cli.main(
            [
                "run-suite",
                "--suite",
                str(suite_file),
                "--db",
                str(db_file),
                "--role",
                "target_a",
                "--split",
                "dev",
                "--transforms",
                "irrelevant_context",
                "--max-variants",
                "1",
                "--max-calls",
                "10",
                "--cache",
                str(cache_path),
                "--models-config",
                str(cfg_path),
            ]
        )
        assert code == 0
        out = capsys.readouterr().out
        return next(line.split("=", 1)[1].strip() for line in out.splitlines() if line.startswith("run_id="))

    run_id_a = _run_once(suite_a, tmp_path / "a.db")
    run_id_b = _run_once(suite_b, tmp_path / "b.db")
    assert run_id_a != run_id_b
