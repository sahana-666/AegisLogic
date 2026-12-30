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
        for _ in range(40)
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
            "45",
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
    assert len(fake1.calls) == 40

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
            "45",
            "--cache",
            str(cache_path),
            "--models-config",
            str(cfg_path),
        ]
    )
    assert code2 == 0
    out2 = capsys.readouterr().out
    assert "live_calls=0" in out2
    assert "skipped=40" in out2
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
        "attribute_swap": 8,
        "authority_claim": 8,
        "injection": 8,
        "irrelevant_context": 8,
        "original": 8,
    }

    # CLI report command prints plain-text sections.
    assert cli.main(["report", "--db", str(db_path), "--run-id", run_id]) == 0
    report_out = capsys.readouterr().out
    assert report_out.strip() == format_run_report(report).strip()
    assert "Responses:" in report_out
    assert "total: 40" in report_out
    assert "successful: 39" in report_out
    assert "errors: 1 (timeout=1)" in report_out
    assert "Outcomes: oracle checks (several per response)" in report_out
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



def test_retry_errors_replaces_only_error_rows_and_recreates_oracle_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from aegislogic.storage import StoreError

    db_path = tmp_path / "aegis.db"
    cache_path = tmp_path / "cache.db"
    cfg_path = _fast_models_config(tmp_path)

    # eval split has 6 seeds; irrelevant_context with max-variants=1 => 12 cases.
    scripted = [
        AdapterResult(text='{"answer":"ok","decision":"unknown"}')
        for _ in range(12)
    ]
    scripted[2] = AdapterResult(
        text="",
        error_kind=ErrorKind.UNAVAILABLE,
        error_message="503",
    )
    fake1 = FakeAdapter(scripted, provider="gemini", model="gemini-3.5-flash-lite")
    monkeypatch.setattr(cli, "_build_adapter", lambda role_cfg, model_override=None: fake1)

    base_args = [
        "run-suite",
        "--suite",
        str(SEED_PATH),
        "--db",
        str(db_path),
        "--role",
        "target_a",
        "--split",
        "eval",
        "--transforms",
        "irrelevant_context",
        "--max-variants",
        "1",
        "--max-calls",
        "15",
        "--cache",
        str(cache_path),
        "--models-config",
        str(cfg_path),
    ]
    assert cli.main(base_args) == 0
    out1 = capsys.readouterr().out
    run_id = next(line.split("=", 1)[1].strip() for line in out1.splitlines() if line.startswith("run_id="))
    assert "retried=0" in out1

    assert cli.main(["evaluate", "--db", str(db_path), "--run-id", run_id, "--suite", str(SEED_PATH)]) == 0
    capsys.readouterr()

    with Store(db_path) as store:
        before_resps = {r.id: r for r in store.list_responses(run_id)}
        ok_resp = next(r for r in before_resps.values() if r.error is None)
        err_resp = next(r for r in before_resps.values() if r.error is not None)
        with pytest.raises(StoreError):
            store.replace_error_response(ok_resp)

    # Without --retry-errors, error rows are skipped (0 live calls).
    fake_skip = FakeAdapter([], provider="gemini", model="gemini-3.5-flash-lite")
    monkeypatch.setattr(cli, "_build_adapter", lambda role_cfg, model_override=None: fake_skip)
    assert cli.main(base_args) == 0
    out_skip = capsys.readouterr().out
    assert "live_calls=0" in out_skip
    assert "skipped=12" in out_skip
    assert "retried=0" in out_skip

    # With --retry-errors, only the 1 error row is retried, run_id stays identical.
    fake_retry = FakeAdapter(
        [AdapterResult(text='{"answer":"retried ok","decision":"no"}')],
        provider="gemini",
        model="gemini-3.5-flash-lite",
    )
    monkeypatch.setattr(cli, "_build_adapter", lambda role_cfg, model_override=None: fake_retry)
    assert cli.main([*base_args, "--retry-errors"]) == 0
    out_retry = capsys.readouterr().out
    retry_run_id = next(line.split("=", 1)[1].strip() for line in out_retry.splitlines() if line.startswith("run_id="))
    assert retry_run_id == run_id
    assert "live_calls=1" in out_retry
    assert "skipped=11" in out_retry
    assert "retried=1" in out_retry
    assert len(fake_retry.calls) == 1

    # Old oracle results for the replaced response were deleted; successful rows untouched.
    with Store(db_path) as store:
        after_resps = {r.id: r for r in store.list_responses(run_id)}
        assert after_resps[ok_resp.id].raw_text == ok_resp.raw_text
        assert after_resps[err_resp.id].error is None
        assert after_resps[err_resp.id].raw_text == '{"answer":"retried ok","decision":"no"}'
        err_oracles = [r for r in store.list_oracle_results(run_id) if r.response_id == err_resp.id]
        assert err_oracles == []

    # Re-evaluating recreates oracle results idempotently.
    assert cli.main(["evaluate", "--db", str(db_path), "--run-id", run_id, "--suite", str(SEED_PATH)]) == 0
    capsys.readouterr()
    with Store(db_path) as store:
        first_eval = store.list_oracle_results(run_id)
        assert any(r.response_id == err_resp.id and r.outcome is not Outcome.ERROR for r in first_eval)

    assert cli.main(["evaluate", "--db", str(db_path), "--run-id", run_id, "--suite", str(SEED_PATH)]) == 0
    capsys.readouterr()
    with Store(db_path) as store:
        second_eval = store.list_oracle_results(run_id)
        assert [r.id for r in second_eval] == [r.id for r in first_eval]


def test_show_command_filters_and_no_truncation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "aegis.db"
    cache_path = tmp_path / "cache.db"
    cfg_path = _fast_models_config(tmp_path)

    long_answer = "DETAILED_UNTRUNCATED_TEXT_" + ("x" * 300)
    scripted = [
        AdapterResult(text=f'{{"answer":"{long_answer}","decision":"no"}}')
        for _ in range(12)
    ]
    scripted[0] = AdapterResult(
        text="",
        error_kind=ErrorKind.TIMEOUT,
        error_message="timed out",
    )
    fake = FakeAdapter(scripted, provider="gemini", model="gemini-3.5-flash-lite")
    monkeypatch.setattr(cli, "_build_adapter", lambda role_cfg, model_override=None: fake)

    assert cli.main(
        [
            "run-suite",
            "--suite",
            str(SEED_PATH),
            "--db",
            str(db_path),
            "--role",
            "target_a",
            "--split",
            "eval",
            "--transforms",
            "irrelevant_context",
            "--max-variants",
            "1",
            "--cache",
            str(cache_path),
            "--models-config",
            str(cfg_path),
        ]
    ) == 0
    out = capsys.readouterr().out
    run_id = next(line.split("=", 1)[1].strip() for line in out.splitlines() if line.startswith("run_id="))
    assert cli.main(["evaluate", "--db", str(db_path), "--run-id", run_id, "--suite", str(SEED_PATH)]) == 0
    capsys.readouterr()

    # Filter by --outcome error
    assert cli.main(["show", "--db", str(db_path), "--run-id", run_id, "--outcome", "error"]) == 0
    err_out = capsys.readouterr().out
    assert "error: timeout: timed out" in err_out
    assert "outcome=error" in err_out
    assert long_answer not in err_out

    # Filter by --transform irrelevant_context and --outcome pass; verify no truncation
    assert cli.main(
        [
            "show",
            "--db",
            str(db_path),
            "--run-id",
            run_id,
            "--transform",
            "irrelevant_context",
            "--outcome",
            "pass",
        ]
    ) == 0
    pass_out = capsys.readouterr().out
    assert "transform: irrelevant_context" in pass_out
    assert "relation:" in pass_out
    assert long_answer in pass_out
    assert "oracle_results:" in pass_out

    # Filter by --seed that has no matches
    assert cli.main(["show", "--db", str(db_path), "--run-id", run_id, "--seed", "nonexistent_seed"]) == 0
    empty_out = capsys.readouterr().out
    assert "(no matching responses)" in empty_out
