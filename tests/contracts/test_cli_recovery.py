"""Resume, budget and exception boundaries of the public JSON command."""

import json

import pytest
from test_run import _invoke
from test_run import example as example  # noqa: PLC0414 - expose the existing pytest fixture

from leadopt import runtime, search


def _interrupted(example, monkeypatch, capsys):
    execute = search.native.execute

    def interrupt(job, *, reserve, **kwargs):
        if job.edges[0][0] == "seed":
            return execute(job, reserve=reserve, **kwargs)
        reserve(job)
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(search.native, "execute", interrupt)
        return _invoke(example.argv, capsys, expected=3)


@pytest.mark.parametrize("error", [OSError("Cannot read pose dump"), ValueError("Mismatched pose")])
def test_engine_failure_is_not_an_invalid_input(example, monkeypatch, capsys, error):
    def fail(self):
        raise error

    monkeypatch.setattr(search.Search, "run", fail)
    result = _invoke(example.argv, capsys, expected=1)
    assert result["status"] == "failed" and result["stop_reason"] == "execution_failed"
    assert result["run_id"] == json.loads((example.out / "inputs.json").read_text())["run_id"]
    assert str(error) in result["warnings"]
    assert result == json.loads((example.out / "summary.json").read_text())
    assert str(error) in (example.out / "events.jsonl").read_text()


def test_prior_execution_errors_survive_a_budget_stop(example, monkeypatch, capsys):
    def fail(self):
        self.errors.append("first network exited with unresolved jobs")
        raise runtime.BudgetStop("max_gpu_hours")

    monkeypatch.setattr(search.Search, "run", fail)
    result = _invoke(example.argv, capsys, expected=3)
    assert result["status"] == "partial" and result["stop_reason"] == "max_gpu_hours"
    assert "first network exited with unresolved jobs" in result["warnings"]


@pytest.mark.parametrize("status", ["budget", "diagnostic"])
def test_incomplete_resume_retains_previous_results_before_replay(
    example, monkeypatch, capsys, status
):
    original = _interrupted(example, monkeypatch, capsys)

    def stopped(self):
        if status == "budget":
            raise runtime.BudgetStop("max_wall_hours")
        raise runtime.DiagnosticError("lost GPU")

    monkeypatch.setattr(runtime.Runtime, "diagnose", stopped)
    result = _invoke([*example.argv, "--resume"], capsys, expected=0 if status == "budget" else 2)
    assert result["run_id"] == original["run_id"]
    assert result["generations_completed"] == 1
    assert result["generations"] == original["generations"]
    for name in ("docking_evaluations", "rbfe_edges"):
        assert result["budget_used"][name] == original["budget_used"][name]
    assert result["artifacts"]["compounds.csv"] == original["artifacts"]["compounds.csv"]
    assert example.calls == {"dock": 2, "execute": 1}


@pytest.mark.parametrize(
    "filename", ["runtime.json", "state.sqlite", "versions.json", "resolved.json"]
)
def test_missing_accounting_or_settings_never_reauthorizes_work(
    example, monkeypatch, capsys, filename
):
    original = _interrupted(example, monkeypatch, capsys)
    missing = example.out / filename
    missing.unlink()
    result = _invoke([*example.argv, "--resume"], capsys, expected=2)
    assert result["status"] == "invalid_input" and filename in result["error"]
    assert not missing.exists()
    assert original == json.loads((example.out / "summary.json").read_text())
    assert example.calls == {"dock": 2, "execute": 1}


def test_inspection_and_rejected_resume_do_not_consume_wall_budget(example, capsys, monkeypatch):
    clock = [0]
    monkeypatch.setattr(runtime, "time", type("Clock", (), {"monotonic": lambda: clock[0]}))
    _invoke(example.argv, capsys)
    usage = example.out / "runtime.json"
    previous = usage.read_bytes()
    from leadopt import cli

    prepare = cli._prepare_inputs

    def inspect(*args):
        clock[0] += 1
        return prepare(*args)

    monkeypatch.setattr(cli, "_prepare_inputs", inspect)
    _invoke([*example.argv, "--resume"], capsys)
    assert usage.read_bytes() == previous
    example.config.write_text(example.config.read_text() + "seed: 99\n")
    _invoke([*example.argv, "--resume"], capsys, expected=2)
    assert usage.read_bytes() == previous
