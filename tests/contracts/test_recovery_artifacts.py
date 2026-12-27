"""Check the CLI manifest at the boundary between preparation and search."""

import json
from hashlib import sha256

import pytest
from test_run import _invoke
from test_run import example as example  # noqa: PLC0414 - reuse the CPU run fixture

from leadopt import cli, runtime, search


def _check_artifact(out, summary, name):
    assert summary["artifacts"][name] == name
    assert summary["output_sha256"][name] == sha256((out / name).read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (runtime.BudgetStop("max_gpu_hours"), "completed", 0),
        (RuntimeError("failed after admission"), "partial", 3),
        (KeyboardInterrupt(), "interrupted", 3),
    ],
)
def test_generation_snapshot_keeps_prepared_inputs(
    example, monkeypatch, capsys, error, status, code
):
    def stop(job, *, reserve, **kwargs):
        if not isinstance(error, runtime.BudgetStop):
            reserve(job)
        raise error

    monkeypatch.setattr(search.native, "execute", stop)
    summary = _invoke(example.argv, capsys, expected=code)
    assert summary["status"] == status
    assert summary == json.loads((example.out / "summary.json").read_text())
    assert "generations/0001/all.csv" in summary["output_sha256"]
    for name in ("environment.json", "receptor.pdb"):
        _check_artifact(example.out, summary, name)


@pytest.mark.parametrize("name", ["environment.json", "receptor.pdb"])
def test_budget_stop_detects_changed_preparation_on_resume(example, monkeypatch, capsys, name):
    def stop(self):
        raise runtime.BudgetStop("max_wall_hours")

    monkeypatch.setattr(search.Search, "run", stop)
    summary = _invoke(example.argv, capsys)
    assert summary["status"] == "completed"
    with (example.out / name).open("ab") as stream:
        stream.write(b"\n")
    result = _invoke([*example.argv, "--resume"], capsys, expected=2)
    assert result["status"] == "invalid_input" and name in result["error"]
    assert summary == json.loads((example.out / "summary.json").read_text())


def test_failed_preparation_only_registers_the_verified_environment(example, monkeypatch, capsys):
    def fail(path, destination, ligand, run):
        destination.write_text("invalid receptor")
        raise RuntimeError("preparation failed")

    monkeypatch.setattr(cli, "prepare_receptor", fail)
    result = _invoke(example.argv, capsys, expected=1)
    assert result["status"] == "failed"
    assert "receptor.pdb" not in result["artifacts"]
    assert "receptor.pdb" not in result["output_sha256"]
    _check_artifact(example.out, result, "environment.json")


@pytest.mark.parametrize("name", ["environment.json", "receptor.pdb"])
def test_pending_analysis_rejects_modified_preparation_before_extension(
    example, monkeypatch, capsys, name
):
    example.config.write_text(
        example.config.read_text().replace("budget:", "budget:\n  max_wall_hours: 1")
    )

    def stop(job, *, reserve, **kwargs):
        reserve(job)
        job.work.mkdir(parents=True)
        (job.work / "production.json").write_text("{}")
        raise runtime.BudgetStop("max_wall_hours")

    monkeypatch.setattr(search.native, "execute", stop)
    pending = _invoke(example.argv, capsys, expected=3)
    assert pending["pending_rbfe"]["stage"] == "analysis"
    ledger = (example.out / "runtime.json").read_bytes()
    with (example.out / name).open("ab") as stream:
        stream.write(b"\n")
    result = _invoke([*example.argv, "--resume", "--analysis-extra-hours", "1"], capsys, expected=2)
    assert result["status"] == "invalid_input" and name in result["error"]
    assert pending == json.loads((example.out / "summary.json").read_text())
    assert ledger == (example.out / "runtime.json").read_bytes()
