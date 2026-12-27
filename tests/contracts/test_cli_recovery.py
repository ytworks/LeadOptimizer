"""Resume, budget and exception boundaries of the public JSON command."""

import json
from dataclasses import replace

import pytest
from test_run import _invoke, _rows
from test_run import example as example  # noqa: PLC0414 - expose the existing pytest fixture

from leadopt import runtime, search
from leadopt.adapters.results import QCReport
from leadopt.config import Config
from leadopt.network import Observation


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
    result = _invoke([*example.argv, "--resume"], capsys, expected=3 if status == "budget" else 2)
    assert result["run_id"] == original["run_id"]
    assert result["generations_completed"] == 1
    assert result["generations"] == original["generations"]
    for name in ("docking_evaluations", "rbfe_edges"):
        assert result["budget_used"][name] == original["budget_used"][name]
    assert result["artifacts"]["compounds.csv"] == original["artifacts"]["compounds.csv"]
    assert example.calls == {"dock": 2, "execute": 1}


@pytest.mark.parametrize("value", ["nan", "inf", "0", "-0.1", "1"])
def test_analysis_extension_requires_a_resume(example, capsys, value):
    result = _invoke([*example.argv, "--analysis-extra-hours", value], capsys, expected=2)
    assert result["status"] == "invalid_input" and not example.out.exists()


@pytest.mark.parametrize("target", [1, 2])
def test_only_existing_analysis_can_use_additional_wall_time(example, monkeypatch, capsys, target):
    clock = [0.0]
    monkeypatch.setattr(runtime, "time", type("Clock", (), {"monotonic": lambda: clock[0]}))
    example.config.write_text(
        example.config.read_text().replace("budget:", "budget:\n  max_wall_hours: 1")
    )
    original = search.native.execute
    reports = {}
    attempts = []

    def execute(job, *, run, reserve, **kwargs):
        if job.work not in reports:
            reports[job.work] = original(job, reserve=reserve, run=run, **kwargs)
            job.work.mkdir(parents=True)
            (job.work / "production.json").write_text("{}")
        if job.work.name.startswith(f"g{target:04d}-"):
            attempts.append(job.work)
            if len(attempts) == 1:
                clock[0] = 3600
                raise runtime.BudgetStop("max_wall_hours")
            assert run.config.budget.max_wall_hours == 1
            with pytest.raises(runtime.BudgetStop):
                run.check(1)
            clock[0] += 36
            run.check()
        (job.work / "analysis.json").write_text("{}")
        return reports[job.work]

    monkeypatch.setattr(search.native, "execute", execute)
    stopped = _invoke(example.argv, capsys, expected=3)
    assert stopped["status"] == "partial" and stopped["stop_reason"] == "max_wall_hours"
    assert stopped["generations_completed"] == target - 1
    assert _rows(example.out / "edges.csv")[-1]["reason"] == "incomplete"
    monkeypatch.setattr(runtime.Runtime, "diagnose", lambda *_: pytest.fail("GPU probe"))
    resume = [*example.argv, "--resume"]
    for bad in ("0", "-1", "nan", "inf"):
        result = _invoke([*resume, "--analysis-extra-hours", bad], capsys, expected=2)
        assert result["status"] == "invalid_input"
    still = _invoke(resume, capsys, expected=3)
    assert still["generations"] == stopped["generations"]
    assert len(attempts) == 1
    # A small allowance expires during analysis. A fresh invocation must not
    # automatically receive that same allowance.
    small = _invoke([*resume, "--analysis-extra-hours", "0.01"], capsys, expected=3)
    assert small["status"] == "partial" and len(attempts) == 2
    _invoke(resume, capsys, expected=3)
    assert len(attempts) == 2
    done = _invoke([*resume, "--analysis-extra-hours", "0.02"], capsys)
    assert done["status"] == "completed" and done["stop_reason"] == "max_wall_hours"
    assert done["budget_used"]["wall_hours"] == pytest.approx(1.02)
    assert done["budget_used"]["analysis_extra_hours"] == pytest.approx(0.03)
    ledger = json.loads((example.out / "runtime.json").read_text())
    assert ledger["analysis_extra_hours"] == pytest.approx(0.03)
    assert ledger["gpu_hours"] == 0
    assert done["budget_used"]["rbfe_edges"] == target
    assert example.calls == {"dock": target, "execute": target}
    assert len(attempts) == 3 and not _rows(example.out / "edges.csv")[-1]["reason"]
    assert done["n_final"] == int(target == 2)
    assert done == _invoke(resume, capsys)


def test_extra_analysis_time_cannot_restart_unfinished_md(example, monkeypatch, capsys):
    original = _interrupted(example, monkeypatch, capsys)
    result = _invoke([*example.argv, "--resume", "--analysis-extra-hours", "1"], capsys, expected=2)
    assert result["status"] == "invalid_input"
    assert original == json.loads((example.out / "summary.json").read_text())
    assert example.calls == {"dock": 2, "execute": 1}


def test_earlier_replay_timeout_preserves_pending_generation(example, monkeypatch, capsys):
    original = _interrupted(example, monkeypatch, capsys)
    paths = [example.out / file for file in ("compounds.csv", "edges.csv", "lineage.json")]
    before = [path.read_bytes() for path in paths]
    generate = search.Search._generate

    def stop_on_replay(self, generation, *args, **kwargs):
        if generation == 2:
            raise runtime.BudgetStop("max_wall_hours")
        return generate(self, generation, *args, **kwargs)

    monkeypatch.setattr(search.Search, "_generate", stop_on_replay)
    result = _invoke([*example.argv, "--resume"], capsys, expected=3)
    assert result["generations"] == original["generations"]
    assert result["pending_rbfe"] == original["pending_rbfe"]
    assert [path.read_bytes() for path in paths] == before


def test_frozen_partial_keeps_the_same_parent_on_replay(example, monkeypatch, capsys):
    example.config.write_text(
        example.config.read_text()
        .replace("max_rbfe_edges_per_generation: 1", "max_rbfe_edges_per_generation: 2")
        .replace("max_rbfe_edges_total: 2", "max_rbfe_edges_total: 3")
        .replace(
            "reserved_repair_edges_per_generation: 0", "reserved_repair_edges_per_generation: 1"
        )
    )
    plan = search.native.plan
    reports = {}

    def with_sibling(*args, **kwargs):
        job = plan(*args, **kwargs)
        if kwargs["parent_id"] == "seed":
            edge = ("seed", "helper")
            return replace(
                job, calculations={**job.calculations, "failed": edge}, edges=(*job.edges, edge)
            )
        return job

    def execute(job, *, protocol, reserve, **kwargs):
        if job.work not in reports:
            reserve(job)
            job.work.mkdir(parents=True)
            calc, (a, b) = next(iter(job.calculations.items()))
            partial = a == "seed"
            marker = "partial.json" if partial else "production.json"
            (job.work / marker).write_text("{}")
            reports[job.work] = QCReport(
                (Observation(calc, a, b, -0.8, 0.1, protocol),),
                {"failed": ("worker stopped",)} if partial else {},
                "missing leg" if partial else None,
            )
        return reports[job.work]

    monkeypatch.setattr(search.native, "plan", with_sibling)
    monkeypatch.setattr(search.native, "execute", execute)
    original = _invoke(example.argv, capsys, expected=3)
    assert original["generations_completed"] == 2
    assert original["budget_used"]["rbfe_edges"] == 3
    assert original["generations"][0]["qc_passed_edges"] == 1
    lineage = (example.out / "lineage.json").read_bytes()
    monkeypatch.setattr(
        runtime.Runtime, "check_rbfe", lambda *a, **k: pytest.fail("fresh MD admission")
    )
    again = _invoke([*example.argv, "--resume"], capsys, expected=3)
    assert again["generations"] == original["generations"]
    assert "missing leg" in again["warnings"]
    assert (example.out / "lineage.json").read_bytes() == lineage
    assert example.calls["dock"] == 2


def test_analysis_allowance_is_limited_to_one_cpu_script(tmp_path, monkeypatch):
    clock = [0]
    monkeypatch.setattr(runtime, "time", type("Clock", (), {"monotonic": lambda: clock[0]}))
    cfg = Config(budget={"max_wall_hours": 1, "max_gpu_hours": 1})
    work = tmp_path / "networks/g0001-first"
    folder = work / "map/cufep"
    folder.mkdir(parents=True)
    (work / "production.json").write_text("{}")
    (tmp_path / "runtime.json").write_text('{"wall_hours": 1, "gpu_hours": 1}')
    script = folder / "analyze.sh"
    script.write_text('#!/bin/sh\necho "${CUDA_VISIBLE_DEVICES}-analyzed"\n')
    script.chmod(0o755)
    with runtime.Runtime(tmp_path, cfg) as rt:
        rt.resume_analysis(work, 0.01)
        for args, stage, cwd, gpus in (
            (["leadopt-flowr"], "generation_flowr", folder, 1),
            (["./analyze.sh"], "analyze", folder, 1),
            (["./analyze.sh"], "analyze", work, 0),
            (["other"], "analyze", folder, 0),
            (["./analyze.sh"], "prepare", folder, 0),
        ):
            with pytest.raises(runtime.BudgetStop):
                rt(args, cwd=cwd, stage=stage, gpus=gpus)
        result = rt(["./analyze.sh"], cwd=folder, stage="analyze", gpus=0)
        assert result.stdout == "-analyzed\n"
        clock[0] = 36
        with pytest.raises(runtime.BudgetStop):
            rt(["./analyze.sh"], cwd=folder, stage="analyze", gpus=0)
    assert rt.usage()["gpu_hours"] == 1
    assert rt.usage()["wall_hours"] == pytest.approx(1.01)
    with runtime.Runtime(tmp_path, cfg) as again, pytest.raises(runtime.BudgetStop):
        again.check()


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
