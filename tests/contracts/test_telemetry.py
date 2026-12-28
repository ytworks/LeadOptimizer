"""All times and utilization counters here are synthetic. No hardware is required."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from leadopt.config import Config
from leadopt.docking_budget import DockingBudget
from leadopt.runtime import BudgetStop, Runtime
from leadopt.state import State
from leadopt.telemetry import DeviceActivity, History, remaining_work, workload


def events(folder):
    return [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]


def test_only_assigned_uuids_are_recorded_and_absent_observations_remain_unknown(
    tmp_path, monkeypatch
):
    smi = tmp_path / "nvidia-smi"
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    smi.write_text("#!/bin/sh\necho 'GPU-outside, 9000, 90'\necho 'GPU-a, 20, 60'\n")
    smi.chmod(0o755)
    activity = DeviceActivity(["GPU-b", "GPU-a"])
    activity.sample()
    smi.write_text("#!/bin/sh\necho 'GPU-a, 42, 0'\necho 'GPU-b, N/A, N/A'\n")
    activity.sample()
    report = activity.summary()
    assert report["scope"] == "device"
    assert report["sample_errors"] == 2
    assert report["devices"] == {
        "GPU-a": {"samples": 2, "mean_utilization_pct": 30, "peak_used_MiB": 42},
        "GPU-b": {"samples": 0, "mean_utilization_pct": None, "peak_used_MiB": None},
    }


def test_telemetry_failure_never_changes_charged_hours_or_native_eta(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr("leadopt.runtime.time", SimpleNamespace(monotonic=lambda: now[0]))

    def missing(*args, **kwargs):
        raise subprocess.TimeoutExpired("nvidia-smi", kwargs["timeout"])

    monkeypatch.setattr("leadopt.telemetry.subprocess.run", missing)
    monkeypatch.setattr(
        "leadopt.runtime.sample_progress",
        lambda _: {"eta_scope": "rbfe_sampling", "eta_seconds": 19},
    )

    class Process:
        def poll(self):
            return 0 if now[0] else None

        def wait(self, timeout):
            now[0] += timeout
            raise subprocess.TimeoutExpired("cuFEP", timeout)

    with Runtime(tmp_path, Config()) as rt:
        rt._slots = 2
        activity = DeviceActivity(["GPU-a", "GPU-b"])
        rt._wait(Process(), "rbfe", tmp_path, activity=activity, estimate=100, started=0)
        assert rt.usage()["gpu_hours"] == 2 * now[0] / 3600
    (event,) = events(tmp_path)
    assert event["gpu_activity"]["sample_errors"] == 1
    assert event["eta_scope"] == "rbfe_sampling" and event["eta_seconds"] == 19


def test_prorated_deadline_never_waits_for_telemetry_at_cutoff(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr("leadopt.runtime.time", SimpleNamespace(monotonic=lambda: now[0]))

    class Process:
        def poll(self):
            return 0 if now[0] else None

        def wait(self, timeout):
            now[0] += timeout
            raise subprocess.TimeoutExpired("docking", timeout)

    activity = DeviceActivity(["GPU-a"])
    monkeypatch.setattr(activity, "sample", lambda: pytest.fail("query near deadline"))
    with Runtime(tmp_path, Config(budget={"max_gpu_hours": 1 / 3600})) as rt:
        rt._slots = 1
        rt._wait(Process(), "docking", tmp_path, activity=activity, estimate=10, started=0)
    (event,) = events(tmp_path)
    assert event["eta_scope"] == "stage_history"
    assert event["eta_seconds"] == 10


def test_rbfe_counts_exact_edges_and_ignores_partially_computed_jobs(tmp_path):
    folder = tmp_path / "map/cufep"
    folder.mkdir(parents=True)
    (folder.parent / "pairs.csv").write_text("a,b\nX,Y\nY,Z\n")
    ids = ["GPU-a", "GPU-b"]
    expected = {"unit": "edges", "count": 2, "devices": ids}
    assert workload("prepare", tmp_path, ids) == expected
    assert workload("rbfe", folder, ids) == expected
    (folder / "runs/0001/edges/X~Y/repeat_0").mkdir(parents=True)
    assert workload("rbfe", folder, ids) is None


def test_estimates_require_same_scale_stage_and_device_layout(tmp_path):
    history = History()
    for index, count in enumerate((48, 52)):
        folder = tmp_path / f"batch-{index:06}"
        folder.mkdir()
        (folder / "job.json").write_text(json.dumps({"paths": ["x"] * count, "mapping": None}))
    original = workload("docking", tmp_path, ["GPU-a", "GPU-b"])
    assert original["count"] == 100
    for status, duration in [("failed", 33), ("completed", 9), ("completed", 11)]:
        history.observe(
            {
                "stage": "docking",
                "status": status,
                "workload": original,
                "elapsed_seconds": duration,
            }
        )
    report = history.estimate("docking", dict(original, count=98))
    assert report["estimate_samples"] == 2
    assert report["estimated_seconds"] == 10
    assert report["estimated_gpu_hours"] == pytest.approx(20 / 3600)
    for other in [
        dict(original, count=20),
        dict(original, unit="explicit_ligands"),
        dict(original, devices=["GPU-b", "GPU-a"]),
    ]:
        assert history.estimate("docking", other)["estimated_seconds"] is None
    assert history.estimate("prepare", original)["estimated_seconds"] is None


def test_stage_estimate_is_derived_only_from_the_same_run_after_resume(tmp_path, monkeypatch):
    import itertools

    ticks = itertools.count()
    monkeypatch.setattr("leadopt.runtime.time", SimpleNamespace(monotonic=ticks.__next__))

    def launch(folder):
        with Runtime(folder, Config()) as rt:
            rt._uuids = ["GPU-a"]
            (folder / "request.json").write_text('{"jobs":[{"mode":"foo","count":4}]}')
            rt([sys.executable, "-c", "pass"], cwd=folder, stage="generation_flowr", gpus=1)

    launch(tmp_path)
    first, completed = events(tmp_path)
    assert first["eta_seconds"] is None
    assert first["estimated_gpu_hours"] is None and first["estimate_samples"] == 0
    with (tmp_path / "events.jsonl").open("ab") as stream:
        stream.write(b"{invalid\n")
    launch(tmp_path)
    second = json.loads((tmp_path / "events.jsonl").read_text().splitlines()[-2])
    assert second["estimated_seconds"] == completed["elapsed_seconds"]
    assert second["estimated_gpu_hours"] == completed["allocated_gpu_hours"]
    assert second["estimate_samples"] == 1 and second["eta_scope"] == "stage_history"
    other = tmp_path / "other"
    launch(other)
    assert events(other)[0]["estimated_seconds"] is None


def test_residual_limits_include_reserved_docking_and_charged_edges(tmp_path):
    config = Config(schema_version=1)
    db = tmp_path / "state.sqlite"
    assert remaining_work(db, 1, config) == {}
    assert not db.exists()
    state = State(db, config)
    docking = DockingBudget(db, config.budget.max_docking_evaluations)
    docking.reserve_batch("batch", control_id="parent", candidate_ids=["a", "b"])
    job = SimpleNamespace(
        calculations={"m1": ("seed", "i"), "m2": ("i", "x")},
        manifest_sha256="map",
        endpoints=["x"],
    )
    state.reserve(1, job, "test")
    with Runtime(tmp_path, config) as rt:
        rt.emit("generation", generation=1)
        rt.emit("generation", generation=2)
    first, second = [entry["remaining"] for entry in events(tmp_path)]
    assert first["docking_evaluations"] == config.budget.max_docking_evaluations - 3
    assert (
        first["rbfe_edges_total"]
        == second["rbfe_edges_total"]
        == config.budget.max_rbfe_edges_total - 2
    )
    assert first["rbfe_edges_generation"] == second["rbfe_edges_generation"] - 2
    assert first["endpoints_generation"] == second["endpoints_generation"] - 1
    assert docking.counts().reserved == 3 and state.count() == 2


@pytest.mark.parametrize("cap", [3, 4])
def test_replayed_generation_cannot_report_edges_spent_by_later_generations(tmp_path, cap):
    cfg = Config(schema_version=2, budget={"max_rbfe_edges_total": cap})
    db = tmp_path / "state.sqlite"
    state = State(db, cfg)
    DockingBudget(db, cfg.budget.max_docking_evaluations)
    for n, origin, target, edges in (
        (1, "seed", "A", {"m1": ("seed", "A")}),
        (2, "A", "B", {"m2": ("A", "I"), "m3": ("I", "B")}),
    ):
        state.start_generation(n, [origin])
        job = SimpleNamespace(calculations=edges, manifest_sha256="map", endpoints=[target])
        state.reserve(n, job, "test")
    resumed = State(db, cfg)
    assert resumed.start_generation(1, ["seed"]).edges == cap
    balance = remaining_work(db, 1, cfg)
    assert balance["rbfe_edges_generation"] == balance["rbfe_edges_total"] == cap - 3


def test_cold_receptor_preparation_cannot_distort_warm_batch_estimates(tmp_path):
    folder = tmp_path / "docking/batch/ankyra"
    folder.mkdir(parents=True)
    (folder / "candidates.csv").write_text("ID,SMILES\nA,C\nB,CC\n")
    assert workload("docking_prepare", folder, []) is None
    stamp = tmp_path / "docking/receptor-cache/prep/verified/receptor.dms.sha256"
    stamp.parent.mkdir(parents=True)
    stamp.touch()
    assert workload("docking_prepare", folder, [])["count"] == 2


@pytest.mark.parametrize("reason", ["max_gpu_hours", "max_wall_hours"])
def test_matching_route_estimate_protects_budget_before_preflight(tmp_path, reason):
    # 500 s would fit sampling and shutdown alone but not preparation too.
    limits = {reason: 500 * (2 if reason == "max_gpu_hours" else 1) / 3600}
    unit = tmp_path / "work"
    folder = unit / "map/cufep"
    folder.mkdir(parents=True)
    (folder.parent / "pairs.csv").write_text("a,b\nP,I\nI,C\n")
    with Runtime(tmp_path, Config(budget=limits)) as rt:
        rt._uuids = ["GPU-1", "GPU-2"]
        rt.check_rbfe(2, work=unit)
        assert events(tmp_path)[-1]["estimated_gpu_hours"] is None
        for stage, seconds in (("prepare", 125), ("rbfe", 225)):
            rt.emit(
                stage,
                status="completed",
                elapsed_seconds=seconds,
                workload={"unit": "edges", "count": 2, "devices": rt._uuids},
            )
        with pytest.raises(BudgetStop, match=reason):
            rt.check_rbfe(2, work=unit)
        event = events(tmp_path)[-1]
        assert event["stage"] == "rbfe_estimate"
        assert event["reason"] == reason
        assert event["estimated_gpu_hours"] == pytest.approx(700 / 3600)
        assert event["estimated_seconds"] == 350
        # A prepared route only needs MD. Partial sampling has unknown remaining cost.
        (folder / "report.json").touch()
        charges = folder.parent / "common/charges"
        charges.mkdir(parents=True)
        (charges / "cufep.json").touch()
        rt.check_rbfe(2, work=unit)
        assert events(tmp_path)[-1]["estimated_seconds"] == 225
        (folder / "runs/0001/edges/P~I/repeat_0").mkdir(parents=True)
        rt.check_rbfe(2, work=unit)
        assert events(tmp_path)[-1]["estimated_seconds"] is None
