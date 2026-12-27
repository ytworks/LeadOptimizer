"""Exercise the actual FastMapper publication, audit and ledger without CUDA."""

import importlib.util
import json
from contextlib import nullcontext
from pathlib import Path

import pytest
from fastmapper.fep import prepare
from test_native import posed, resolved_config
from test_preparation import FakeAdapter
from test_results import edge

from leadopt.adapters import native
from leadopt.config import Config


@pytest.fixture
def bench(monkeypatch):
    scripts = Path(__file__).parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    source = scripts / "benchmark_rbfe.py"
    spec = importlib.util.spec_from_file_location("bench", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _job(parent_dir, index, left="F", right="Cl"):
    receptor = parent_dir / "protein.pdb"
    receptor.write_text(
        "ATOM      1  CA  ALA A   1       1.000   2.000   7.000  1.00  0.00           C  \nEND\n"
    )
    end = "F" if index != 3 else "Cl"
    job = native.plan(
        parent_dir / "networks" / str(index),
        parent_id="P",
        parent=posed(f"{left}c1ccc({end})cc1"),
        candidates={"C": posed(f"{right}c1ccc({end})cc1")},
        config=Config(),
        receptor=receptor,
        max_edges=1,
        intermediate_pose=pytest.fail,
    )
    prepare(job.work / "map", "cufep", adapter_class=FakeAdapter, smoke=True)
    return job.work


def _args(tmp_path, jobs):
    config = tmp_path / "limits.yaml"
    if not config.exists():
        config.write_text("schema_version: 1\n")
    return ["--config", str(config), "--out", str(tmp_path / "bench"), "--work", *map(str, jobs)]


@pytest.mark.parametrize(
    "n, expected",
    [(0, []), (1, ["8"]), (2, ["8", "4x2"]), (3, ["8", "4x2"]), (4, ["8", "4x2", "2x4"])],
)
def test_only_schedule_supported_layouts(bench, n, expected):
    admitted, skipped = bench._layouts(n)
    assert list(admitted) == expected
    assert set(skipped) == {"8", "4x2", "2x4"} - set(expected)
    assert all("independent" in why for why in skipped.values())


def test_plan_does_not_probe_or_write_to_prepared_network(tmp_path, bench, monkeypatch, capsys):
    work = _job(tmp_path, 0)
    before = {p: p.read_bytes() for p in work.rglob("*") if p.is_file()}
    monkeypatch.setattr(bench.Runtime, "diagnose", pytest.fail)
    assert bench.main(_args(tmp_path, [work])) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "planned"
    assert report["reserved_edges"] == 1
    assert set(report["skipped"]) == {"4x2", "2x4"}
    assert before == {p: p.read_bytes() for p in work.rglob("*") if p.is_file()}


def test_no_work_is_an_explicit_skip_not_a_probe(tmp_path, bench, monkeypatch, capsys):
    monkeypatch.setattr(bench.Runtime, "diagnose", pytest.fail)
    assert bench.main([*_args(tmp_path, []), "--execute"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "skipped" and report["reserved_edges"] == 0


@pytest.mark.parametrize(
    "fault", ["pending", "completed", "changed", "link", "overlap", "duplicate"]
)
def test_stale_or_shared_inputs_abort_before_any_launch(tmp_path, bench, monkeypatch, fault):
    work = _job(tmp_path, 0)
    jobs = [work]
    run = work / "map/cufep/runs/0001"
    if fault == "pending":
        (work / "launch.json").write_text("{}")
    elif fault == "completed":
        (run / "summary.json").write_text("{}")
    elif fault == "changed":
        (work / "map/cufep/ligands.sdf").write_text("bad")
    elif fault == "link":
        (work / "map/alias").symlink_to(work / "map/common")
    elif fault == "overlap":
        jobs.append(_job(tmp_path, 1, "Cl", "F"))
    else:
        jobs.append(work)
    monkeypatch.setattr(bench.Runtime, "diagnose", pytest.fail)
    with pytest.raises(ValueError):
        bench.main([*_args(tmp_path, jobs), "--execute"])


def test_charge_each_layout_against_total_before_gpu_diagnostics(tmp_path, bench, monkeypatch):
    jobs = [_job(tmp_path, 0), _job(tmp_path, 1, "Br", "C")]
    (tmp_path / "limits.yaml").write_text("budget: {max_rbfe_edges_total: 3}\n")
    monkeypatch.setattr(bench.Runtime, "diagnose", pytest.fail)
    with pytest.raises(ValueError, match="budget"):
        bench.main([*_args(tmp_path, jobs), "--execute"])


def test_real_audit_qc_and_isolated_layouts(tmp_path, bench, monkeypatch, capsys):
    jobs = [_job(tmp_path, 0), _job(tmp_path, 1, "Br", "C")]
    source_hashes = [bench._fingerprint(work) for work in jobs]
    monkeypatch.setattr(native, "_verify_native", lambda *_: None)
    devices = [f"GPU-{i}" for i in range(8)]
    monkeypatch.setattr(bench.Runtime, "diagnose", lambda self: {"gpu_uuids": devices})
    monkeypatch.setattr(bench, "_monitor", lambda devices: nullcontext({"samples": 1}))
    calls = []

    def execute(self, argv, *, cwd, stage, gpus):
        assert stage in {"rbfe", "analyze"}
        if stage == "rbfe":
            assert argv[-1] == ",".join(map(str, range(gpus)))
            calls.append((cwd, tuple(self._uuids)))
            resolved_config(cwd, gpus)
            observed = edge("L00001", "L00002")
            if gpus == 4 and "GPU-0" in self._uuids:
                observed["few_samples"] = ["complex"]
                observed["repeats"][0]["few_samples"] = ["complex"]
            (cwd / "runs/0001/summary.json").write_text(json.dumps({"edges": [observed]}))

    monkeypatch.setattr(bench.Runtime, "__call__", execute)
    assert bench.main([*_args(tmp_path, jobs), "--execute"]) == 3
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "partial"
    assert report["layouts"]["8"]["qc_passed"] == 2
    assert report["layouts"]["4x2"]["qc_passed"] == 1
    assert report["layouts"]["4x2"]["rejected_fraction"] == 0.5
    assert report["comparisons"]["8_vs_4x2"]["qc_both"] == 1
    assert report["comparisons"]["8_vs_4x2"]["max_abs_ddg_difference"] == 0
    assert report["reserved_edges"] == report["started_edges"] == 4
    assert len({cwd for cwd, _ in calls}) == 4
    assert sorted(mask for _, mask in calls) == sorted(
        map(tuple, [devices, devices, devices[:4], devices[4:]])
    )
    assert source_hashes == [bench._fingerprint(work) for work in jobs]
    with pytest.raises(FileExistsError):
        bench.main([*_args(tmp_path, jobs), "--execute"])


def test_three_layouts_measure_four_independent_jobs_without_sharing_outputs(
    tmp_path, bench, monkeypatch, capsys
):
    jobs = [
        _job(tmp_path, i, a, b)
        for i, (a, b) in enumerate([("F", "Cl"), ("Br", "C"), ("N", "O"), ("Cl", "Br")])
    ]
    monkeypatch.setattr(native, "_verify_native", lambda *_: None)
    devices = [f"GPU-{i}" for i in range(8)]
    monkeypatch.setattr(bench.Runtime, "diagnose", lambda self: {"gpu_uuids": devices})
    monkeypatch.setattr(bench, "_monitor", lambda devices: nullcontext({}))
    masks = []

    def run(self, argv, *, cwd, stage, gpus):
        if stage == "rbfe":
            masks.append(tuple(self._uuids))
            resolved_config(cwd, gpus)
            (cwd / "runs/0001/summary.json").write_text(
                json.dumps({"edges": [edge("L00001", "L00002")]})
            )

    monkeypatch.setattr(bench.Runtime, "__call__", run)
    assert bench.main([*_args(tmp_path, jobs), "--execute"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "completed"
    assert result["started_edges"] == 12
    assert result["comparisons"]["8_vs_2x4"]["qc_both"] == 4
    assert {m for m in masks if len(m) == 2} == {tuple(devices[i : i + 2]) for i in range(0, 8, 2)}


def test_no_charge_when_shutdown_margin_would_exhaust_available_time(
    tmp_path, bench, monkeypatch, capsys
):
    jobs = [_job(tmp_path, 0)]
    (tmp_path / "limits.yaml").write_text("budget: {max_gpu_hours: 0.00001}\n")
    monkeypatch.setattr(native, "_verify_native", lambda *_: None)
    monkeypatch.setattr(
        bench.Runtime, "diagnose", lambda self: {"gpu_uuids": [f"GPU-{i}" for i in range(8)]}
    )
    monkeypatch.setattr(bench, "_monitor", lambda devices: nullcontext({}))
    monkeypatch.setattr(bench.Runtime, "__call__", pytest.fail)
    assert bench.main([*_args(tmp_path, jobs), "--execute"]) == 3
    result = json.loads(capsys.readouterr().out)
    assert result["budget_stop"] == "max_gpu_hours"
    assert result["started_edges"] == 0


def test_only_the_matching_completed_preflight_duration_is_reported(tmp_path, bench):
    work = tmp_path / "networks/job-A"
    assert bench._prepared_seconds(work) is None
    events = []
    for name in ["job-B", "job-A"]:
        events.extend(
            [
                {
                    "stage": "prepare",
                    "status": "starting",
                    "argv": ["--input", str(work.parent / name / "map")],
                },
                {
                    "stage": "prepare",
                    "status": "completed",
                    "elapsed_seconds": 1 if name == "job-A" else 2,
                },
            ]
        )
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    assert bench._prepared_seconds(work) == 1
