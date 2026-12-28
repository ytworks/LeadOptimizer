"""CPU replay of the standalone, MD-free GPU comparison harness."""

import csv
import importlib.util
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
from rdkit import Chem

from leadopt import search
from leadopt.adapters.ankyra import DockingScore, PoseResult, SelectedPose
from leadopt.config import Config


@pytest.fixture
def bench():
    path = Path(__file__).parents[2] / "scripts/benchmark_docking.py"
    spec = importlib.util.spec_from_file_location("benchmark_docking", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_configuration_keeps_limits_and_rejects_oversubscription(bench):
    base = Config(generation={"proposals_per_parent": 111}, budget={"max_docking_evaluations": 91})
    trial = bench._config(base, 2, 100, 41)
    assert trial.budget == base.budget
    assert trial.resources.gpu_count == 2 and trial.resources.docking_gpu_limit == 2
    assert trial.docking.max_candidates_per_parent == 41
    with pytest.raises(ValueError, match="proposals"):
        bench._config(base, 1, 112, None)
    with pytest.raises(ValueError, match="inventory"):
        bench._config(base, 9, 10, None)


def test_development_default_never_inherits_a_full_production_generation(bench):
    base = Config()
    trial = bench._config(base, 1, None, None)
    assert trial.generation.proposals_per_parent == trial.generation.proposals_per_generation == 128
    assert base.generation.proposals_per_generation == 30_000
    assert bench._config(base, 1, 30_000, None).generation.proposals_per_generation == 30_000
    small = Config(generation={"proposals_per_parent": 12})
    assert bench._config(small, 1, None, None).generation.proposals_per_generation == 12


def test_docking_benchmark_excludes_affinity_inference_from_the_timed_stage(bench):
    base = Config(boltz2={"enabled": True}, resources={"boltz2_gpu_limit": 8})
    trial = bench._config(base, 1, None, None)
    assert not trial.boltz2.enabled and trial.resources.boltz2_gpu_limit == 1
    assert base.boltz2.enabled and base.resources.boltz2_gpu_limit == 8


def test_device_sampling_excludes_other_gpus(monkeypatch, bench):
    def query(*args, **kwargs):
        return SimpleNamespace(stdout="GPU-x, 90, 0\nGPU-y, 120, 0\nGPU-z, 8000, 100\n")

    monkeypatch.setattr(bench.subprocess, "run", query)
    usage = {"peak_device_memory_MiB": None, "idle_samples": 0, "samples": 0}
    bench._sample({"GPU-x", "GPU-y"}, usage)
    assert usage == {"peak_device_memory_MiB": 120, "idle_samples": 1, "samples": 1}


def _pilot(tmp_path, monkeypatch, bench, *, bromines=0):
    protein, ligand, config = (tmp_path / p for p in ("target.pdb", "seed.sdf", "config.yaml"))
    protein.write_text(
        "ATOM      1  CA  ALA A   1      -4.000  26.000 -22.000  1.00  0.00           C  \nEND\n"
    )
    data = Path(__file__).parents[1] / "fixtures/tyk2/ligands.sdf"
    seed = Chem.SDMolSupplier(str(data), removeHs=False)[0]
    chlorines = [atom for atom in seed.GetAtoms() if atom.GetAtomicNum() == 17]
    for atom in chlorines[:bromines]:
        atom.SetAtomicNum(35)
    with Chem.SDWriter(str(ligand)) as writer:
        writer.write(seed)
    config.write_text("schema_version: 1\n")
    out = tmp_path / "pilot"
    args = [
        "--protein",
        str(protein),
        "--ligand",
        str(ligand),
        "--config",
        str(config),
        "--out",
        str(out),
        "--gpu-counts",
        "1",
        "2",
        "--proposals",
        "6",
        "--batch-size",
        "2",
    ]

    def mock_dock(work, *, parent_id, parent, candidates, run, config, **kwargs):
        devices = config.resources.docking_gpu_limit
        run.emit("docking", status="starting", logical_gpus={i: f"GPU-{i}" for i in range(devices)})
        run.emit("docking", status="completed", elapsed_seconds=13)
        results = {}
        for i, (name, mol) in enumerate({parent_id: parent, **candidates}.items()):
            score = -5 - i - devices * 0.25
            raw = DockingScore(1, i, score, None)
            pose = SelectedPose(
                name, parent_id, work / f"{name}.sdf", 0, 1, work / "poses.sdf", i, score, mol
            )
            results[name] = PoseResult(pose, (), (raw,))
        return results

    monkeypatch.setattr(bench.Runtime, "diagnose", lambda self: {"gpu_uuids": ["GPU-x"]})
    monkeypatch.setattr(bench, "_sample", lambda *a: None)
    monkeypatch.setattr(
        bench, "prepare_receptor", lambda src, dst, *args: dst.write_bytes(src.read_bytes())
    )
    monkeypatch.setattr(search.docking, "dock_batch", mock_dock)
    monkeypatch.setattr(search.native, "plan", pytest.fail)
    monkeypatch.setattr(search.native, "execute", pytest.fail)
    return args, out


def test_same_proposals_with_control_costs_and_no_mapping(tmp_path, monkeypatch, bench, capsys):
    args, out = _pilot(tmp_path, monkeypatch, bench)
    assert bench.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == json.loads((out / "comparison.json").read_text())
    assert result["comparisons"]["1_vs_2"] == {
        "accepted_both": 6,
        "accepted_only_one": 0,
        "max_abs_score_difference": 0.25,
        "mean_abs_score_difference": 0.25,
    }
    for n, stats in result["runs"].items():
        assert stats["actual_gpus_per_launch"] == {n: 4}
        assert stats["total_evaluations"] == 10
        assert stats["rbfe_edges"] == 0
        assert stats["generated"] == stats["raw_scores"] == 6
        tables = out / f"gpu-{n}/generations/0001"
        with (tables / "all.csv").open() as f:
            assert all(r["smiles"] and r["qed"] and r["docking_score"] for r in csv.DictReader(f))
        assert len((tables / "fep.csv").read_text().splitlines()) == 1
        assert len((tables / "selected.csv").read_text().splitlines()) == 1
    check = Path(__file__).parents[1] / "integration/test_docking_replay.py"
    offline = tmp_path / "offline"
    offline.mkdir()
    monkeypatch.setattr(search.docking, "dock_batch", pytest.fail)
    runpy.run_path(str(check))["replay"](out / "gpu-2", offline)
    with pytest.raises(FileExistsError):
        bench.main(args)


def test_screened_proposals_are_not_docking_failures(tmp_path, monkeypatch, bench):
    # Only the edit removing Br can enter docking. Its parent control still runs.
    args, out = _pilot(tmp_path, monkeypatch, bench, bromines=1)
    assert bench.main(args) == 0
    result = json.loads((out / "comparison.json").read_text())
    assert result["comparisons"]["1_vs_2"]["accepted_both"] == 1
    for stats in result["runs"].values():
        assert stats["generated"] == 6
        assert stats["predock_filtered"] == 5
        assert stats["filter_reasons"] == {"unstable_structure": 5}
        assert stats["docking_eligible"] == stats["raw_scores"] == stats["accepted"] == 1
        assert stats["total_evaluations"] == 2
        assert stats["rejected_fraction"] == 0
        assert stats["failures"] == {}


def test_fully_screened_run_reports_no_gpu_comparison(tmp_path, monkeypatch, bench):
    args, out = _pilot(tmp_path, monkeypatch, bench, bromines=2)
    monkeypatch.setattr(search.docking, "dock_batch", pytest.fail)
    assert bench.main(args) == 3
    result = json.loads((out / "comparison.json").read_text())
    assert result["comparisons"]["1_vs_2"]["max_abs_score_difference"] is None
    for stats in result["runs"].values():
        assert stats["generated"] == stats["predock_filtered"] == 6
        assert stats["docking_eligible"] == stats["total_evaluations"] == 0
        assert stats["rejected_fraction"] is None
        assert stats["failures"] == stats["actual_gpus_per_launch"] == {}
        assert "All generated candidates were filtered before docking" in stats["warnings"]
    offline = tmp_path / "offline"
    offline.mkdir()
    check = Path(__file__).parents[1] / "integration/test_docking_replay.py"
    runpy.run_path(str(check))["replay"](out / "gpu-2", offline)


def test_never_compare_different_inputs(tmp_path, bench):
    for n in [1, 2]:
        dest = tmp_path / f"gpu-{n}/generations/0001"
        dest.mkdir(parents=True)
        (dest / "all.csv").write_text(
            f"proposal_id,smiles,docking_score,docking_reason\nC{n},C,-1,\n"
        )
    with pytest.raises(ValueError, match="identical proposals"):
        bench._compare(tmp_path, 1, 2)


def test_never_compare_different_screening_decisions(tmp_path, bench):
    for n, reason in [(1, "predock_filtered"), (2, "no_pose")]:
        dest = tmp_path / f"gpu-{n}/generations/0001"
        dest.mkdir(parents=True)
        (dest / "all.csv").write_text(
            f"proposal_id,smiles,docking_score,docking_reason\nC1,C,,{reason}\n"
        )
    with pytest.raises(ValueError, match="identical proposals"):
        bench._compare(tmp_path, 1, 2)
