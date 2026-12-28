"""Offline TYK2 screening with 24 real Boltz-2 predictions and one production edge.

Set LEADOPT_TEST_BOLTZ_GPU=1, LEADOPT_GPU_IMAGE and LEADOPT_CUFEP_SOURCE
to run. LEADOPT_BOLTZ_RESULT selects an empty persistent output directory.
Setting only LEADOPT_BOLTZ_RESULT checks an existing run without launching Docker.
"""

import csv
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import pytest
import yaml
from test_gpu_run import ROOT, _inputs, _read, _verify_analysis


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _verify(out):
    summary = _read(out / "summary.json")
    assert summary["status"] == "completed" and summary["generations_completed"] == 1
    assert summary["budget_used"]["rbfe_edges"] == 1
    for name, checksum in summary["output_sha256"].items():
        assert _digest(out / name) == checksum, name
    config = _read(out / "resolved.json")
    assert config["boltz2"]["enabled"] and config["boltz2"]["candidates_per_parent"] == 24
    assert config["docking"]["shortlist_per_parent"] == 12
    assert config["search"]["max_resamples_without_promotion"] == 0
    (stats,) = summary["generations"]
    assert stats["parent_ids"] == ["seed"] and stats["completed"]
    assert stats["boltz2_scored"] == 24 and stats["boltz2_shortlisted"] == 12
    assert stats["fep_endpoints"] == stats["new_edges"] == 1

    folder = out / "generations/0001"
    proposals = _rows(folder / "all.csv")
    assert len(proposals) == stats["generated"] <= 128
    assert all(r["parent_pose_id"] == "seed" for r in proposals)
    assert proposals == _rows(out / "compounds.csv")
    assert _rows(folder / "selected.csv") == [r for r in proposals if r["selected"] == "1"]
    scored = [r for r in proposals if r["docking_rank"]]
    expected = list(range(1, 25))
    assert sorted(int(r["docking_rank"]) for r in scored) == expected
    assert len({r["structure_id"] for r in scored}) == 24
    for row in scored:
        assert math.isfinite(float(row["docking_score"]) - float(row["control_score"]))
        assert math.isfinite(float(row["boltz2_affinity"]))
        for k in ("boltz2_probability", "boltz2_ligand_iptm", "boltz2_confidence"):
            assert 0 <= float(row[k]) <= 1
    scored.sort(key=lambda r: (float(r["boltz2_affinity"]), int(r["docking_rank"])))
    assert [int(r["boltz2_rank"]) for r in scored] == expected
    (endpoint,) = _rows(folder / "fep.csv")
    assert [endpoint] == [r for r in proposals if r["fep_executed"] == "1"]
    assert endpoint in scored[:12] and endpoint["fep_origin"] == "seed"
    assert endpoint["smiles"] != summary["input_check"]["seed"]
    _verify_analysis(out, endpoint["pose_id"])
    assert summary["n_final"] == int(endpoint["is_final"])

    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    completed = [e["stage"] for e in events if e.get("status") == "completed"]
    assert completed.count("boltz2_msa") == 1
    assert {"docking", "prepare", "rbfe", "analyze"} <= set(completed)
    launches = [e for e in events if e.get("status") == "starting"]
    inference = [
        e
        for e in launches
        if Path(e["argv"][0]).name == "leadopt-boltz2" and "--check" not in e["argv"]
    ]
    assert inference, "No Boltz-2 prediction launched"
    assert (
        max(len(set(e["logical_gpus"].values())) for e in inference)
        == config["resources"]["boltz2_gpu_limit"]
    )
    (md,) = [e for e in launches if e["stage"] == "rbfe"]
    assert len(set(md["logical_gpus"].values())) == config["resources"]["rbfe_gpu_limit"]
    return summary


_NO_ROUTE = """
from unittest.mock import patch
from leadopt.cli import main
with patch("leadopt.adapters.native.plan", return_value=None) as planner:
    result = main()
    if result == 0 and not planner.called:
        raise AssertionError("Expected an attempted mapping")
    raise SystemExit(result)
"""


def _docker_command(inputs, out, count, *, no_route=False):
    devices = os.getenv("CUDA_VISIBLE_DEVICES")
    if devices:
        assert len(devices.split(",")) == count
    volume = os.getenv("LEADOPT_DB_VOLUME", "leadopt-colabfold-v1")
    image = os.environ["LEADOPT_GPU_IMAGE"]
    entry = [image]
    if no_route:
        # hard_quality governs optional repairs. It cannot forbid direct
        # mappings. Simulate an empty plan only in the resampling test.
        entry = ["--entrypoint", "/opt/leadopt/env/bin/python", image, "-I", "-c", _NO_ROUTE]
    return [
        "docker",
        "run",
        "--rm",
        "--init",
        "--pull=never",
        "--network=none",
        "--gpus",
        f'"device={devices}"' if devices else str(count),
        "--shm-size=16g",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-v",
        f"{inputs}:/input:ro",
        "-v",
        f"{volume}:/data/colabfold:ro",
        "-v",
        f"{out}:/results/run01",
        *entry,
        "run",
        "--protein",
        "/input/target.pdb",
        "--ligand",
        "/input/seed.sdf",
        "--config",
        "/input/constraints.yaml",
        "--out",
        "/results/run01",
        "--json",
    ]


@pytest.mark.skipif(
    os.getenv("LEADOPT_TEST_BOLTZ_GPU") != "1" and not os.getenv("LEADOPT_BOLTZ_RESULT"),
    reason="Requires an opt-in Boltz-2 GPU run or a stored screening result",
)
def test_offline_boltz2_screening_to_analyzed_tyk2_edge(tmp_path):
    out = Path(os.getenv("LEADOPT_BOLTZ_RESULT") or tmp_path / "run01").resolve()
    if os.getenv("LEADOPT_TEST_BOLTZ_GPU") != "1":
        _verify(out)
        return

    count = int(os.getenv("LEADOPT_BOLTZ_GPU_COUNT", "8"))
    assert 1 <= count <= 8
    inputs = tmp_path / "input"
    _inputs(inputs, _read(ROOT / "docker/dependencies.lock.json"))
    cfg = yaml.safe_load((ROOT / "examples/leadopt.boltz2.smoke.yaml").read_text())
    cfg["resources"].update(
        gpu_count=count,
        boltz2_gpu_limit=count,
        rbfe_gpu_limit=count,
        docking_gpu_limit=min(2, count),
    )
    (inputs / "constraints.yaml").write_text(yaml.safe_dump(cfg))
    out.mkdir(parents=True, exist_ok=True)
    assert not any(out.iterdir()), "Select a new result directory or unset LEADOPT_TEST_BOLTZ_GPU"
    command = _docker_command(inputs, out, count)

    def invoke(*args):
        result = subprocess.run(
            [*command, *args], stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, (result.stdout, result.stderr[-4000:])
        return result.stdout

    stdout = invoke()
    assert json.loads(stdout) == _verify(out)
    files = [
        out / "state.sqlite",
        out / "events.jsonl",
        out / "summary.json",
        *out.glob("*.csv"),
        *out.glob("generations/*/*.csv"),
    ]
    before = {p: _digest(p) for p in files}
    assert invoke("--resume") == stdout
    assert {p: _digest(p) for p in files} == before


@pytest.mark.skipif(
    os.getenv("LEADOPT_TEST_BOLTZ_RESAMPLE") != "1" and not os.getenv("LEADOPT_RESAMPLE_RESULT"),
    reason="Needs the GPU resampling test or its stored results",
)
def test_two_generations_resample_after_ineligible_mappings(tmp_path):
    """Use real docking and prediction with an unavailable FEP route."""
    out = Path(os.getenv("LEADOPT_RESAMPLE_RESULT") or tmp_path / "run02").resolve()
    if os.getenv("LEADOPT_TEST_BOLTZ_RESAMPLE") != "1":
        _verify_resample(out)
        return
    inputs = tmp_path / "input"
    _inputs(inputs, _read(ROOT / "docker/dependencies.lock.json"))
    cfg = yaml.safe_load((ROOT / "examples/leadopt.boltz2.smoke.yaml").read_text())
    cfg["search"].update(
        max_generations=2, parents_per_generation=1, max_resamples_without_promotion=1
    )
    cfg["generation"].update(proposals_per_generation=64, proposals_per_parent=64)
    cfg["boltz2"]["candidates_per_parent"] = 4
    cfg["docking"]["shortlist_per_parent"] = 2
    cfg["resources"].update(gpu_count=4, boltz2_gpu_limit=4, rbfe_gpu_limit=4)
    config = inputs / "constraints.yaml"
    config.write_text(yaml.safe_dump(cfg))
    out.mkdir(parents=True, exist_ok=True)
    assert not any(out.iterdir())
    command = _docker_command(inputs, out, 4, no_route=True)
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode == 0, (result.stdout, result.stderr[-4000:])
    assert json.loads(result.stdout) == _read(out / "summary.json")
    _verify_resample(out)


def _verify_resample(out):
    summary = _read(out / "summary.json")
    for name, checksum in summary["output_sha256"].items():
        assert _digest(out / name) == checksum, name
    assert summary["status"] == "completed" and summary["generations_completed"] == 2
    assert summary["budget_used"]["rbfe_edges"] == 0
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    assert sum(e["stage"] == "boltz2_msa" and e.get("status") == "completed" for e in events) == 1
    assert not any(e["stage"] == "rbfe" for e in events)
    assert sum(e["stage"] == "boltz2" and e.get("status") == "completed" for e in events) == 4
    ranked = [e for e in events if e["stage"] == "boltz2_ranked"]
    assert all(e["scored"] == 4 and e["shortlisted"] == 2 for e in ranked)
    assert [(e["generation"], e["resample"]) for e in ranked] == [
        (1, False),
        (1, True),
        (2, False),
        (2, True),
    ]
    parent = "seed"
    for n in (1, 2):
        rows = _rows(out / f"generations/{n:04d}/all.csv")
        assert {r["parent_pose_id"] for r in rows} == {parent}
        for wave in (0, 1):
            scored = [r for r in rows if f"-r{wave}-" in r["batch_id"] and r["boltz2_rank"]]
            scored.sort(key=lambda r: (float(r["boltz2_affinity"]), int(r["docking_rank"])))
            assert [int(r["boltz2_rank"]) for r in scored] == [1, 2, 3, 4]
            assert [r["boltz2_reason"] for r in scored[2:]] == ["outside_shortlist"] * 2
        (parent,) = [r["pose_id"] for r in rows if r["is_template"] == "1"]
