"""Opt-in Docker test. This spends one full production RBFE edge on eight GPUs.

Set LEADOPT_TEST_GPU_RUN=1, LEADOPT_GPU_IMAGE to a locally built image and
LEADOPT_CUFEP_SOURCE to the cuFEP checkout containing the locked TYK2 inputs.
"""

import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[2]


def _read(path):
    return json.loads(path.read_text())


def _inputs(folder, lock):
    source = Path(os.environ["LEADOPT_CUFEP_SOURCE"])
    folder.mkdir()
    for name in ("protein.pdb", "ligands.sdf"):
        relative = f"examples/rbfe_tyk2/{name}"
        digest = hashlib.sha256((source / relative).read_bytes()).hexdigest()
        assert digest == lock["sha256"][relative], f"Unexpected TYK2 input: {relative}"
    data = source / "examples/rbfe_tyk2"
    shutil.copyfile(data / "protein.pdb", folder / "target.pdb")
    # Only the first 3D mol block. Keep the remaining ligands and experimental tags out.
    block, separator, _ = (data / "ligands.sdf").read_bytes().partition(b"\nM  END\n")
    assert separator and block.startswith(b"ejm_31\n") and b"$$$$" not in block
    (folder / "seed.sdf").write_bytes(block + separator + b"$$$$\n")
    shutil.copyfile(ROOT / "examples/leadopt.smoke.yaml", folder / "constraints.yaml")


def _verify_analysis(out, pose_id):
    (analysis,) = (out / "networks").glob("*/analysis.json")
    _verify_edge(analysis.parent, pose_id)


def _verify_edge(job, pose_id):
    analysis = job / "analysis.json"
    run = job / "map/cufep/runs/0001"
    summary = run / "summary.json"
    checked = {"summary_sha256": hashlib.sha256(summary.read_bytes()).hexdigest()}
    assert _read(analysis) == _read(job / "production.json") == checked
    (edge,) = _read(summary)["edges"]
    labels = _read(job / "map/common/manifest.json")["ligands"]
    assert {labels[edge[k]]["id"] for k in ("ligand_a", "ligand_b")} == {"seed", pose_id}
    assert math.isfinite(edge["ddg"]) and math.isfinite(edge["se"]) and edge["se"] > 0
    assert edge["ddg"] == pytest.approx(edge["complex_dg"] - edge["solvent_dg"])
    (repeat,) = edge["repeats"]
    assert repeat["repeat"] == 0
    for leg in ("complex", "solvent"):
        result = _read(run / "edges" / edge["edge"] / "repeat_0" / leg / "result.json")
        assert result["backend"] == repeat["backend"][leg] == "cupotential"
        assert result["n_states"] == repeat["windows"][leg] >= 2
        assert math.isfinite(result["delta_g"]) and math.isfinite(result["delta_g_error"])

    resolved = yaml.safe_load((run / "resolved_config.yaml").read_text())
    assert resolved["mapping"]["allow_partial_fused_rings"] is False
    sampling = resolved["sampling"]
    assert (sampling["equilibration_ns"], sampling["production_ns"], sampling["repeats"]) == (
        1,
        5,
        1,
    )
    schedule = resolved["lambda_schedule"]
    assert schedule["mode"] == "adaptive"
    assert schedule["adaptive"]["legs"] == "each"
    assert schedule["adaptive"]["initial_windows"] == 12


@pytest.mark.skipif(not os.getenv("LEADOPT_GPU_IMAGE"), reason="Needs the local GPU image")
def test_plot_cache_uses_the_configured_directory_for_an_arbitrary_uid():
    # Root build probes used to leave a read-only cache in the image. Matplotlib
    # silently switched to a different directory in each cuFEP subprocess.
    probe = """
import os
import tempfile
expected = os.environ["MPLCONFIGDIR"]
import matplotlib
cache = matplotlib.get_cachedir()
assert cache == expected, cache
tempfile.TemporaryFile(dir=cache).close()
"""
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--network=none",
            "--user",
            "37123:37123",
            "--entrypoint",
            "/usr/local/bin/cufep-python",
            os.environ["LEADOPT_GPU_IMAGE"],
            "-c",
            probe,
        ],
        check=True,
        timeout=90,
    )


@pytest.mark.skipif(
    os.environ.get("LEADOPT_TEST_GPU_RUN") != "1",
    reason="Set LEADOPT_TEST_GPU_RUN=1 to run a full TYK2 edge in the local GPU image",
)
def test_offline_docker_three_inputs_to_analyzed_tyk2_edge(tmp_path):
    image = os.environ["LEADOPT_GPU_IMAGE"]
    lock = _read(ROOT / "docker/dependencies.lock.json")
    inputs, results = tmp_path / "input", tmp_path / "results"
    _inputs(inputs, lock)
    results.mkdir()
    command = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--pull=never",
        "--network=none",
        "--gpus",
        "all",
        "--shm-size=16g",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-v",
        f"{inputs}:/input:ro",
        "-v",
        f"{results}:/results",
        image,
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
    log = tmp_path / "docker.stderr"
    with log.open("w") as stderr:
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
            check=False,
        )
    assert result.returncode == 0, (result.stdout, log.read_text()[-4000:])
    out = results / "run01"
    summary = json.loads(result.stdout)
    assert summary == _read(out / "summary.json")
    assert summary["status"] == "completed" and summary["generations_completed"] == 1
    assert summary["budget_used"]["rbfe_edges"] == 1
    assert 2 <= summary["budget_used"]["docking_evaluations"] <= 32
    assert _read(out / "versions.json")["dependencies"] == lock
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    completed = [e["stage"] for e in events if e.get("status") == "completed"]
    assert {"docking", "prepare", "rbfe", "analyze"} <= set(completed)
    (launch,) = [e for e in events if e["stage"] == "rbfe" and e.get("status") == "starting"]
    assert len(set(launch["logical_gpus"].values())) == 8
    with (out / "generations/0001/fep.csv").open(newline="") as stream:
        (endpoint,) = csv.DictReader(stream)
    assert endpoint["parent_pose_id"] == "seed"
    assert endpoint["smiles"] != summary["input_check"]["seed"]
    assert math.isfinite(float(endpoint["docking_score"]))
    _verify_analysis(out, endpoint["pose_id"])
    # A completed calculation can fail QC or predict weaker binding.
    assert summary["n_final"] == int(endpoint["is_final"])


@pytest.mark.skipif(
    not os.getenv("LEADOPT_CONTINUOUS_GPU_RESULT"), reason="Needs the five-generation TYK2 result"
)
def test_five_generation_result_keeps_docking_parents_and_actual_fep_anchors():
    """Read-only verification of the two-parent pilot, including empty FEP batches."""
    from rdkit import Chem

    from leadopt.chemistry.generate import canonical

    out = Path(os.environ["LEADOPT_CONTINUOUS_GPU_RESULT"])
    summary = _read(out / "summary.json")
    assert summary["status"] == "completed" and summary["stop_reason"] == "max_generations"
    assert summary["generations_completed"] == len(summary["generations"]) == 5
    for name, checksum in summary["output_sha256"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == checksum

    def rows(name):
        with (out / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    parents = {"seed"}
    all_rows = []
    measured = {}
    for n, stats in enumerate(summary["generations"], 1):
        assert stats["generation"] == n and stats["completed"]
        assert set(stats["parent_ids"]) == parents
        folder = f"generations/{n:04d}"
        group = rows(f"{folder}/all.csv")
        assert len(group) == stats["generated"] <= 24
        assert all(row["parent_pose_id"] in parents for row in group)
        assert all(row["docking_score"] or row["docking_reason"] for row in group)
        assert rows(f"{folder}/selected.csv") == [r for r in group if r["selected"] == "1"]
        fep = rows(f"{folder}/fep.csv")
        assert fep == [r for r in group if r["fep_executed"] == "1"]
        assert len(fep) == stats["new_edges"] <= stats["rbfe_edge_limit"] == 1
        if fep:
            (endpoint,) = fep
            assert endpoint["fep_origin"] == "seed"
            if n > 1:
                assert endpoint["parent_pose_id"] != "seed"
                assert not endpoint["ddg_vs_parent"] and not endpoint["se_vs_parent"]
            measured[n] = endpoint["pose_id"]
        selected = [r for r in group if r["is_template"] == "1"]
        assert all(r["control_score"] and r["docking_score"] for r in selected)
        parents = {r["pose_id"] for r in selected}
        assert len(parents) == stats["templates"] == 2
        all_rows.extend(group)
    assert all_rows == rows("compounds.csv")
    assert len(measured) == summary["budget_used"]["rbfe_edges"] == len(rows("edges.csv"))
    assert 1 in measured and max(measured) > 1
    for generation, pose_id in measured.items():
        (analysis,) = (out / "networks").glob(f"g{generation:04d}-*/analysis.json")
        _verify_edge(analysis.parent, pose_id)
    ranked = rows("recommended.csv")
    assert len(ranked) == summary["n_recommended"] == 10
    assert len(rows("final.csv")) == summary["n_final"] == 0 and summary["best"] is None
    assert ranked[0]["pose_id"] == summary["best_recommended"]["pose_id"]
    poses = Chem.SDMolSupplier(str(out / "recommended.sdf"), removeHs=False)
    for row, mol in zip(ranked, poses, strict=True):
        assert mol.GetProp("pose_id") == row["pose_id"]
        assert canonical(mol) == row["smiles"]
