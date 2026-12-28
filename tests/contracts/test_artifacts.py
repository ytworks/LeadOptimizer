"""Cross-generation CSV, lineage and SDF consistency from a synthetic RBFE fit."""

import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from leadopt.artifacts import publish
from leadopt.config import Config
from leadopt.generation import finish_generation
from leadopt.generation_csv import GenerationRecord
from leadopt.network import Observation, fit_network
from leadopt.selection import Candidate

SDF = Path(__file__).parents[1] / "fixtures" / "tyk2" / "ligands.sdf"


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture
def run(tmp_path):
    config = Config(schema_version=1, properties={})
    poses = dict(zip("PAB", Chem.SDMolSupplier(str(SDF), removeHs=False), strict=True))
    obs = [
        Observation("PI", "P", "I", 0.4, 0.1, "v1"),
        Observation("IA", "I", "A", -1.2, 0.2, "v1"),
        Observation("AB", "A", "B", -0.5, 0.1, "v1"),
    ]
    first = finish_generation(
        tmp_path,
        1,
        [
            GenerationRecord(
                Candidate("sA", "A", "P", 1, "A", poses["A"]),
                "a",
                "first",
                -7.2,
                fep_attempt_ids=("PI", "IA"),
            ),
            GenerationRecord(
                Candidate("sX", "", "P", 1, "X", Chem.MolFromSmiles("CCC")),
                "x",
                "first",
                None,
                "clash",
            ),
        ],
        previous={},
        fit=fit_network("P", obs[:2], protocol="v1"),
        config=config,
    )
    fit = fit_network("P", obs, protocol="v1")
    second = finish_generation(
        tmp_path,
        2,
        [
            GenerationRecord(
                Candidate("sB", "B", "A", 2, "A", poses["B"]),
                "b",
                "second",
                -6.4,
                fep_attempt_ids=("AB",),
            ),
        ],
        previous={1: first.records},
        fit=fit,
        config=config,
    )
    edges = [dict(asdict(e), generation=1 if e.a != "A" else 2) for e in obs]
    edges.append(
        {
            "calculation_id": "failed",
            "generation": 2,
            "a": "B",
            "b": "Y",
            "reason": "missing_leg",
            "ddg": float("nan"),
        }
    )
    return {
        "result": second,
        "history": {1: first.records, 2: second.records},
        "fit": fit,
        "poses": poses,
        "edges": edges,
    }


def test_generation_rollup_and_verified_poses_follow_latest_ranking(tmp_path, run):
    files = publish(tmp_path, **run)
    expected = {
        "compounds.csv",
        "templates.csv",
        "final.csv",
        "final.sdf",
        "lineage.json",
        "edges.csv",
    }
    assert files == {name: name for name in expected}
    assert [r["structure_id"] for r in rows(tmp_path / "compounds.csv")] == ["sA", "sX", "sB"]
    assert [r["structure_id"] for r in rows(tmp_path / "templates.csv")] == ["sA", "sB"]
    finals = rows(tmp_path / "final.csv")
    assert [r["pose_id"] for r in finals] == ["B", "A"]
    assert float(finals[0]["ddg_vs_seed"]) == pytest.approx(-1.3)
    assert float(finals[0]["se_vs_parent"]) == pytest.approx(0.1)
    assert float(finals[0]["seed_bound_kcal_mol"]) == pytest.approx(-1.3 + 0.06**0.5)
    saved = Chem.SDMolSupplier(str(tmp_path / "final.sdf"), removeHs=False)
    for mol, row in zip(saved, finals, strict=True):
        assert mol.GetProp("_Name") == row["structure_id"]
        assert not mol.HasProp("r_exp_dg")
        for key in ("pose_id", "smiles", "mw", "seed_qc", "se_vs_seed", "ddg_vs_parent", "rank"):
            assert mol.GetProp(key) == row[key]
        pose = run["poses"][row["pose_id"]]
        np.testing.assert_allclose(
            mol.GetConformer().GetPositions(),
            pose.GetConformer().GetPositions(),
            atol=5.1e-5,
            rtol=0,
        )
        assert pose.HasProp("r_exp_dg")
    lineage = json.loads((tmp_path / "lineage.json").read_text())
    assert lineage["seed_pose_id"] == "P"
    assert lineage["final_pose_ids"] == ["B", "A"]
    assert lineage["proposals"][0]["fep_attempt_ids"] == ["PI", "IA"]
    assert lineage["proposals"][-1]["parent_pose_id"] == "A"
    graph = {e["calculation_id"]: e for e in rows(tmp_path / "edges.csv")}
    assert graph["PI"]["b"] == graph["IA"]["a"] == "I"
    assert graph["failed"]["ddg"] == graph["failed"]["se"] == ""
    assert graph["failed"]["reason"] == "missing_leg"


def test_republication_is_stable_and_missing_pose_keeps_prior_artifacts(tmp_path, run):
    files = publish(tmp_path, **run)
    before = {name: (tmp_path / name).read_bytes() for name in files}
    run["edges"].reverse()
    publish(tmp_path, **run)
    assert before == {name: (tmp_path / name).read_bytes() for name in files}
    run["poses"]["A"] = run["poses"]["B"]
    with pytest.raises(ValueError, match="inconsistent structure"):
        publish(tmp_path, **run)
    del run["poses"]["A"]
    with pytest.raises(ValueError, match="Missing verified"):
        publish(tmp_path, **run)
    assert before == {name: (tmp_path / name).read_bytes() for name in files}


def test_empty_run_replaces_previous_outputs_with_headers_and_no_molecules(tmp_path, run):
    publish(tmp_path, **run)
    publish(
        tmp_path,
        result=None,
        history={},
        fit=fit_network("P", [], protocol="v1"),
        poses={},
        edges=[],
    )
    for name in ("compounds", "templates", "final", "edges"):
        path = tmp_path / f"{name}.csv"
        assert path.read_text().strip() and not rows(path)
    assert (tmp_path / "final.sdf").read_bytes() == b""
    assert json.loads((tmp_path / "lineage.json").read_text())["proposals"] == []


def test_outdated_rbfe_columns_are_not_paired_with_a_verified_pose(tmp_path, run):
    path = run["result"].files[1]["all"]
    altered = rows(path)
    altered[0]["ddg_vs_seed"] = "-123"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(altered[0]))
        writer.writeheader()
        writer.writerows(altered)
    with pytest.raises(ValueError, match="RBFE evidence mismatch"):
        publish(tmp_path, **run)
    assert not (tmp_path / "final.sdf").exists()
