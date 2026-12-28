"""Exploratory parents and recommendations carry no invented FEP evidence."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from test_run import _invoke, _rows
from test_run import example as example  # noqa: PLC0414

from leadopt import search
from leadopt.artifacts import publish
from leadopt.config import Config
from leadopt.generation import finish_generation
from leadopt.generation_csv import GenerationRecord, write_generation_csv
from leadopt.network import Observation, fit_network
from leadopt.selection import Candidate


@pytest.fixture
def docking_only():
    sdf = Path(__file__).parents[1] / "fixtures/tyk2/ligands.sdf"
    mol = Chem.SDMolSupplier(str(sdf), removeHs=False)[1]
    return GenerationRecord(
        Candidate("structure", "A", "seed", 1, "line", mol),
        "proposal",
        "batch",
        -8.0,
        control_score=-7.0,
        fep_reason="not_shortlisted",
    )


def _publish(out, records, fit, poses, *, schema_version=2):
    result = finish_generation(
        out,
        1,
        records,
        previous={},
        fit=fit,
        config=Config(schema_version=schema_version, properties={}),
    )
    run = {
        "result": result,
        "history": {1: result.records},
        "fit": fit,
        "poses": poses,
        "edges": [],
        "schema_version": schema_version,
    }
    publish(out, **run)
    return run


def test_docking_only_template_is_recommended_but_never_an_rbfe_result(tmp_path, docking_only):
    fit = fit_network("seed", [], protocol="p")
    _publish(tmp_path, [docking_only], fit, {})
    folder = tmp_path / "generations/0001"
    (template,) = _rows(folder / "selected.csv")
    assert _rows(tmp_path / "templates.csv") == [template]
    assert not _rows(folder / "fep.csv") and not _rows(tmp_path / "final.csv")
    assert (tmp_path / "final.sdf").read_bytes() == b""
    assert template["selection_rank"] == "1" and template["selection_reason"] == "docking_rank"
    assert float(template["control_score"]) == -7
    assert template["rbfe_improvement_confirmed"] == template["fep_executed"] == "0"
    assert template["ddg_vs_seed"] == template["promotion_se_vs_parent"] == ""
    (rec,) = _rows(tmp_path / "recommended.csv")
    assert rec["rank"] == "1" and rec["seed_bound_kcal_mol"] == ""
    assert rec["recommendation_reason"] == "docking_rank"
    (saved,) = Chem.SDMolSupplier(str(tmp_path / "recommended.sdf"), removeHs=False)
    assert saved.GetProp("pose_id") == rec["pose_id"] == "A"
    assert not saved.HasProp("seed_bound_kcal_mol")
    assert not saved.HasProp("r_exp_dg")
    np.testing.assert_allclose(
        saved.GetConformer().GetPositions(),
        docking_only.candidate.mol.GetConformer().GetPositions(),
        rtol=0,
        atol=5.1e-5,
    )
    graph = json.loads((tmp_path / "lineage.json").read_text())
    assert graph["recommended_pose_ids"] == ["A"] and graph["final_pose_ids"] == []
    (row,) = graph["proposals"]
    assert row["selection_rank"] == 1 and row["rbfe_improvement_confirmed"] is False


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"control_score": None}, "control"),
        ({"helper_attempt_ids": ("bridge",)}, "intermediate"),
        ({"rbfe_improvement_confirmed": True}, "evidence"),
        ({"fep_attempt_ids": ("a",), "rbfe_improvement_confirmed": True}, "evidence"),
        ({"fep_attempt_ids": ("a",), "promotion_se": 0.1}, "evidence"),
        ({"fep_attempt_ids": ("a",), "fep_path": ("seed", "A"), "fep_origin": "B"}, "origin"),
    ],
)
def test_invalid_exploratory_provenance_cannot_be_selected(
    tmp_path, docking_only, changes, message
):
    row = replace(
        docking_only, is_template=True, selection_rank=1, selection_reason="docking_rank", **changes
    )
    with pytest.raises(ValueError, match=message):
        write_generation_csv(
            tmp_path,
            1,
            [row],
            fit=fit_network("seed", [], protocol="p"),
            config=Config(schema_version=2),
            final_pose_ids=set(),
        )


def test_recommendation_and_final_use_their_own_rank_and_verify_identity(tmp_path, docking_only):
    fit = fit_network("seed", [Observation("edge", "seed", "A", -0.8, 0.2, "p")], protocol="p")
    admitted = replace(
        docking_only,
        fep_attempt_ids=("edge",),
        fep_origin="seed",
        fep_path=("seed", "A"),
        fep_reason="",
    )
    poses = {"A": admitted.candidate.mol}
    run = _publish(tmp_path, [admitted], fit, poses)
    (rec,) = _rows(tmp_path / "recommended.csv")
    (final,) = _rows(tmp_path / "final.csv")
    assert rec["rbfe_improvement_confirmed"] == "1" and rec["fep_origin"] == "seed"
    assert {key: rec[key] for key in final} == final
    assert rec["recommendation_reason"] == "rbfe_favorable"
    assert float(rec["seed_bound_kcal_mol"]) == pytest.approx(-0.6)
    del poses["A"]
    with pytest.raises(ValueError, match="Missing verified"):
        publish(tmp_path, **run)


@pytest.mark.parametrize("version,ddg", [(1, -0.8), (2, -0.8), (2, 0.8)])
def test_same_structure_at_a_different_position_cannot_replace_a_ranked_pose(
    tmp_path, docking_only, version, ddg
):
    fit = fit_network("seed", [Observation("edge", "seed", "A", ddg, 0.2, "p")], protocol="p")
    row = replace(
        docking_only,
        fep_attempt_ids=("edge",),
        fep_path=("seed", "A"),
        fep_origin="seed",
        fep_reason="",
    )
    run = _publish(tmp_path, [row], fit, {"A": row.candidate.mol}, schema_version=version)
    filename = "final.sdf" if ddg < 0 else "recommended.sdf"
    original = (tmp_path / filename).read_bytes()
    displaced = Chem.Mol(row.candidate.mol)
    conf = displaced.GetConformer()
    for i, (x, y, z) in enumerate(conf.GetPositions()):
        conf.SetAtomPosition(i, (x + 35, y, z))
    run["poses"]["A"] = displaced
    with pytest.raises(ValueError, match="pose|coordinates"):
        publish(tmp_path, **run)
    assert (tmp_path / filename).read_bytes() == original


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize(
    "column,value",
    [
        ("fep_path", '["wrong","A"]'),
        ("fep_attempt_ids", '["unrelated"]'),
        ("fep_reused_ids", '["other"]'),
        ("fep_reused", "0"),
        ("fep_executed", "0"),
        ("fep_reason", "few_samples"),
        ("direct_mapping_reason", "mismatch"),
        ("mapping_rescued", "1"),
    ],
)
def test_altered_generation_route_cannot_enter_cross_generation_outputs(
    tmp_path, docking_only, version, column, value
):
    fit = fit_network(
        "seed",
        [
            Observation("prior", "seed", "B", 0.2, 0.1, "p"),
            Observation("new", "B", "A", -1, 0.1, "p"),
        ],
        protocol="p",
    )
    row = replace(
        docking_only,
        fep_attempt_ids=("new",),
        fep_path=("seed", "B", "A"),
        fep_origin="B",
        fep_reused=True,
        reused_ids=("prior",),
        fep_reason="",
    )
    run = _publish(tmp_path, [row], fit, {"A": row.candidate.mol}, schema_version=version)
    original = (tmp_path / "lineage.json").read_bytes()
    table = run["result"].files[1]["all"]
    (data,) = _rows(table)
    data[column] = value
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, tuple(data))
        writer.writeheader()
        writer.writerow(data)
    with pytest.raises(ValueError, match="mismatch"):
        publish(tmp_path, **run)
    assert (tmp_path / "lineage.json").read_bytes() == original


def test_recommendation_tracks_latest_evidence_while_selection_stays_historical(
    tmp_path, docking_only
):
    parent = replace(
        docking_only,
        fep_attempt_ids=("new",),
        fep_path=("seed", "bridge", "A"),
        fep_origin="bridge",
        reused_ids=("prior",),
        fep_reused=True,
        fep_reason="",
    )
    prior = Observation("prior", "seed", "bridge", 0.1, 0.1, "p")
    new = Observation("new", "bridge", "A", -0.8, 0.1, "p")
    fit = fit_network("seed", [prior, new], protocol="p")
    run = _publish(tmp_path, [parent], fit, {"A": parent.candidate.mol})
    revised = fit_network(
        "seed", [prior, new, Observation("other", "seed", "A", 2.0, 0.1, "p")], protocol="p"
    )
    updated = finish_generation(
        tmp_path,
        2,
        [],
        previous=run["history"],
        fit=revised,
        config=Config(schema_version=2, properties={}),
    )
    publish(tmp_path, **{**run, "fit": revised, "result": updated})
    (rec,) = _rows(tmp_path / "recommended.csv")
    assert rec["fep_origin"] == "bridge" and rec["parent_pose_id"] == "seed"
    assert rec["selection_reason"] == "rbfe_favorable" and rec["rbfe_improvement_confirmed"] == "1"
    assert float(rec["promotion_ddg_vs_parent"]) == pytest.approx(-0.7)
    assert rec["recommendation_reason"] == "docking_rank" and rec["ddg_vs_seed"] == ""
    assert rec["seed_qc"] == "pending" and rec["is_final"] == "0"
    assert not _rows(tmp_path / "final.csv")


def test_changed_recommended_pose_score_does_not_replace_valid_result(tmp_path, docking_only):
    run = _publish(tmp_path, [docking_only], fit_network("seed", [], protocol="p"), {})
    original = (tmp_path / "recommended.csv").read_bytes()
    table = run["result"].files[1]["all"]
    (row,) = _rows(table)
    row["docking_score"] = "-123"
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, tuple(row))
        writer.writeheader()
        writer.writerow(row)
    with pytest.raises(ValueError, match="mismatch"):
        publish(tmp_path, **run)
    assert (tmp_path / "recommended.csv").read_bytes() == original


def test_cli_keeps_recommendations_distinct_and_protects_them_on_resume(
    example, capsys, monkeypatch
):
    monkeypatch.setattr(search.native, "plan", lambda *a, **kw: None)
    text = example.config.read_text().replace("schema_version: 1", "schema_version: 2")
    example.config.write_text(text.replace("max_generations: 2", "max_generations: 1"))
    result = _invoke(example.argv, capsys)
    assert result["n_recommended"] == 1 and result["n_final"] == 0 and result["best"] is None
    top = result["best_recommended"]
    assert top["ddg_vs_seed"] is None and top["se_vs_seed"] is None
    assert top["pose_id"] == _rows(example.out / "recommended.csv")[0]["pose_id"]
    for filename in ("recommended.csv", "recommended.sdf"):
        assert filename in result["output_sha256"] and filename in result["artifacts"]
    assert _invoke([*example.argv, "--resume"], capsys) == result
    (example.out / "recommended.sdf").write_bytes(b"")
    rejected = _invoke([*example.argv, "--resume"], capsys, expected=2)
    assert "recommended.sdf" in rejected["error"]
