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


def _publish(out, records, fit, poses, *, schema_version=2, boltz2=False):
    result = finish_generation(
        out,
        1,
        records,
        previous={},
        fit=fit,
        config=Config(schema_version=schema_version, properties={}, boltz2={"enabled": boltz2}),
    )
    run = {
        "result": result,
        "history": {1: result.records},
        "fit": fit,
        "poses": poses,
        "edges": [],
        "schema_version": schema_version,
        "boltz2": boltz2,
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
    assert "boltz2_rank" not in template and "docking_rank" not in template
    assert template["selection_evidence_origin"] == "docking"
    assert template["selection_ddg"] == template["selection_se"] == ""
    assert float(template["control_score"]) == -7
    assert template["rbfe_improvement_confirmed"] == template["fep_executed"] == "0"
    assert template["parent_improvement_confirmed"] == template["seed_improvement_confirmed"] == "0"
    assert template["selection_seed_ddg"] == template["selection_seed_se"] == ""
    assert template["selection_seed_bound_kcal_mol"] == ""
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
    assert row["selection_evidence_origin"] == "docking"
    assert row["selection_ddg"] is row["selection_se"] is None


@pytest.mark.parametrize("ddg,reason", [(-3.0, "rbfe_favorable"), (7.56, "rbfe_unfavorable")])
def test_seed_evidence_survives_later_parent_connection(tmp_path, docking_only, ddg, reason):
    child = replace(
        docking_only,
        candidate=replace(docking_only.candidate, parent_pose_id="unmeasured", generation=2),
        fep_attempt_ids=("new",),
        fep_path=("seed", "bridge", "A"),
        fep_origin="bridge",
        reused_ids=("paid",),
        fep_reused=True,
        fep_reason="",
    )
    observations = [
        Observation("paid", "seed", "bridge", 0.1, 0.06, "p"),
        Observation("new", "bridge", "A", ddg - 0.1, 0.08, "p"),
    ]
    config = Config(schema_version=2, properties={})
    fit = fit_network("seed", observations, protocol="p")
    history = {1: ()}
    result = finish_generation(tmp_path, 2, [child], previous=history, fit=fit, config=config)
    (row,) = _rows(result.files[2]["selected"])
    assert row["selection_reason"] == reason
    assert row["selection_evidence_origin"] == "seed" and row["fep_origin"] == "bridge"
    assert float(row["selection_ddg"]) == pytest.approx(ddg)
    assert float(row["selection_se"]) == pytest.approx(0.1)
    assert row["promotion_ddg_vs_parent"] == row["promotion_se_vs_parent"] == ""
    assert row["rbfe_improvement_confirmed"] == "0"
    assert row["parent_improvement_confirmed"] == "0"
    assert row["seed_improvement_confirmed"] == row["is_final"] == str(int(ddg < 0))
    assert row["selection_seed_ddg"] == row["selection_ddg"]
    assert row["selection_seed_se"] == row["selection_se"]
    assert float(row["selection_seed_bound_kcal_mol"]) == pytest.approx(ddg + 0.1)

    history[2] = result.records
    observations.append(Observation("other", "seed", "unmeasured", 2 * ddg, 0.1, "p"))
    revised = fit_network("seed", observations, protocol="p")
    updated = finish_generation(tmp_path, 3, [], previous=history, fit=revised, config=config)
    publish(
        tmp_path,
        result=updated,
        history=history,
        fit=revised,
        edges=[],
        poses={"A": child.candidate.mol},
        schema_version=2,
    )
    (template,) = _rows(tmp_path / "templates.csv")
    assert float(template["ddg_vs_parent"]) == pytest.approx(-ddg)
    assert template["selection_reason"] == reason
    assert template["selection_evidence_origin"] == "seed"
    assert (
        template["promotion_ddg_vs_parent"] == "" and template["rbfe_improvement_confirmed"] == "0"
    )
    (proposal,) = json.loads((tmp_path / "lineage.json").read_text())["proposals"]
    assert proposal["selection_evidence_origin"] == "seed"
    assert proposal["selection_ddg"] == pytest.approx(ddg)
    assert proposal["selection_se"] == pytest.approx(0.1)
    assert proposal["parent_improvement_confirmed"] is False
    assert proposal["seed_improvement_confirmed"] is (ddg < 0)
    assert proposal["selection_seed_bound_kcal_mol"] == pytest.approx(ddg + 0.1)
    (mol,) = Chem.SDMolSupplier(str(tmp_path / "recommended.sdf"), removeHs=False)
    assert mol.GetProp("selection_evidence_origin") == "seed"
    assert float(mol.GetProp("selection_ddg")) == pytest.approx(ddg)
    assert not mol.HasProp("promotion_ddg_vs_parent")
    assert mol.GetProp("seed_improvement_confirmed") == row["seed_improvement_confirmed"]
    assert mol.GetProp("selection_seed_bound_kcal_mol") == row["selection_seed_bound_kcal_mol"]


@pytest.mark.parametrize(
    "parent_ddg,step,origin,parent_pass,seed_pass",
    [
        (-2.5, 0.15, "parent", False, True),
        (-2.5, 0.0, "docking", False, True),
        (2.0, -0.8, "parent", True, False),
        (-0.5, -0.4, "parent", False, False),
    ],
)
def test_seed_rank_and_flags_retain_their_own_reference(
    tmp_path, docking_only, parent_ddg, step, origin, parent_pass, seed_pass
):
    child = replace(
        docking_only,
        candidate=replace(docking_only.candidate, parent_pose_id="B", generation=2),
        fep_attempt_ids=("new",),
        fep_reason="",
    )
    fit = fit_network(
        "seed",
        [
            Observation("paid", "seed", "B", parent_ddg, 0.06, "p"),
            Observation("new", "B", "A", step, 0.08, "p"),
        ],
        protocol="p",
    )
    config = Config(
        properties={},
        rbfe={
            "uncertainty_multiplier": 2,
            "min_gain_vs_parent_kcal_mol": 0.24,
            "min_gain_vs_seed_kcal_mol": 0.7,
        },
    )
    result = finish_generation(tmp_path, 2, [child], previous={1: ()}, fit=fit, config=config)
    (row,) = _rows(result.files[2]["selected"])
    assert row["selection_evidence_origin"] == origin
    assert row["parent_improvement_confirmed"] == row["rbfe_improvement_confirmed"]
    assert row["parent_improvement_confirmed"] == str(int(parent_pass))
    assert row["seed_improvement_confirmed"] == str(int(seed_pass))
    assert float(row["selection_seed_ddg"]) == pytest.approx(parent_ddg + step)
    assert float(row["selection_seed_se"]) == pytest.approx(0.1)
    if origin == "docking":
        assert row["selection_seed_bound_kcal_mol"] == row["selection_ddg"] == ""
    else:
        assert float(row["selection_ddg"]) == pytest.approx(step)
        assert float(row["selection_seed_bound_kcal_mol"]) == pytest.approx(parent_ddg + step + 0.2)


def test_measured_seed_loss_cannot_be_relabelled_as_docking(tmp_path, docking_only):
    child = replace(
        docking_only,
        candidate=replace(docking_only.candidate, parent_pose_id="open", generation=2),
        fep_attempt_ids=("edge",),
        fep_reason="",
    )
    fit = fit_network("seed", [Observation("edge", "seed", "A", 7.56, 0.17, "p")], protocol="p")
    config = Config(properties={})
    result = finish_generation(tmp_path, 2, [child], previous={1: ()}, fit=fit, config=config)
    edited = replace(
        result.records[0],
        selection_reason="docking_rank",
        selection_evidence_origin="docking",
        selection_ddg=None,
        selection_se=None,
        selection_seed_bound_kcal_mol=None,
    )
    with pytest.raises(ValueError, match="evidence"):
        write_generation_csv(tmp_path, 2, [edited], fit=fit, config=config, final_pose_ids=set())


def test_seed_gain_does_not_depend_on_property_compliance_or_parent_threshold(
    tmp_path, docking_only
):
    child = replace(docking_only, fep_attempt_ids=("edge",), fep_reason="")
    fit = fit_network("seed", [Observation("edge", "seed", "A", -0.8, 0.2, "p")], protocol="p")
    config = Config(
        rbfe={"min_gain_vs_parent_kcal_mol": 1.0},
        properties={"mw": {"final": [0, 300], "target": [0, 300], "weight": 1, "scale": 50}},
    )
    result = finish_generation(tmp_path, 1, [child], previous={}, fit=fit, config=config)
    (row,) = _rows(result.files[1]["fep"])
    assert "property:mw" in json.loads(row["final_failures"])
    assert row["is_final"] == row["parent_improvement_confirmed"] == "0"
    assert row["seed_improvement_confirmed"] == "1"


@pytest.mark.parametrize("ddg,origin", [(0.0, "docking"), (1.0, "parent")])
def test_rerank_clears_selection_and_preserves_zero_parent_measurement(
    tmp_path, docking_only, ddg, origin
):
    row = replace(docking_only, fep_attempt_ids=("edge",), fep_reason="")
    fit = fit_network("seed", [Observation("edge", "seed", "A", ddg, 0.2, "p")], protocol="p")
    config = Config(schema_version=2, properties={})
    result = finish_generation(tmp_path, 1, [row], previous={}, fit=fit, config=config)
    (selected,) = result.records
    assert selected.selection_evidence_origin == origin
    assert selected.promotion_ddg == ddg
    assert selected.selection_seed_ddg == ddg
    if ddg == 0.0:
        assert selected.selection_ddg is selected.selection_se is None
    reranked = finish_generation(
        tmp_path, 1, [replace(selected, control_score=None)], previous={}, fit=fit, config=config
    )
    assert reranked.records == (replace(row, control_score=None),)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"control_score": None}, "control"),
        ({"helper_attempt_ids": ("bridge",)}, "intermediate"),
        ({"rbfe_improvement_confirmed": True}, "evidence"),
        ({"fep_attempt_ids": ("a",), "rbfe_improvement_confirmed": True}, "evidence"),
        ({"fep_attempt_ids": ("a",), "promotion_se": 0.1}, "evidence"),
        ({"fep_attempt_ids": ("a",), "fep_path": ("seed", "A"), "fep_origin": "B"}, "origin"),
        ({"selection_evidence_origin": "seed"}, "evidence"),
        ({"selection_ddg": 1.0, "selection_se": 0.2}, "evidence"),
    ],
)
def test_invalid_exploratory_provenance_cannot_be_selected(
    tmp_path, docking_only, changes, message
):
    selected = replace(
        docking_only,
        is_template=True,
        selection_rank=1,
        selection_reason="docking_rank",
        selection_evidence_origin="docking",
    )
    row = replace(selected, **changes)
    with pytest.raises(ValueError, match=message):
        write_generation_csv(
            tmp_path,
            1,
            [row],
            fit=fit_network("seed", [], protocol="p"),
            config=Config(schema_version=2),
            final_pose_ids=set(),
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"selection_evidence_origin": "seed"},
        {"selection_evidence_origin": "docking"},
        {"selection_ddg": -1.5},
        {"selection_ddg": float("nan")},
        {"selection_se": 0.0},
        {"selection_se": None},
        {"selection_se": 0.5},
        {"selection_seed_ddg": None},
        {"selection_seed_se": 0.0},
        {"selection_seed_bound_kcal_mol": -0.8},
        {"selection_seed_bound_kcal_mol": None},
        {"seed_improvement_confirmed": False},
    ],
)
def test_selection_snapshot_must_match_available_parent(tmp_path, docking_only, changes):
    fit = fit_network("seed", [Observation("edge", "seed", "A", -0.8, 0.2, "p")], protocol="p")
    row = replace(docking_only, fep_attempt_ids=("edge",), fep_reason="")
    config = Config(schema_version=2, properties={})
    result = finish_generation(tmp_path, 1, [row], previous={}, fit=fit, config=config)
    with pytest.raises(ValueError, match="evidence"):
        write_generation_csv(
            tmp_path,
            1,
            [replace(result.records[0], **changes)],
            fit=fit,
            config=config,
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
    assert rec["selection_evidence_origin"] == "parent"
    assert float(rec["selection_ddg"]) == pytest.approx(-0.8)
    assert float(rec["selection_se"]) == pytest.approx(0.2)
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
    _check_tampering(tmp_path, run, column, value)


@pytest.mark.parametrize(
    "column,value",
    [
        ("selection_evidence_origin", "seed"),
        ("selection_ddg", "-1"),
        ("selection_se", "0.1"),
        ("selection_seed_ddg", "-1"),
        ("selection_seed_se", "0.1"),
        ("selection_seed_bound_kcal_mol", "-0.9"),
        ("parent_improvement_confirmed", "1"),
        ("seed_improvement_confirmed", "1"),
    ],
)
def test_altered_selection_cannot_be_published(tmp_path, docking_only, column, value):
    run = _publish(
        tmp_path,
        [docking_only],
        fit_network("seed", [], protocol="p"),
        {"A": docking_only.candidate.mol},
    )
    _check_tampering(tmp_path, run, column, value)


def _check_tampering(tmp_path, run, column, value):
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


@pytest.fixture
def predicted(docking_only):
    return replace(
        docking_only,
        docking_rank=24,
        boltz2_affinity=-1.125,
        boltz2_probability=0.97,
        boltz2_ligand_iptm=0.64,
        boltz2_confidence=0.80,
        boltz2_rank=12,
        fep_reason="",
    )


def test_boltz2_and_fep_evidence_are_separate_in_all_views(tmp_path, predicted):
    endpoint = replace(predicted, fep_attempt_ids=("new",))
    fit = fit_network("seed", [Observation("new", "seed", "A", -0.8, 0.1, "p")], protocol="p")
    run = _publish(tmp_path, [endpoint], fit, {"A": endpoint.candidate.mol}, boltz2=True)
    files = run["result"].files[1]
    (row,) = _rows(files["all"])
    assert _rows(files["fep"]) == _rows(files["selected"]) == [row]
    assert _rows(tmp_path / "compounds.csv") == _rows(tmp_path / "templates.csv") == [row]
    assert row["docking_rank"] == "24" and row["boltz2_rank"] == "12"
    assert row["boltz2_affinity"] == "-1.125" and row["boltz2_probability"] == "0.97"
    assert row["boltz2_ligand_iptm"] == "0.64" and row["boltz2_confidence"] == "0.8"
    assert float(row["ddg_vs_seed"]) == pytest.approx(-0.8)
    for name in ("recommended", "final"):
        (ranked,) = _rows(tmp_path / f"{name}.csv")
        assert {k: ranked[k] for k in row} == row
    (proposal,) = json.loads((tmp_path / "lineage.json").read_text())["proposals"]
    assert proposal["boltz2_rank"] == 12 and proposal["boltz2_probability"] == 0.97
    _check_tampering(tmp_path, run, "boltz2_affinity", "-1.25")


@pytest.mark.parametrize("reason", ["not_shortlisted", "prediction_failed"])
def test_missing_boltz2_prediction_does_not_remove_exploratory_template(
    tmp_path, docking_only, reason
):
    initial_rank = 1 if reason == "prediction_failed" else None
    row = replace(docking_only, docking_rank=initial_rank, boltz2_reason=reason)
    fit = fit_network("seed", [], protocol="p")
    _publish(tmp_path, [row], fit, {}, boltz2=True)
    (saved,) = _rows(tmp_path / "templates.csv")
    assert saved["boltz2_rank"] == saved["boltz2_affinity"] == ""
    assert saved["boltz2_reason"] == reason
    assert saved["selection_evidence_origin"] == "docking" and not _rows(tmp_path / "final.csv")


@pytest.mark.parametrize(
    "fields",
    [
        {"boltz2_rank": None},
        {"boltz2_rank": 13},
        {"docking_rank": 25},
        {"docking_rank": None},
        {"boltz2_affinity": float("nan")},
        {"boltz2_probability": 1.1},
        {"boltz2_ligand_iptm": None},
    ],
)
def test_fep_endpoint_requires_successful_boltz2_shortlist(tmp_path, predicted, fields):
    row = replace(predicted, fep_attempt_ids=("a",), **fields)
    with pytest.raises(ValueError, match="Boltz-2"):
        _publish(tmp_path, [row], fit_network("seed", [], protocol="p"), {}, boltz2=True)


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
    assert rec["parent_improvement_confirmed"] == rec["seed_improvement_confirmed"] == "1"
    assert float(rec["selection_seed_ddg"]) == pytest.approx(-0.7)
    assert float(rec["selection_seed_bound_kcal_mol"]) == pytest.approx(-0.7 + 0.02**0.5)
    assert rec["seed_bound_kcal_mol"] == ""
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
