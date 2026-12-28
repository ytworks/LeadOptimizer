"""Keep generation origins separate from the comparison pose in every report."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest
from rdkit import Chem

from leadopt.artifacts import publish
from leadopt.config import Config
from leadopt.generation import finish_generation
from leadopt.generation_csv import GenerationRecord, outside_neighborhood
from leadopt.network import Observation, fit_network
from leadopt.selection import Candidate
from leadopt.shortlist import shortlist


def _rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize("schema_version", [1, 2])
def test_seed_identity_reaches_each_view_and_does_not_become_the_comparison_parent(
    tmp_path, schema_version
):
    sdf = Path(__file__).parents[1] / "fixtures/tyk2/ligands.sdf"
    pose = Chem.SDMolSupplier(str(sdf), removeHs=False)[1]
    direct = GenerationRecord(
        Candidate("sA", "A", "P", 1, "sA", pose),
        "a",
        "batch",
        -7.2,
        fep_attempt_ids=("PA",),
        control_score=-6.1,
        generation_seed_id="B1",
        generation_seed_smiles=Chem.MolToSmiles(Chem.RemoveHs(pose)),
        generation_seed_type="biohop",
        is_biohop_product=True,
        biohop_rule_ids=("R1", "R1"),
        biohop_atom_indices=((0, 1), (5, 6)),
        biohop_reference_ids=(("X", "Y"), ("X", "Y")),
        parent_tanimoto=0.7,
        generator="biohop",
    )
    child = replace(
        direct,
        candidate=Candidate("sB", "", "P", 1, "sB", Chem.MolFromSmiles("CCBr")),
        proposal_id="b",
        is_biohop_product=False,
        generator="rdkit_local",
        docking_score=None,
        docking_reason="predock_filtered",
        filter_reasons=("bromine",),
        fep_attempt_ids=(),
    )
    fit = fit_network("P", [Observation("PA", "P", "A", -0.8, 0.1, "v1")], protocol="v1")
    result = finish_generation(
        tmp_path,
        1,
        [direct, child],
        previous={},
        fit=fit,
        config=Config(schema_version=schema_version, properties={}, biohop={"enabled": True}),
    )
    run = {
        "result": result,
        "history": {1: result.records},
        "fit": fit,
        "poses": {"A": pose},
        "edges": [],
        "other_origins": [("sB", 1, "P", "0:1", "B2")],
        "biohop": True,
        "schema_version": schema_version,
    }
    publish(tmp_path, **run)
    files = result.files[1]
    active, filtered = _rows(files["all"])
    assert active["generator"] == "biohop" and active["is_biohop_product"] == "1"
    assert filtered["generator"] == "rdkit_local" and filtered["is_biohop_product"] == "0"
    assert active["generation_seed_id"] == filtered["generation_seed_id"] == "B1"
    assert filtered["predock_filtered"] == "1" and not filtered["docking_score"]
    assert active["parent_pose_id"] == "P" and float(active["ddg_vs_parent"]) == pytest.approx(-0.8)
    assert json.loads(active["biohop_atom_indices"]) == [[0, 1], [5, 6]]
    assert _rows(tmp_path / "compounds.csv") == [active, filtered]
    assert (
        _rows(files["fep"])
        == _rows(files["selected"])
        == _rows(tmp_path / "templates.csv")
        == [active]
    )
    (final,) = _rows(tmp_path / "final.csv")
    assert {k: final[k] for k in active} == active
    evidence = {
        "selection_evidence_origin",
        "selection_ddg",
        "selection_se",
        "selection_seed_ddg",
        "selection_seed_se",
        "selection_seed_bound_kcal_mol",
    }
    flags = {
        "rbfe_improvement_confirmed",
        "parent_improvement_confirmed",
        "seed_improvement_confirmed",
    }
    if schema_version == 2:
        (rec,) = _rows(tmp_path / "recommended.csv")
        assert {k: rec[k] for k in active} == active
        assert rec["selection_reason"] == rec["recommendation_reason"] == "rbfe_favorable"
        assert rec["selection_evidence_origin"] == "parent"
        assert all(filtered[key] == "" for key in evidence)
        assert all(filtered[key] == "0" and rec[key] == "1" for key in flags)
    else:
        assert "selection_reason" not in active and not (tmp_path / "recommended.csv").exists()
        assert (evidence | flags).isdisjoint(active)
    saved = Chem.SDMolSupplier(str(tmp_path / "final.sdf"))[0]
    assert saved.GetProp("generation_seed_id") == "B1"
    if schema_version == 2:
        assert all(saved.GetProp(key) == active[key] for key in evidence | flags)
    else:
        assert (evidence | flags).isdisjoint(saved.GetPropNames())
    lineage = json.loads((tmp_path / "lineage.json").read_text())
    assert lineage["other_origins"][0]["generation_seed_id"] == "B2"
    first, second = lineage["proposals"]
    if schema_version == 1:
        assert (evidence | flags).isdisjoint(first)
    assert first["is_biohop_product"] is True and second["is_biohop_product"] is False
    assert second["biohop_rule_ids"] == ["R1", "R1"]
    assert second["biohop_reference_ids"] == [["X", "Y"], ["X", "Y"]]
    assert first["parent_tanimoto"] == 0.7
    files["all"].write_text(files["all"].read_text().replace("B1", "B3"))
    with pytest.raises(ValueError, match="mismatch"):
        publish(tmp_path, **run)
    assert _rows(tmp_path / "compounds.csv") == [active, filtered]


def test_unaligned_seed_provenance_is_never_published(tmp_path):
    record = GenerationRecord(
        Candidate("sA", "", "P", 1, "A", Chem.MolFromSmiles("CCO")),
        "a",
        "batch",
        None,
        "clash",
        generation_seed_id="B1",
        biohop_rule_ids=("R1", "R2"),
        biohop_atom_indices=((1,),),
        biohop_reference_ids=(("X",), ("Y",)),
    )
    with pytest.raises(ValueError, match="Misaligned"):
        finish_generation(
            tmp_path,
            1,
            [record],
            previous={},
            fit=fit_network("P", [], protocol="v1"),
            config=Config(biohop={"enabled": True}),
        )
    assert not (tmp_path / "generations/0001/all.csv").exists()


@pytest.mark.parametrize("enabled", [False, True])
def test_outside_neighborhood_preserves_existing_columns_when_disabled(tmp_path, enabled):
    with outside_neighborhood(tmp_path, 1, False, biohop=enabled) as record:
        record("P", 3, "x", "CCO", "parent_similarity", 0.3, generation_seed_id="B1")
    (row,) = _rows(tmp_path / "generations/0001/outside_neighborhood.csv")
    assert row["parent_pose_id"] == "P"
    assert row.get("generation_seed_id") == ("B1" if enabled else None)


def test_generation_seed_diversity_breaks_ties_but_preserves_pareto_front():
    def candidate(name, smiles, seed):
        c = Candidate(name, name, "P", 1, name, Chem.MolFromSmiles(smiles))
        return GenerationRecord(c, name, "batch", -8, generation_seed_id=seed)

    def choose(records, enabled=True):
        return shortlist(
            records,
            parent=Chem.MolFromSmiles("CCC"),
            controls={"batch": -5},
            sites={"A": "x", "B": "y", "C": "z"},
            config=Config(
                properties={}, docking={"shortlist_per_parent": 2}, biohop={"enabled": enabled}
            ),
        )

    a = candidate("A", "CCO", "P")
    b = candidate("B", "CCN", "P")
    c = candidate("C", "CCF", "B1")
    assert choose([a, b, c], enabled=False) == ["A", "B"]
    assert choose([a, b, c]) == choose([c, b, a]) == ["A", "C"]
    assert choose([a, b, replace(c, docking_score=-7)]) == ["A", "B"]
