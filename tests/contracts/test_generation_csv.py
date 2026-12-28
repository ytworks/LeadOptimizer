"""Per-generation exports retain failures, reuse and historical template choices."""

import csv

import pytest
from rdkit import Chem

from leadopt.config import Config
from leadopt.generation_csv import GenerationRecord, write_generation_csv
from leadopt.network import Observation, fit_network
from leadopt.selection import Candidate


def network(*edges):
    return fit_network(
        "P", [Observation(a + b, a, b, y, se, "test") for a, b, y, se in edges], protocol="test"
    )


def record(name, *, parent="P", structure=None, smiles="CCO", score=-7.5, **kwargs):
    candidate = Candidate(
        structure or name,
        name if score is not None else "",
        parent,
        1 if parent == "P" else 2,
        name if parent == "P" else parent,
        Chem.MolFromSmiles(smiles),
    )
    return GenerationRecord(candidate, f"proposal-{name}", f"batch-{parent}", score, **kwargs)


def export(out, records, fit, finals=(), generation=1):
    return write_generation_csv(
        out,
        generation,
        records,
        fit=fit,
        config=Config(schema_version=1, properties={}),
        final_pose_ids=set(finals),
    )


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_empty_generation_writes_matching_headers_including_all_properties(tmp_path):
    paths = export(tmp_path, [], network())
    assert paths == {
        key: tmp_path / "generations" / "0001" / f"{key}.csv" for key in ("all", "selected", "fep")
    }
    assert len({p.read_bytes() for p in paths.values()}) == 1
    with paths["all"].open(encoding="utf-8", newline="") as stream:
        (header,) = csv.reader(stream)
    assert set(Config().properties) <= set(header)
    assert len(header) == len(set(header))


def test_fep_attempts_are_distinct_from_reuse_and_selection(tmp_path):
    records = [
        record("A", fep_attempt_ids=("PA",), is_template=True),
        record("B", smiles="CCN", fep_attempt_ids=("PB",)),
        record("C", smiles="CCF", fep_reused=True),
        record("D", smiles="CCC", fep_attempt_ids=("d1", "d2"), fep_reason="failed_leg"),
        record("E", smiles="CCCl", fep_reason="budget"),
        record("F", smiles="C[C@H](F)Br", score=None, docking_reason="core, clash"),
    ]
    fit = network(("P", "A", 0.3, 0.2), ("P", "B", 0.5, 0.1), ("P", "C", -0.4, 0.1))
    paths = export(tmp_path, iter(records), fit, {"C"})
    all_rows = rows(paths["all"])
    assert len(all_rows) == len(records)
    data = {r["structure_id"]: r for r in all_rows}
    assert sorted(r["structure_id"] for r in rows(paths["fep"])) == ["A", "B", "D"]
    assert sorted(r["structure_id"] for r in rows(paths["selected"])) == ["A", "C"]
    assert all(r in all_rows for key in ("selected", "fep") for r in rows(paths[key]))
    assert (data["A"]["is_template"], data["A"]["is_final"]) == ("1", "0")
    assert (data["C"]["is_template"], data["C"]["is_final"]) == ("0", "1")
    assert (data["C"]["fep_executed"], data["C"]["fep_reused"]) == ("0", "1")
    assert float(data["C"]["ddg_vs_seed"]) == pytest.approx(-0.4)
    assert data["B"]["selected"] == "0"
    assert data["D"]["fep_executed"] == "1"
    assert data["D"]["fep_reason"] == "failed_leg"
    assert data["E"]["fep_reason"] == "budget"
    assert data["F"]["docking_reason"] == "core, clash"
    assert data["F"]["pose_id"] == data["F"]["docking_score"] == ""
    assert data["F"]["smiles"] == "C[C@H](F)Br"
    assert float(data["F"]["heavy_atoms"]) == 4
    for name in ("D", "E", "F"):
        for key in ("ddg_vs_seed", "se_vs_seed", "ddg_vs_parent", "se_vs_parent"):
            assert data[name][key] == ""


def test_rewrite_preserves_history_and_updates_latest_final_set(tmp_path):
    records = [
        record("B", smiles="CCN", fep_attempt_ids=("PB",)),
        record("A", fep_attempt_ids=("PA",), is_template=True),
    ]
    fit = network(("P", "A", -0.8, 0.2), ("P", "B", -0.7, 0.1))
    paths = export(tmp_path, records, fit, {"A", "B"})
    before = {key: p.read_bytes() for key, p in paths.items()}
    export(tmp_path, reversed(records), fit, {"A", "B"})
    assert before == {key: p.read_bytes() for key, p in paths.items()}
    export(tmp_path, records, network(("P", "A", 0.1, 0.2), ("P", "B", 0.2, 0.1)))
    (historical,) = rows(paths["selected"])
    assert historical["pose_id"] == "A"
    assert historical["is_template"] == "1"
    assert historical["is_final"] == "0"
    assert float(historical["ddg_vs_seed"]) == pytest.approx(0.1)


def test_distinct_poses_of_one_structure_keep_their_own_parent_and_score(tmp_path):
    records = [
        record("X", parent="A", structure="S", score=-8.0, fep_attempt_ids=("AX",)),
        record("Y", parent="B", structure="S", score=-6.0, fep_attempt_ids=("BY",)),
    ]
    fit = network(
        ("P", "A", -0.8, 0.2), ("A", "X", -0.5, 0.1), ("P", "B", -0.4, 0.1), ("B", "Y", 0.7, 0.2)
    )
    paths = export(tmp_path, records, fit, {"X"}, generation=2)
    assert len(rows(paths["all"])) == 2
    (x,) = rows(paths["selected"])
    assert x["generation"] == "2"
    assert (x["structure_id"], x["pose_id"], x["parent_pose_id"], x["lineage"]) == (
        "S",
        "X",
        "A",
        "A",
    )
    assert (x["proposal_id"], x["batch_id"], x["smiles"]) == ("proposal-X", "batch-A", "CCO")
    assert float(x["mw"]) == pytest.approx(46.069)
    assert float(x["docking_score"]) == -8.0
    assert float(x["ddg_vs_parent"]) == pytest.approx(-0.50)
    assert float(x["se_vs_parent"]) == pytest.approx(0.10)
    assert float(x["ddg_vs_seed"]) == pytest.approx(-1.30)
    assert float(x["se_vs_seed"]) == pytest.approx(0.05**0.5)


@pytest.mark.parametrize("parents", [1, 2])
def test_yaml_drives_parent_flags_without_truncating_finals(tmp_path, parents):
    from leadopt.config import load_config
    from leadopt.generation import finish_generation

    config = tmp_path / "constraints.yaml"
    config.write_text(f"properties: {{}}\nsearch:\n  parents_per_generation: {parents}\n")
    cfg = load_config(config)
    records = [
        record("A", fep_attempt_ids=("PA",)),
        record("B", smiles="CCN", fep_attempt_ids=("PB",)),
        record("C", smiles="CCCl", fep_reason="not_shortlisted"),
    ]
    edges = [("P", "A", -0.8, 0.2), ("P", "B", -0.4, 0.1)]
    first = finish_generation(tmp_path, 1, records, previous={}, fit=network(*edges), config=cfg)
    assert len(first.templates) == parents
    assert len(first.finals) == 2
    table = rows(first.files[1]["all"])
    assert sum(int(r["is_template"]) for r in table) == parents
    assert sum(int(r["is_final"]) for r in table) == 2
    assert [r["pose_id"] for r in rows(first.files[1]["fep"])] == ["A", "B"]

    # A later inconsistent cycle invalidates both seed contrasts. Preserve the
    # historical template choice and recompute the prior generation's CSVs.
    second = finish_generation(
        tmp_path,
        2,
        [],
        previous={1: first.records},
        fit=network(*edges, ("A", "B", -4, 0.1)),
        config=cfg,
    )
    assert not second.finals
    assert not rows(second.files[2]["all"])
    previous = rows(second.files[1]["selected"])
    assert len(previous) == parents
    assert all(r["is_template"] == "1" and r["is_final"] == "0" for r in previous)


def test_rejected_record_does_not_replace_previous_exports(tmp_path):
    good = record("A", score=0.0)
    files = export(tmp_path, [good], network())
    original = {k: path.read_bytes() for k, path in files.items()}
    assert float(rows(files["all"])[0]["docking_score"]) == 0
    with pytest.raises(ValueError, match="Duplicate"):
        export(tmp_path, [good, good], network())
    assert original == {k: path.read_bytes() for k, path in files.items()}


def test_rejected_score_is_visible_without_assigning_a_pose(tmp_path):
    from leadopt.adapters.ankyra import DockingScore

    scores = (DockingScore(0, 5, -12.0, "receptor_clash"),)
    failed = record("A", score=None, docking_reason="receptor_clash", raw_docking=scores)
    files = export(tmp_path, [failed], network())
    (row,) = rows(files["all"])
    assert float(row["raw_best_docking_score"]) == -12
    assert row["docking_score"] == row["pose_id"] == ""
    assert row["selected"] == "0"
    assert "receptor_clash" in row["docking_poses"]
    assert not rows(files["fep"])
