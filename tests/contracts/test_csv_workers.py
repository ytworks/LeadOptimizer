"""CPU export must preserve all rows, charge states, poses and subset routing."""

import csv
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import pytest
from rdkit import Chem

from leadopt import generation_csv as tables
from leadopt.config import Config
from leadopt.network import Observation, fit_network
from leadopt.selection import Candidate


def _records(count):
    structures = ["[2H]C[C@@H:7](F)Cl", "Oc1ccccc1O", "C/C=C/C", "[NH3+]CC(=O)[O-]"]
    for i in reversed(range(count)):
        mol = Chem.AddHs(Chem.MolFromSmiles(structures[i % len(structures)]))
        pose = f"P{i:04d}"
        candidate = Candidate(pose, pose, "seed", 1, pose, mol)
        yield tables.GenerationRecord(
            candidate,
            pose,
            "test",
            -7.0,
            fep_attempt_ids=("edge",) if i == 0 else (),
            is_template=i == 0,
        )


def _export(out, records, workers):
    fit = fit_network(
        "seed", [Observation("edge", "seed", "P0000", -0.8, 0.1, "v1")], protocol="v1"
    )
    paths = tables.write_generation_csv(
        out,
        1,
        records,
        fit=fit,
        config=Config(schema_version=1, resources={"cpu_workers": workers}),
        final_pose_ids=set(),
    )
    return {name: path.read_bytes() for name, path in paths.items()}


def test_spawn_keeps_views_identical_with_bounded_inflight_batches(tmp_path, monkeypatch):
    waves = []

    class Spy(ProcessPoolExecutor):
        def __init__(self, *args, **kwargs):
            assert kwargs["mp_context"].get_start_method() == "spawn"
            super().__init__(*args, **kwargs)

        def map(self, fn, batches):
            materialized = list(batches)
            waves.append(sum(len(batch) for batch in materialized))
            return super().map(fn, materialized)

    monkeypatch.setattr(tables, "ProcessPoolExecutor", Spy)
    monkeypatch.setattr(tables, "_worker_count", lambda count, limit: min(count, limit))
    serial = _export(tmp_path / "single", _records(515), 1)
    assert not waves
    records = list(_records(515))
    assert _export(tmp_path / "parallel", records, 2) == serial
    assert len(waves) > 1 and sum(waves) == len(records)
    waves.clear()
    assert _export(tmp_path / "rewritten", records, 2) == serial
    assert not waves
    rows = list(csv.DictReader(serial["all"].decode().splitlines()))
    assert rows[0]["selected"] == rows[0]["fep_executed"] == "1"
    assert "[2H]" in rows[0]["smiles"] and ":7" not in rows[0]["smiles"]
    assert "catechol" in rows[1]["pains"]
    assert records[-1].candidate.mol.GetAtomWithIdx(2).GetAtomMapNum() == 7


def test_worker_molecule_preserves_atom_bond_and_molecule_properties():
    mol = next(_records(1)).candidate.mol
    mol.SetDoubleProp("score", -1.25)
    mol.GetAtomWithIdx(0).SetIntProp("_source", 7)
    mol.GetBondWithIdx(0).SetBoolProp("fixed", True)
    copied = pickle.loads(pickle.dumps(tables._WorkerMol(mol)))
    assert copied.GetDoubleProp("score") == -1.25
    assert copied.GetAtomWithIdx(0).GetIntProp("_source") == 7
    assert copied.GetBondWithIdx(0).GetBoolProp("fixed")
    assert Chem.MolToSmiles(copied) == Chem.MolToSmiles(mol)


def test_worker_count_respects_small_tables_cpu_limit_and_child_process(monkeypatch):
    assert tables._worker_count(3, "auto") == 1
    assert tables._worker_count(30_000, 1) == 1
    assert 1 <= tables._worker_count(30_000, 2) <= 2
    assert 1 <= tables._worker_count(30_000, "auto") <= 8
    monkeypatch.setattr(tables.mp, "parent_process", lambda: object())
    assert tables._worker_count(30_000, "auto") == 1


def test_worker_failure_leaves_all_existing_files_untouched(tmp_path, monkeypatch):
    previous = _export(tmp_path, _records(2), 1)
    monkeypatch.setattr(tables, "_worker_count", lambda count, limit: 2)
    corrupted = list(_records(4))
    corrupted[1] = replace(corrupted[1], docking_score=float("nan"))
    with pytest.raises(ValueError, match="finite docking score"):
        _export(tmp_path, corrupted, 2)
    for name, expected in previous.items():
        assert (tmp_path / f"generations/0001/{name}.csv").read_bytes() == expected
