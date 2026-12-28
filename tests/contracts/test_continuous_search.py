"""The next parent need not have a path to the seed. The next measured endpoint does."""

from itertools import pairwise
from types import SimpleNamespace

import pytest
import test_run
from rdkit import Chem
from test_history_route import pose
from test_run import _invoke, _rows

from leadopt import search
from leadopt.adapters import native
from leadopt.adapters.results import QCReport
from leadopt.chemistry.generate import Proposal, canonical
from leadopt.config import Config
from leadopt.generation_csv import GenerationRecord
from leadopt.network import Observation
from leadopt.search import Parent, Search
from leadopt.selection import Candidate

example = test_run.example


def _v2_config(example):
    text = example.config.read_text().replace("schema_version: 1", "schema_version: 2")
    example.config.write_text(text)


@pytest.mark.parametrize("first", ["unmapped", "unreliable", "weaker"])
def test_generation_after_no_gain_keeps_the_parent_and_real_route(
    example, capsys, monkeypatch, first
):
    _v2_config(example)
    plan, execute = native.plan, native.execute
    calls = []

    def choose(work, **kwargs):
        calls.append(kwargs["parent_id"])
        if first == "unmapped" and len(calls) == 1:
            return None
        return plan(work, **kwargs)

    def result(job, *, reserve, protocol, **kwargs):
        if len(calls) > 1:
            return execute(job, reserve=reserve, protocol=protocol, **kwargs)
        reserve(job)
        ((calc, (a, b)),) = job.calculations.items()
        if first == "unreliable":
            return QCReport((), {calc: ("not_reliable:complex",)})
        return QCReport((Observation(calc, a, b, 0.5, 0.1, protocol),), {})

    monkeypatch.setattr(native, "plan", choose)
    monkeypatch.setattr(native, "execute", result)
    summary = _invoke(example.argv, capsys)
    assert summary["stop_reason"] == "max_generations"
    assert summary["generations_completed"] == 2
    a, _rejected, b = _rows(example.out / "compounds.csv")
    assert a["is_template"] == "1" and a["rbfe_improvement_confirmed"] == "0"
    assert b["parent_pose_id"] == a["pose_id"]
    if first == "weaker":
        assert calls == ["seed", a["pose_id"]]
        assert b["fep_origin"] == a["pose_id"]
        assert b["ddg_vs_parent"] and b["is_final"] == "0"
    else:
        assert calls == ["seed", "seed"]
        assert b["fep_origin"] == "seed"
        assert b["ddg_vs_parent"] == "" and b["ddg_vs_seed"]
        assert b["is_final"] == "1"
    assert _invoke([*example.argv, "--resume"], capsys) == summary
    assert len(calls) == 2


def test_five_completed_generations_even_without_a_measurable_edge(example, monkeypatch, capsys):
    _v2_config(example)
    p = example.config
    p.write_text(
        p.read_text()
        .replace("max_generations: 2", "max_generations: 5")
        .replace("max_docking_evaluations: 5", "max_docking_evaluations: 10")
        .replace("max_rbfe_edges_total: 2", "max_rbfe_edges_total: 5")
        .replace("proposals_per_generation: 2", "proposals_per_generation: 1")
    )
    sequence = [
        Chem.SDMolSupplier(str(example.sdf), removeHs=False)[0],
        example.off_range,
        example.final,
    ]
    for ix in range(3):
        mol = Chem.Mol(example.final)
        for k, atom in enumerate(a for a in mol.GetAtoms() if a.GetSymbol() == "Cl"):
            if k <= ix:
                atom.SetAtomicNum(9)
        if ix == 2:
            atom = next(
                a
                for a in mol.GetAtoms()
                if a.GetAtomicNum() == 1 and a.GetNeighbors()[0].GetIsAromatic()
            )
            atom.SetAtomicNum(9)
        Chem.SanitizeMol(mol)
        sequence.append(mol)
    following = {canonical(a): b for a, b in pairwise(sequence)}

    def generate(parent, **kwargs):
        mol = following[canonical(parent)]
        yield Proposal(mol, canonical(mol), (), "test", 1)

    monkeypatch.setattr(search, "generate", generate)
    monkeypatch.setattr(native, "plan", lambda *a, **kw: None)
    summary = _invoke(example.argv, capsys)
    assert summary["generations_completed"] == 5
    assert summary["n_final"] == 0 and summary["best"] is None
    assert summary["n_recommended"] > 0
    assert summary["budget_used"]["rbfe_edges"] == 0
    assert example.calls == {"dock": 5}
    parent = "seed"
    for i, stats in enumerate(summary["generations"], 1):
        folder = example.out / "generations" / f"{i:04d}"
        (chosen,) = _rows(folder / "selected.csv")
        assert chosen["parent_pose_id"] == parent
        assert not _rows(folder / "fep.csv")
        assert stats["parent_count"] == 1
        parent = chosen["pose_id"]
    assert _invoke([*example.argv, "--resume"], capsys) == summary
    assert example.calls == {"dock": 5}


def _search(tmp_path):
    seed = pose("Fc1ccccc1", 0)
    return Search(
        tmp_path,
        Config(schema_version=2),
        SimpleNamespace(emit=lambda *a, **kw: None),
        seed,
        (),
        None,
        None,
        "v",
    )


@pytest.mark.parametrize(
    "settings,cap,reason,completed",
    [
        ({}, 6, "max_generations", 6),
        ({"stop_after_stale_generations": 2}, 6, "stale_generations", 3),
        ({"target_vs_seed_kcal_mol": -1.9}, 6, "target_reached", 4),
        ({}, 2, "max_rbfe_edges_total", 2),
    ],
)
def test_initial_small_gain_allows_off_range_branch_to_recover(
    tmp_path, settings, cap, reason, completed
):
    cfg = Config(
        search=settings,
        budget={"max_rbfe_edges_total": cap},
        properties={"mw": {"final": [0, 55], "target": [0, 55], "scale": 5, "weight": 1}},
    )
    runtime = SimpleNamespace(
        replaying=True, check=lambda: None, emit=lambda *a, **kw: None, usage=dict
    )
    s = Search(tmp_path, cfg, runtime, pose("CC", 0), (), None, None, "v")
    # The first final has a seed bound of -0.05. Generations 2 and 3 gain
    # affinity but exceed 55 Da. The fourth restores property compliance.
    trajectory = [
        ("CCO", -0.1),
        ("CCCO", -0.9),
        ("CCCCO", -1),
        ("CCN", -0.2),
        ("CCF", 0),
        ("CCC", 0),
    ]

    def explore(n, parents, records):
        (parent,) = parents
        name = f"g{n}"
        smiles, ddg = trajectory[n - 1]
        candidate = Candidate(name, name, parent, n, "g1", pose(smiles, 0))
        records[name] = GenerationRecord(
            candidate, name, name, -8.0, control_score=-7.0, fep_attempt_ids=(name,)
        )
        s.cores = {name: ()}
        s.edges[name] = {"generation": n}
        s.observations.append(Observation(name, parent, name, ddg, 0.05, "v"))

    s._explore = explore
    assert s.run() == reason
    assert len(s.history) == completed
    assert s.result.finals[0].candidate.generation == (4 if completed >= 4 else 1)


def test_unconnected_parent_cannot_supply_an_isolated_edge(tmp_path):
    s = _search(tmp_path)
    child = Candidate("S", "C", "P", 2, "L", pose("Clc1ccccc1", 0))
    rows = {"C": GenerationRecord(child, "C", "batch", -8.0)}
    job = SimpleNamespace(
        poses={"P": pose("Cc1ccccc1", 0), "C": child.mol}, paths={"C": ("P", "C")}
    )
    with pytest.raises(ValueError, match="connected"):
        s._check_anchors(job, rows)


def test_each_parent_gets_first_choice_before_second_and_resampling(tmp_path, monkeypatch):
    s = _search(tmp_path)
    parents = {name: Parent(name, pose("Cc1ccccc1", 0), (), name) for name in "ABCD"}
    queues = {name: [name + "1", name + "2"] for name in parents}
    records = {
        i: GenerationRecord(Candidate(i, i, p, 2, p, pose("Clc1ccccc1", 0)), i, "b", -7.0)
        for p in parents
        for i in queues[p]
    }
    s.repair_remaining = 0
    order = []

    def fake(work, *, parent_id, candidates, max_endpoints, **kwargs):
        assert parent_id == "seed"
        picks = tuple(candidates)[:max_endpoints]
        order.extend(x[0] for x in picks)
        return SimpleNamespace(endpoints=picks, edges=range(len(picks)), rejected={})

    monkeypatch.setattr(native, "plan", fake)
    s._compute = lambda *a: True
    s._evaluate(2, parents, records, queues, "first", 7, 11)
    assert sorted(order[:4]) == list("ABCD")
    assert len(order) == 7


def test_recheck_unserved_parent_before_granting_second_endpoint(tmp_path, monkeypatch):
    s = _search(tmp_path)
    parents = {p: Parent(p, pose("Cc1ccccc1", 0), (), p) for p in "ABC"}
    queues = {p: [f"{p}{i}" for i in range(3)] for p in parents}
    records = {
        k: GenerationRecord(Candidate(k, k, p, 2, p, pose("Clc1ccccc1", 0)), k, "b", -7.0)
        for p in parents
        for k in queues[p]
    }
    s.repair_remaining = 0
    launched = []

    def plan(work, *, candidates, docking_parent_id, max_edges, max_endpoints, **kwargs):
        picks = tuple(candidates)[:max_endpoints]
        cost = len(picks) + (2 if docking_parent_id == "A" else 0)
        if cost > max_edges:
            return None
        return SimpleNamespace(endpoints=picks, edges=range(cost), rejected={})

    monkeypatch.setattr(native, "plan", plan)
    s._compute = lambda job, *a: launched.extend(job.endpoints) or True
    s._evaluate(2, parents, records, queues, "first", 5, 5)
    assert launched == ["B0", "C0", "A0"]


def test_connected_anchor_is_preserved_for_unmeasured_generators(tmp_path):
    s = _search(tmp_path)
    original = pose("Cc1ccccc1", 0)
    s.poses["A"] = original
    s.observations.append(Observation("paid", "seed", "A", -0.4, 0.2, "v"))
    c = Candidate("S", "C", "unmeasured", 2, "L", pose("Clc1ccccc1", 0))
    rows = {"C": GenerationRecord(c, "C", "batch", -8.0, control_score=-6.0)}
    job = SimpleNamespace(
        poses={"A": pose("Cc1ccccc1", 0.00004), "C": c.mol},
        paths={"C": ("A", "C")},
        calculations={"new": ("A", "C")},
    )
    s._check_anchors(job, rows)
    s._record(job, 2, rows, QCReport((Observation("new", "A", "C", -0.3, 0.1, "v"),), {}))
    assert rows["C"].fep_path == ("seed", "A", "C")
    assert rows["C"].fep_origin == "A"
    assert rows["C"].reused_ids == ("paid",)
    assert rows["C"].fep_attempt_ids == ("new",)
    assert s._fit().contrast("unmeasured", "C").ddg is None
    assert s._fit().contrast("seed", "C").ddg == pytest.approx(-0.7)
    # Preserve the verified pose across round trips at SDF precision.
    assert s.poses["A"] is original
