"""A fair first pass must leave room to reconsider initially unaffordable paths."""

from types import SimpleNamespace

import pytest
from rdkit import Chem

from leadopt import search
from leadopt.config import Config
from leadopt.generation_csv import GenerationRecord
from leadopt.selection import Candidate


def _two_parents(tmp_path):
    controller = object.__new__(search.Search)
    controller.out = tmp_path
    controller.receptor = None
    controller.config = Config()
    controller.repair_remaining = 2
    controller.runtime = SimpleNamespace(emit=lambda *a, **k: None)
    controller.observations = []
    parents = {name: search.Parent(name, None, (), name) for name in "AB"}
    records = {
        name: GenerationRecord(Candidate(name, name, p, 1, p, None), name, "b", -8.0)
        for name, p in zip("XY", "AB", strict=True)
    }
    return controller, parents, records, {"A": ["X"], "B": ["Y"]}


@pytest.mark.parametrize("alternate_cost", [0, 1])
def test_reconsider_two_edge_route_only_when_other_parent_releases_its_share(
    tmp_path, monkeypatch, alternate_cost
):
    controller, parents, records, queues = _two_parents(tmp_path)
    attempts, launched = [], []

    def plan(work, *, parent_id, max_edges, candidates, **kwargs):
        attempts.append((parent_id, max_edges, work))
        cost = 2 if parent_id == "A" else alternate_cost
        if not cost or cost > max_edges:
            return None
        return SimpleNamespace(endpoints=tuple(candidates), edges=range(cost), rejected={})

    monkeypatch.setattr(search.native, "plan", plan)
    controller._compute = lambda job, *args: launched.append(job.endpoints) or True
    controller._evaluate(1, parents, records, queues, "first", 2, 2)
    assert launched == ([("Y",)] if alternate_cost else [("X",)])
    assert len({t[2] for t in attempts}) == len(attempts)
    assert [(p, k) for p, k, _ in attempts[:2]] == [("A", 1), ("B", 2)]
    if not alternate_cost:
        assert attempts[-1][:2] == ("A", 2)


def test_reject_oversized_cached_route_before_preparation(tmp_path, monkeypatch):
    controller, parents, records, queues = _two_parents(tmp_path)
    cached = SimpleNamespace(endpoints=("X",), edges=range(2), rejected={})
    monkeypatch.setattr(search.native, "plan", lambda *args, **kw: cached)
    controller._compute = lambda *args: pytest.fail("oversized route reached preflight")
    with pytest.raises(ValueError, match="allocation"):
        controller._evaluate(1, parents, records, queues, "first", 2, 2)


def test_mixed_plan_drops_rejections_but_keeps_unfunded_endpoints(tmp_path, monkeypatch):
    controller, parents, records, _ = _two_parents(tmp_path)
    for name in "YZ":
        records[name] = GenerationRecord(Candidate(name, name, "A", 1, "A", None), name, "b", -8)
    attempts = []

    def plan(work, *, candidates, **kwargs):
        attempts.append(tuple(candidates))
        if "X" in candidates:
            return SimpleNamespace(
                endpoints=("X",),
                edges=[("A", "X")],
                rejected={"Y": "receptor_clash", "Z": "allocation_limit"},
            )
        return SimpleNamespace(endpoints=("Z",), edges=[("A", "Z")], rejected={})

    monkeypatch.setattr(search.native, "plan", plan)
    controller._compute = lambda *args: True
    queues = {"A": list("XYZ")}
    controller._evaluate(1, {"A": parents["A"]}, records, queues, "first", 2, 2)
    assert attempts == [("X", "Y", "Z"), ("Z",)]
    assert records["Y"].fep_reason == "receptor_clash"
    assert queues["A"] == []


@pytest.mark.parametrize("generation", [1, 2])
def test_later_shortlisted_candidate_can_use_a_validated_anchor(tmp_path, monkeypatch, generation):
    controller, parents, records, _ = _two_parents(tmp_path)
    controller.observations = [object()]
    controller._fit = lambda: SimpleNamespace(nodes=("seed", "A"))
    controller.poses = {"seed": "existing pose"}
    for name in records:
        candidate = Candidate(name, name, "A", generation, "A", name)
        records[name] = GenerationRecord(candidate, name, "b", -8.0)
    monkeypatch.setattr(search, "extension", lambda p, m, *a: "seed" if m == "Y" else None)
    launches = []

    def plan(work, *, parent_id, candidates, **kwargs):
        if parent_id == "seed":
            assert tuple(candidates) == ("Y",)
            return SimpleNamespace(endpoints=("Y",), edges=[("seed", "Y")], rejected={})
        return None

    monkeypatch.setattr(search.native, "plan", plan)
    controller._compute = lambda job, *args: launches.append(job.endpoints) or True
    controller._evaluate(generation, {"A": parents["A"]}, records, {"A": ["X", "Y"]}, "first", 1, 1)
    assert launches == [("Y",)]
    assert records["Y"].candidate.parent_pose_id == "A"


def test_failed_optional_intermediate_docking_defers_to_alternatives(tmp_path):
    controller, parents, _records, _queues = _two_parents(tmp_path)
    controller.budget = SimpleNamespace(reserve_extra=lambda *args, **kwargs: True)
    events = []
    controller.runtime.emit = lambda stage, **kw: events.append((stage, kw))

    def reject(*args, **kwargs):
        raise search.DockingError("test_mid", "docking_retry_exhausted")

    controller._dock = reject
    assert controller._bridge(parents["A"], "test_mid", Chem.MolFromSmiles("CCO")) is None
    assert events[-1][1]["reason"] == "docking_retry_exhausted"


def test_mixed_plan_retries_only_path_with_larger_available_allocation(tmp_path, monkeypatch):
    controller, parents, records, queues = _two_parents(tmp_path)
    for name in "ZW":
        records[name] = GenerationRecord(Candidate(name, name, "A", 1, "A", None), name, "b", -8)
    queues["A"].extend("ZW")
    attempts = []

    def plan(work, *, parent_id, candidates, max_edges, **kwargs):
        attempts.append((parent_id, tuple(candidates), max_edges))
        if parent_id == "B":
            return None
        if "X" in candidates:
            return SimpleNamespace(
                endpoints=("X",),
                edges=[("A", "X")],
                rejected={"Z": "insufficient_path_budget", "W": "no_mapping"},
            )
        return SimpleNamespace(endpoints=("Z",), edges=range(3), rejected={})

    monkeypatch.setattr(search.native, "plan", plan)
    controller._compute = lambda *args: True
    controller._evaluate(1, parents, records, queues, "first", 4, 4)
    assert attempts == [("A", ("X", "Z", "W"), 2), ("B", ("Y",), 3), ("A", ("Z",), 3)]
    assert records["W"].fep_reason == "no_mapping"
