"""A fair first pass must leave room to reconsider initially unaffordable paths."""

from itertools import pairwise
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
    controller.config = Config(schema_version=1)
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
    monkeypatch.setattr(search, "extension", lambda p, m, *a, **kw: "seed" if m == "Y" else None)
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
    controller.db = search.State(tmp_path / "bridge.sqlite", controller.config)
    parents["A"].mol = Chem.MolFromSmiles("Cc1ccccc1")
    controller.budget = SimpleNamespace(reserve_extra=lambda *args, **kwargs: True)
    events = []
    controller.runtime.emit = lambda stage, **kw: events.append((stage, kw))

    def reject(*args, **kwargs):
        raise search.DockingError("test_mid", "docking_retry_exhausted")

    controller._dock = reject
    assert controller._bridge(parents["A"], "test_mid", Chem.MolFromSmiles("Oc1ccccc1")) is None
    assert events[-1][1]["reason"] == "docking_retry_exhausted"


@pytest.mark.parametrize(
    "order,other_cost,retry_budget",
    [
        ("XZW", 0, 3),
        ("XZW", 1, 2),  # Z had one edge left after X, now it can use two.
        ("XZW", 2, None),
        ("ZXW", 1, None),  # Z already had two edges when it preceded X.
    ],
)
def test_mixed_plan_retries_only_path_with_larger_available_allocation(
    tmp_path, monkeypatch, order, other_cost, retry_budget
):
    controller, parents, records, queues = _two_parents(tmp_path)
    for name in "ZW":
        records[name] = GenerationRecord(Candidate(name, name, "A", 1, "A", None), name, "b", -8)
    queues["A"] = list(order)
    attempts, charged = [], []

    def plan(work, *, parent_id, candidates, max_edges, **kwargs):
        attempts.append((parent_id, tuple(candidates), max_edges))
        if parent_id == "B":
            if not other_cost:
                return None
            return SimpleNamespace(endpoints=("Y",), edges=range(other_cost), rejected={})
        if "X" in candidates:
            return SimpleNamespace(
                endpoints=("X",),
                paths={"X": ("A", "X")},
                edges=[("A", "X")],
                rejected={"Z": "insufficient_path_budget", "W": "no_mapping"},
            )
        assert max_edges == retry_budget
        return SimpleNamespace(endpoints=("Z",), edges=range(retry_budget), rejected={})

    monkeypatch.setattr(search.native, "plan", plan)
    controller._compute = lambda job, *args: charged.append(len(job.edges)) or True
    controller._evaluate(1, parents, records, queues, "first", 3, 4)
    expected = [("A", tuple(order), 2), ("B", ("Y",), 3)]
    if retry_budget:
        expected.append(("A", ("Z",), retry_budget))
    assert attempts == expected
    assert sum(charged) == 1 + other_cost + (retry_budget or 0)
    assert records["W"].fep_reason == "no_mapping"


@pytest.mark.parametrize("other_cost", [2, 3])
def test_deferred_budget_counts_shared_prefix_once_and_ignores_closure(
    tmp_path, monkeypatch, other_cost
):
    controller, parents, records, queues = _two_parents(tmp_path)
    controller.repair_remaining = 3
    for name in "WZ":
        records[name] = GenerationRecord(Candidate(name, name, "A", 1, "A", None), name, "b", -8)
    queues["A"].extend("WZ")
    retries = []

    def plan(work, *, parent_id, candidates, max_edges, **kwargs):
        if parent_id == "B":
            return SimpleNamespace(endpoints=("Y",), edges=range(other_cost), rejected={})
        if "X" in candidates:
            assert max_edges == 4
            # Only three distinct primary edges precede Z. X-W was added later.
            return SimpleNamespace(
                endpoints=("X", "W"),
                paths={"X": ("A", "I", "X"), "W": ("A", "I", "W")},
                edges=[("A", "I"), ("I", "X"), ("I", "W"), ("X", "W")],
                rejected={"Z": "insufficient_path_budget"},
            )
        retries.append((tuple(candidates), max_edges))
        return None

    monkeypatch.setattr(search.native, "plan", plan)
    controller._compute = lambda *args: True
    controller._evaluate(1, parents, records, queues, "first", 5, 8)
    assert retries == ([(("Z",), 2)] if other_cost == 2 else [])


def test_deferred_candidates_recheck_after_another_parent_spends_edges(tmp_path, monkeypatch):
    controller, parents, records, queues = _two_parents(tmp_path)
    parents["C"] = search.Parent("C", None, (), "C")
    records["Z"] = GenerationRecord(Candidate("Z", "Z", "C", 1, "C", None), "Z", "b", -8)
    queues["C"] = ["Z"]
    attempts = []

    def plan(work, *, parent_id, max_edges, **kwargs):
        attempts.append((parent_id, max_edges))
        if parent_id == "A" and max_edges >= 2:
            return SimpleNamespace(endpoints=("X",), edges=range(2), rejected={})
        return None

    monkeypatch.setattr(search.native, "plan", plan)
    controller._compute = lambda *args: True
    controller._evaluate(1, parents, records, queues, "first", 3, 3)
    assert attempts == [("A", 1), ("B", 2), ("C", 3), ("A", 3)]


@pytest.mark.parametrize("outcome", ["no_path", "ordinary", "shared", "separate"])
def test_retry_tracks_current_queue_after_another_parent_spends_edges(
    tmp_path, monkeypatch, outcome
):
    controller, parents, records, _ = _two_parents(tmp_path)
    parents["P"] = search.Parent("P", None, (), "P")
    partial = outcome in {"shared", "separate"}
    queues = {"A": list("CXEI" if partial else "CXDI"), "B": list("YZ"), "P": ["W"]}
    for pid, names in queues.items():
        for k in names:
            records[k] = GenerationRecord(Candidate(k, k, pid, 1, pid, None), k, "b", -8)
    retries, charges = [], []

    def job(paths, **rejected):
        edges = {pair for path in paths.values() for pair in pairwise(path)}
        return SimpleNamespace(endpoints=tuple(paths), paths=paths, edges=edges, rejected=rejected)

    def plan(work, *, parent_id, candidates, max_edges, helper_only, max_closures, **kwargs):
        if parent_id == "P":
            return None
        if "X" in candidates or "Y" in candidates:
            # C precedes X and had two edges available. D, E and I had only one.
            k = "X" if parent_id == "A" else "Y"
            deferred = {name: "insufficient_path_budget" for name in candidates if name != k}
            return job({k: (parent_id, k)}, **deferred)
        if parent_id == "B":
            return job({"Z": ("B", "V", "Z")})
        if max_edges == 4:
            paths = {"C": ("A", "I", "C")}
            if partial:
                paths["E"] = ("A", "I", "E") if outcome == "shared" else ("A", "E")
                planned = job(paths, I="intermediate_only")
                planned.edges.add(("C", "E"))  # Only the optional closure fails.
                return planned
            return job({**paths, "D": ("A", "D")}, I="intermediate_only")
        # B has spent two of the four edges. C is no longer eligible.
        retries.append((tuple(candidates), helper_only, max_closures, max_edges))
        if outcome == "no_path":
            return None
        if "E" in candidates and "I" in helper_only:
            return job({"E": ("A", "I", "E")}, I="intermediate_only")
        return job({k: ("A", k) for k in candidates if k not in helper_only})

    def compute(planned, *args):
        if "C" in planned.endpoints:
            return False
        charges.append((planned.endpoints, len(planned.edges)))
        return True

    monkeypatch.setattr(search.native, "plan", plan)
    monkeypatch.setattr(
        search, "surviving_endpoints", lambda job: tuple(k for k in job.paths if k != "D")
    )
    controller._compute = compute
    controller._evaluate(1, parents, records, queues, "first", 6, 6)

    ordinary = (("I",), frozenset(), 1, 2)
    if outcome == "shared":
        assert retries == [(("E", "I"), {"I"}, 0, 2)]
    elif outcome == "separate":
        assert retries == [(("E",), frozenset(), 0, 2)]
    else:
        assert retries == [ordinary]
    expected = [(("X",), 1), (("Y",), 1), (("Z",), 2)]
    if outcome != "no_path":
        expected.append((("E",) if partial else ("I",), 2 if outcome == "shared" else 1))
    assert charges == expected


def test_deferred_targets_can_still_share_one_intermediate(tmp_path, monkeypatch):
    controller, parents, records, queues = _two_parents(tmp_path)
    for name in "WZ":
        records[name] = GenerationRecord(Candidate(name, name, "A", 1, "A", None), name, "b", -8)
    queues["A"].extend("WZ")
    charged = []

    def plan(work, *, parent_id, candidates, max_edges, **kwargs):
        if parent_id == "B":
            return None
        if "X" in candidates:
            return SimpleNamespace(
                endpoints=("X",),
                paths={"X": ("A", "X")},
                edges=[("A", "X")],
                rejected=dict.fromkeys("ZW", "insufficient_path_budget"),
            )
        assert tuple(candidates) == ("W", "Z")
        assert max_edges == 3
        return SimpleNamespace(
            endpoints=("W", "Z"),
            paths={"W": ("A", "I", "W"), "Z": ("A", "I", "Z")},
            edges=[("A", "I"), ("I", "W"), ("I", "Z")],
            rejected={},
        )

    monkeypatch.setattr(search.native, "plan", plan)
    controller._compute = lambda job, *args: charged.append(len(job.edges)) or True
    controller._evaluate(1, parents, records, queues, "first", 4, 4)
    assert charged == [1, 3]


def test_discarded_plan_cannot_defer_a_later_paid_endpoint(tmp_path, monkeypatch):
    from leadopt.adapters.mapping_audit import MappingAudit

    controller, parents, records, queues = _two_parents(tmp_path)
    controller.audit = MappingAudit(controller.runtime)
    records["Z"] = GenerationRecord(Candidate("Z", "Z", "A", 1, "A", None), "Z", "b", -8)
    queues["A"].append("Z")
    launched = []

    def plan(work, *, parent_id, candidates, max_edges, excluded, **kwargs):
        if parent_id == "B":
            return None
        if not excluded:
            assert max_edges == 3
            return SimpleNamespace(
                paths={"X": ("A", "I", "X")},
                endpoints=("X",),
                edges=[("A", "I"), ("I", "X")],
                rejected={"Z": "insufficient_path_budget"},
            )
        # Once B has released its share, both targets fit in A's new plan.
        return SimpleNamespace(
            endpoints=tuple(candidates), edges=range(2 * len(candidates)), rejected={}
        )

    def compute(job, *args):
        if job.endpoints == ("X",):
            return False
        launched.extend(job.endpoints)
        return True

    monkeypatch.setattr(search.native, "plan", plan)
    monkeypatch.setattr(
        search, "failed_mappings", lambda job: [{"a": "I", "b": "X", "reason": "element_mismatch"}]
    )
    controller._compute = compute
    controller._evaluate(1, parents, records, queues, "first", 5, 6)
    assert launched == ["X", "Z"]
