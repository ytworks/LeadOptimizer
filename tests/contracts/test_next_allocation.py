"""Exercise the held-slot handoff through the real generation and admission ledgers."""

from itertools import pairwise
from types import SimpleNamespace

import pytest
from test_history_route import pose

from leadopt.adapters import native
from leadopt.adapters.results import QCReport
from leadopt.config import Config
from leadopt.generation_csv import GenerationRecord
from leadopt.network import Observation
from leadopt.search import Parent, Search, _next_queues
from leadopt.selection import Candidate


def _run(tmp_path, monkeypatch, queues, costs, config):
    mol = pose("CCO", 0)
    parents = {k: Parent(k, mol, (), k) for k in queues}
    rows = {
        k: GenerationRecord(Candidate(k, k, pid, 2, pid, mol), k, "b", -8, control_score=-7)
        for pid, names in queues.items()
        for k in names
    }
    calls, reasons = [], {}
    audit = SimpleNamespace(blocked=set(), collect=lambda *a, **kw: reasons)
    runtime = SimpleNamespace(emit=lambda *a, **kw: None)
    search = Search(tmp_path, config, runtime, mol, (), None, None, "v", audit=audit)
    search._generate = lambda *a: {k: list(v) for k, v in queues.items()}

    def plan(work, *, candidates, parent_id, max_edges, max_endpoints, **kwargs):
        calls.append((work.name.split("-")[1], "".join(candidates), max_edges, max_endpoints))
        reasons.clear()
        paths, calculations = {}, {}
        for k in candidates:
            if not costs[k]:
                reasons[k] = "receptor_clash"
            elif len(paths) == max_endpoints or len(calculations) == max_edges:
                reasons[k] = "allocation_limit"
            elif costs[k] > max_edges - len(calculations):
                reasons[k] = "insufficient_path_budget"
            else:
                helpers = [f"{k}{i}" for i in range(costs[k] - 1)]
                paths[k] = (parent_id, *helpers, k)
                calculations.update({b: (a, b) for a, b in pairwise(paths[k])})
        if not paths:
            return None
        return SimpleNamespace(
            endpoints=tuple(paths),
            paths=paths,
            edges=list(calculations.values()),
            poses=candidates,
            calculations=calculations,
            manifest_sha256=work.name,
            rejected=reasons.copy(),
        )

    def compute(job, generation, records):
        search.db.reserve(generation, job, "v")
        # Only the seed is connected. Its measured gain must release the
        # held slot through the production decision, without resampling.
        observations = tuple(
            Observation(key, a, b, -0.8, 0.1, "v") for key, (a, b) in job.calculations.items()
        )
        search._record(job, generation, records, QCReport(observations, {}))
        return True

    monkeypatch.setattr(native, "plan", plan)
    monkeypatch.setattr("leadopt.search.extension", lambda *a, **kw: None)
    search._compute = compute
    search._explore(2, parents, rows)
    assert search.db.count() == len(search.edges)
    return calls, rows, search.db.count()


def test_next_can_use_spare_initial_edge_for_an_unvisited_path(tmp_path, monkeypatch):
    calls, rows, spent = _run(tmp_path, monkeypatch, {"A": "XY"}, {"X": 1, "Y": 2}, Config())
    assert calls == [("first", "XY", 2, 1), ("next", "Y", 2, 1)]
    assert rows["Y"].fep_path == ("seed", "Y0", "Y")
    assert spent == 3


def test_empty_queues_restore_only_underfunded_paths_even_on_replay(tmp_path, monkeypatch):
    config = Config(budget={"max_rbfe_edges_total": 3})
    for _ in range(2):
        calls, rows, spent = _run(
            tmp_path, monkeypatch, {"A": "FX", "B": "Y"}, {"F": 0, "X": 2, "Y": 1}, config
        )
        assert calls == [("first", "FX", 1, 1), ("first", "Y", 2, 1), ("next", "X", 2, 1)]
        assert rows["F"].fep_reason == "receptor_clash"
        assert spent == 3


@pytest.mark.parametrize("cap,expected", [(4, "Z"), (5, "XZ")])
def test_next_restores_original_order_only_with_strictly_more_edges(
    tmp_path, monkeypatch, cap, expected
):
    config = Config(
        rbfe={"max_new_endpoints_per_generation": 3},
        budget={"max_rbfe_edges_per_generation": cap},
    )
    calls, rows, spent = _run(
        tmp_path, monkeypatch, {"A": "XYZ", "B": "W"}, {"X": 3, "Y": 1, "Z": 1, "W": 1}, config
    )
    assert calls[-1] == ("next", expected, cap - 2, 1)
    assert rows[expected[0]].fep_attempt_ids
    assert spent == (5 if cap == 5 else 3)


def test_next_can_offer_multiple_unspent_endpoint_slots(tmp_path, monkeypatch):
    config = Config(rbfe={"endpoints_per_parent": 3, "edges_per_parent": 4})
    calls, rows, spent = _run(tmp_path, monkeypatch, {"A": "XYZ"}, {"X": 1, "Y": 3, "Z": 3}, config)
    assert calls == [("first", "XYZ", 3, 2), ("next", "YZ", 3, 2)]
    assert rows["Y"].fep_attempt_ids and not rows["Z"].fep_attempt_ids
    assert spent == 4


def test_larger_global_balance_does_not_override_same_parent_share(tmp_path, monkeypatch):
    config = Config(
        rbfe={"max_new_endpoints_per_generation": 3},
        budget={"max_rbfe_edges_per_generation": 5},
    )
    calls, rows, spent = _run(
        tmp_path,
        monkeypatch,
        {"A": "XYZ", "B": "WV"},
        {"X": 3, "Y": 1, "Z": 1, "W": 1, "V": 1},
        config,
    )
    # Three edges left, but A gets only two while B still has a candidate.
    assert calls[-1] == ("next", "Z", 2, 1)
    assert rows["X"].fep_reason == "insufficient_path_budget"
    assert spent == 3


def test_stale_budget_refusals_cannot_revive_paid_or_reused_poses():
    rows = {
        k: GenerationRecord(Candidate(k, k, "A", 2, "A", None), k, "b", -8, **flags)
        for k, flags in {
            "I": {"helper_attempt_ids": ("bridge",)},
            "X": {"fep_attempt_ids": ("attempt",)},
            "Y": {"fep_reused": True},
            "Z": {},
        }.items()
    }
    queues = {"A": ["I", "Z"]}
    _next_queues({"A": tuple(rows)}, queues, rows, dict.fromkeys("IXY", 1), 2)
    assert queues == {"A": ["Z"]}
