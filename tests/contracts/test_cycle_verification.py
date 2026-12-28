"""A new independent edge can reconnect a held endpoint, never its suspect cycle."""

import sqlite3
from contextlib import closing
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
from test_history_route import pose

from leadopt.adapters import native
from leadopt.adapters.results import QCReport
from leadopt.config import Config
from leadopt.generation_csv import GenerationRecord
from leadopt.network import Observation, fit_network
from leadopt.search import Search
from leadopt.selection import Candidate


@pytest.fixture
def held(tmp_path):
    receptor = tmp_path / "pocket.pdb"
    receptor.write_text(
        "ATOM      1  CA  ALA A   1       1.000   2.000   7.000  1.00  0.00           C  \nEND\n"
    )
    events = []
    runner = SimpleNamespace(
        emit=lambda name, **kw: events.append((name, kw)),
        check_rbfe=lambda *a, **k: None,
        usage=dict,
    )
    seed = pose("Fc1ccc(F)cc1", 2.5)
    child = pose("Clc1ccc(Cl)cc1", 0)
    s = Search(tmp_path, Config(), runner, seed, (), None, receptor, "v")
    s.poses = {"seed": seed, "B": pose("Fc1ccc(Cl)cc1", 0), "C": child}
    s.observations = [
        Observation("p1", "seed", "X", 0, 0.1, "v"),
        Observation("p2", "seed", "B", -0.2, 0.1, "v"),
        Observation("a", "X", "A", -1, 0.1, "v"),
        Observation("b", "A", "C", -1, 0.1, "v"),
        Observation("c", "X", "C", 1, 0.1, "v"),
    ]
    s.edges = {e.calculation_id: dict(asdict(e), generation=1, reason="") for e in s.observations}
    s.db.reserve(
        1,
        SimpleNamespace(
            calculations={e.calculation_id: (e.a, e.b) for e in s.observations},
            endpoints=("C",),
            manifest_sha256="first",
        ),
        "v",
    )
    s.repair_remaining = 1
    records = {
        "C": GenerationRecord(
            Candidate("S", "C", "seed", 1, "L", child),
            "C",
            "b",
            -8.0,
            control_score=-7.0,
            fep_attempt_ids=("p1", "c"),
            fep_path=("seed", "X", "C"),
        )
    }
    assert s._fit().contrast("seed", "C").status == "pending"
    return s, records, events


@pytest.mark.parametrize("se", [0.1, 5.0])
def test_quarantine_survives_a_changed_spanning_tree(held, se):
    search, _, _ = held
    search.observations.append(Observation("z", "B", "C", -0.8, se, "v"))
    fresh = fit_network("seed", search.observations, protocol="v")
    assert set(fresh.excluded) == ({"p1", "p2", "a", "b", "c", "z"} if se == 0.1 else set("abc"))
    fit = search._fit()
    assert fit.excluded == dict.fromkeys("abc", "cycle_inconsistent")
    assert fit.contrast("seed", "C").se == pytest.approx((se**2 + 0.01) ** 0.5)
    assert fit.contrast("seed", "A").status == "pending"


@pytest.mark.parametrize("wave", ["next", "resample"])
def test_last_repair_edge_can_reconnect_an_endpoint_after_the_second_wave(held, monkeypatch, wave):
    search, pending, events = held
    records = {}
    search._generate = lambda *args: {}
    search._admissible = lambda _: wave == "next"

    def evaluate(n, parents, rows, queues, stage, endpoints, edges, *, prior=None):
        # The first pass has six charges including one repair. The seventh
        # spends the held edge and leaves exactly one independent recheck.
        if stage == "first":
            assert edges == 7
            search.repair_remaining -= 1
        else:
            assert stage == wave
            assert edges == 2
            rows.update(pending)
        job = SimpleNamespace(
            calculations={stage: ("seed", stage)}, endpoints=(stage,), manifest_sha256=stage
        )
        search.db.reserve(n, job, "v")
        search.edges[stage] = {"generation": n, "a": "seed", "b": stage}
        return {}

    def execute(job, *, reserve, **kwargs):
        reserve(job)
        (calc,) = job.calculations
        return QCReport((Observation(calc, "B", "C", -0.8, 0.1, "v"),), {})

    search._evaluate = evaluate
    monkeypatch.setattr(native, "execute", execute)
    search._explore(1, {"seed": search.seed}, records)
    assert search.db.count() == len(search.edges) == 8
    assert search.repair_remaining == 0
    assert records["C"].fep_path == ("seed", "B", "C")
    assert [e["target"] for name, e in events if name == "cycle_verification"] == ["C"]


def test_summary_excludes_all_three_quarantined_edges_from_accepted_count(held):
    search, records, _ = held
    search.result = SimpleNamespace(finals=(), files={1: {}}, records=tuple(records.values()))
    (stats,) = search.counts_by_generation()
    assert stats["new_edges"] == 5
    assert stats["qc_passed_edges"] == 2


@pytest.mark.parametrize("qc", [True, False])
def test_one_independent_edge_no_new_endpoint(held, monkeypatch, qc):
    search, records, events = held

    def execute(job, *, reserve, **kwargs):
        assert job.paths == {"C": ("B", "C")}
        reserve(job)
        (calc,) = job.calculations
        if not qc:
            return QCReport((), {calc: ("few_samples",)})
        return QCReport((Observation(calc, "B", "C", -0.8, 0.1, "v"),), {})

    monkeypatch.setattr(native, "execute", execute)
    search._verify_cycles(1, records, 7)
    assert search.db.count() == len(search.edges) == 6
    assert search.repair_remaining == 0
    with closing(sqlite3.connect(search.db.path)) as db:
        assert db.execute("SELECT * FROM endpoints").fetchall() == [(1, "C")]
    rec = records["C"]
    assert rec.fep_attempt_ids[:2] == ("p1", "c")
    assert len(rec.fep_attempt_ids) == 3
    event = next(data for name, data in events if name == "cycle_verification")
    assert event["original_path"] == ("seed", "X", "C")
    assert event["verification_path"] == ("seed", "B", "C")
    fit = search._fit()
    assert fit.excluded == dict.fromkeys("abc", "cycle_inconsistent")
    if qc:
        assert rec.fep_path == ("seed", "B", "C") and rec.reused_ids == ("p2",)
        assert fit.contrast("seed", "C").ddg == pytest.approx(-1)
        assert search._admissible(records)
    else:
        assert rec.fep_path == ("seed", "X", "C")
        assert fit.contrast("seed", "C").status == "pending"
        assert not search._admissible(records)


@pytest.mark.parametrize("case", ["held_edge", "no_repairs", "reverse_attempt", "earlier"])
def test_skip_unavailable_independent_edge(held, monkeypatch, case):
    search, records, _ = held
    if case == "no_repairs":
        search.repair_remaining = 0
    elif case == "reverse_attempt":
        search.edges["failed"] = {"generation": 1, "a": "C", "b": "B", "reason": "few_samples"}
        search.edges["direct"] = {"generation": 1, "a": "seed", "b": "C", "reason": "failed"}
    elif case == "earlier":
        records["C"] = replace(
            records["C"], candidate=replace(records["C"].candidate, generation=2)
        )
    monkeypatch.setattr(native, "plan", lambda *a, **k: pytest.fail("unexpected verification"))
    search._verify_cycles(1, records, 5 if case == "held_edge" else 8)
    assert search.db.count() == 5
    assert search._fit().contrast("seed", "C").status == "pending"
