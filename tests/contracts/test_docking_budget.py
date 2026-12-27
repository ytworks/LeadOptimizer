"""Persistent, run-wide admission and charging of docking work."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest

from leadopt.docking_budget import DockingBudget, DockingCounts


def test_truncate_last_parent_with_control_and_extra_costs(tmp_path):
    ledger = DockingBudget(tmp_path / "run.db", 3000)
    slots = [f"C{i}" for i in range(512)]
    for n in range(5):
        batch = f"g{n}-parent"
        assert ledger.reserve_batch(batch, control_id="P", candidate_ids=slots) == tuple(slots)
        assert ledger.start(batch) == ("P", *slots)
    assert ledger.reserve_extra("retry", kind="retry", input_ids=["C0"]) == ("C0",)
    assert ledger.start("retry") == ("C0",)
    assert ledger.reserve_extra("bridge", kind="intermediate", input_ids=["P", "I"]) == ("P", "I")
    assert ledger.start("bridge") == ("P", "I")
    assert ledger.reserve_batch("last", control_id="Q", candidate_ids=slots) == tuple(slots[:431])
    assert ledger.counts() == DockingCounts(started=2568, reserved=432, remaining=0)
    assert ledger.reserve_extra("other", kind="retry", input_ids=["C1"]) == ()
    assert ledger.reserve_batch("next", control_id="R", candidate_ids=slots) == ()
    assert ledger.start("last") == ("Q", *slots[:431])
    assert ledger.counts() == DockingCounts(3000, 0, 0)


def test_no_control_only_work_and_no_partial_intermediate_reservation(tmp_path):
    ledger = DockingBudget(tmp_path / "run.db", 3)
    assert ledger.reserve_batch("empty", control_id="P", candidate_ids=[]) == ()
    assert ledger.reserve_batch("one", control_id="P", candidate_ids=["C"]) == ("C",)
    assert ledger.reserve_batch("two", control_id="Q", candidate_ids=["C"]) == ()
    assert ledger.reserve_extra("path", kind="intermediate", input_ids=["I1", "I2"]) == ()
    assert ledger.counts() == DockingCounts(0, 2, 1)
    assert ledger.reserve_extra("retry", kind="retry", input_ids=["D"]) == ("D",)
    assert ledger.start("one") == ("P", "C")


def test_generator_exhaustion_resume_and_irreversible_start(tmp_path):
    path = tmp_path / "run.db"
    ledger = DockingBudget(path, 129)
    slots = [f"C{i}" for i in range(128)]
    assert ledger.reserve_batch("a", control_id="P", candidate_ids=slots) == tuple(slots)
    assert ledger.trim("a", keep=3) == ("C0", "C1", "C2")
    resumed = DockingBudget(path, 129)
    assert resumed.reserve_batch("a", control_id="P", candidate_ids=slots) == tuple(slots[:3])
    assert resumed.trim("a", keep=3) == tuple(slots[:3])
    assert resumed.counts() == DockingCounts(0, 4, 125)
    with pytest.raises(ValueError):
        resumed.trim("a", keep=4)
    assert resumed.start("a") == ("P", "C0", "C1", "C2")
    assert ledger.start("a") == ()
    assert ledger.release("a") == 0
    with pytest.raises(ValueError):
        ledger.trim("a", keep=2)
    with pytest.raises(ValueError):
        DockingBudget(path, 130)
    assert ledger.counts() == DockingCounts(4, 0, 125)


def test_sparse_selection_preserves_request_and_charges_exact_ids_on_resume(tmp_path):
    path = tmp_path / "run.db"
    ledger = DockingBudget(path, 6)
    slots = ("A", "B", "C", "D", "E")
    assert ledger.reserve_batch("a", control_id="P", candidate_ids=slots) == slots
    assert ledger.retain("a", ["B", "E"]) == ("B", "E")
    resumed = DockingBudget(path, 6)
    assert resumed.counts() == DockingCounts(0, 3, 3)
    assert resumed.reserve_batch("a", control_id="P", candidate_ids=slots) == ("B", "E")
    with pytest.raises(ValueError):
        resumed.reserve_batch("a", control_id="P", candidate_ids=["B", "E"])
    assert resumed.reserve_batch("b", control_id="Q", candidate_ids=slots) == ("A", "B")
    assert resumed.retain("a", ["B", "E"]) == ("B", "E")
    assert resumed.start("a") == ("P", "B", "E")
    assert ledger.start("a") == ()
    assert ledger.retain("a", ["B", "E"]) == ("B", "E")
    assert ledger.counts() == DockingCounts(3, 3, 0)


def test_retain_none_releases_control_and_cannot_reopen_on_resume(tmp_path):
    path = tmp_path / "run.db"
    ledger = DockingBudget(path, 3)
    ledger.reserve_batch("a", control_id="P", candidate_ids=["A", "B"])
    assert ledger.retain("a", []) == ()
    resumed = DockingBudget(path, 3)
    assert resumed.reserve_batch("a", control_id="P", candidate_ids=["A", "B"]) == ()
    assert resumed.retain("a", []) == ()
    with pytest.raises(ValueError):
        resumed.retain("a", ["B"])
    assert resumed.start("a") == ()
    assert resumed.counts() == DockingCounts(0, 0, 3)


def test_retain_only_ordered_distinct_admitted_candidates(tmp_path):
    ledger = DockingBudget(tmp_path / "run.db", 4)
    ledger.reserve_extra("extra", kind="retry", input_ids=["R"])
    assert ledger.reserve_batch("a", control_id="P", candidate_ids=["A", "B", "C"]) == ("A", "B")
    for invalid in (["C"], ["P"], ["A", "A"], ["B", "A"], ["unknown"]):
        with pytest.raises(ValueError):
            ledger.retain("a", invalid)
    for batch in ("missing", "extra"):
        with pytest.raises(ValueError):
            ledger.retain(batch, [])
    assert ledger.counts() == DockingCounts(0, 4, 0)
    assert ledger.start("a") == ("P", "A", "B")
    with pytest.raises(ValueError):
        ledger.retain("a", ["B"])


@pytest.mark.parametrize("selected", [("A", "B", "C"), ("A", "C")])
def test_screening_decision_is_final_even_before_start(tmp_path, selected):
    path = tmp_path / "run.db"
    ledger = DockingBudget(path, 4)
    ledger.reserve_batch("a", control_id="P", candidate_ids=["A", "B", "C"])
    assert ledger.retain("a", selected) == selected
    resumed = DockingBudget(path, 4)
    for changed in (["A"], ["A", "B"], []):
        with pytest.raises(ValueError):
            resumed.retain("a", changed)
    with pytest.raises(ValueError):
        resumed.trim("a", 1)
    assert resumed.start("a") == ("P", *selected)


def test_concurrent_conflicting_selections_commit_only_one_decision(tmp_path):
    path = tmp_path / "run.db"
    ledger = DockingBudget(path, 5)
    ledger.reserve_batch("a", control_id="P", candidate_ids=["A", "B", "C", "D"])
    barrier = Barrier(2)

    def select(kept):
        barrier.wait()
        try:
            return ledger.retain("a", kept)
        except ValueError:
            return None

    choices = [("A", "C"), ("B", "D")]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(select, choices))
    assert results.count(None) == 1
    (kept,) = (ids for ids in results if ids)
    assert kept in choices
    assert DockingBudget(path, 5).start("a") == ("P", *kept)
    assert ledger.counts() == DockingCounts(3, 0, 2)


def test_legacy_prefix_replay_without_writes_and_new_sparse_selection(tmp_path):
    path = tmp_path / "run.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE docking_limit (id INTEGER PRIMARY KEY, evaluations INTEGER);
            INSERT INTO docking_limit VALUES (1, 5);
            CREATE TABLE docking_batches (
                batch_id TEXT PRIMARY KEY, kind TEXT, requested TEXT, admitted INTEGER, state TEXT
            );
            INSERT INTO docking_batches VALUES
                ('old', 'candidate', '["P", "A", "B"]', 2, 'started'),
                ('pending', 'candidate', '["P", "C", "D"]', 3, 'reserved');
        """)
    path.chmod(0o444)
    try:
        ledger = DockingBudget(path, 5)
        assert ledger.reserve_batch("old", control_id="P", candidate_ids=["A", "B"]) == ("A",)
        assert ledger.retain("old", ["A"]) == ("A",)
        assert ledger.start("old") == ()
    finally:
        path.chmod(0o600)
    assert ledger.retain("pending", ["D"]) == ("D",)
    assert ledger.start("pending") == ("P", "D")
    assert ledger.counts() == DockingCounts(4, 0, 1)


@pytest.mark.parametrize("action", ["trim", "release"])
def test_cancellation_returns_control_and_slots_once(tmp_path, action):
    ledger = DockingBudget(tmp_path / "run.db", 3)
    ids = ["A", "B", "B"]
    assert ledger.reserve_batch("a", control_id="P", candidate_ids=ids) == ("A", "B")
    if action == "trim":
        assert ledger.trim("a", keep=0) == ()
    else:
        assert ledger.release("a") == 3
    assert ledger.release("a") == 0
    assert ledger.reserve_batch("a", control_id="P", candidate_ids=ids) == ()
    assert ledger.start("a") == ()
    assert ledger.counts() == DockingCounts(0, 0, 3)
    assert ledger.reserve_batch("b", control_id="Q", candidate_ids=ids) == ("A", "B")


def test_reject_conflicting_replay_and_invalid_ids_without_spending(tmp_path):
    ledger = DockingBudget(tmp_path / "run.db", 2)
    assert ledger.reserve_batch("a", control_id="P", candidate_ids=["A", "B"]) == ("A",)
    with pytest.raises(ValueError):
        ledger.reserve_batch("a", control_id="P", candidate_ids=["A", "C"])
    with pytest.raises(ValueError):
        ledger.reserve_extra("a", kind="retry", input_ids=["P", "A", "B"])
    with pytest.raises(ValueError):
        ledger.reserve_batch("bad", control_id="P", candidate_ids=["P"])
    with pytest.raises(ValueError):
        ledger.reserve_batch("bad", control_id="P", candidate_ids=[""])
    assert ledger.counts() == DockingCounts(0, 2, 0)


def test_simultaneous_admission_and_launch_are_atomic(tmp_path):
    path = tmp_path / "run.db"
    workers = 4
    barrier = Barrier(workers)
    ledgers = [DockingBudget(path, 5) for _ in range(workers)]

    def reserve(i):
        barrier.wait()
        return ledgers[i].reserve_batch(str(i), control_id="P", candidate_ids=["C", "D"])

    def start(ledger):
        barrier.wait()
        return ledger.start(full)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        reservations = list(pool.map(reserve, range(workers)))
        assert sorted(map(len, reservations)) == [0, 0, 1, 2]
        full = str(reservations.index(("C", "D")))
        launches = list(pool.map(start, ledgers))
    assert [ids for ids in launches if ids] == [("P", "C", "D")]
    assert DockingBudget(path, 5).counts() == DockingCounts(3, 2, 0)
