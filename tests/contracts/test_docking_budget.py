"""Persistent, run-wide admission and charging of docking work."""

from concurrent.futures import ThreadPoolExecutor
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
