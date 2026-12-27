"""Reserve docking work before generation in the run's SQLite database.

Use a stable batch ID per parent pose, generation and attempt. Candidate IDs can
be provisional slot IDs. Persist their molecule assignments before trimming.
Only the caller receiving a nonempty start() result may launch that batch.
"""

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class DockingCounts:
    started: int
    reserved: int
    remaining: int


def _id(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty docking ID")
    return value


def _ids(values: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(values, Sequence) or isinstance(values, str):
        raise TypeError("Expected an ordered sequence of input IDs")
    return tuple(dict.fromkeys(map(_id, values)))


class DockingBudget:
    def __init__(self, path: Path, limit: int):
        if type(limit) is not int or limit < 1:
            raise ValueError("Expected a positive docking limit")
        self._path = Path(path).resolve()
        self._limit = limit
        with self._transaction() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS docking_limit "
                "(id INTEGER PRIMARY KEY CHECK(id = 1), evaluations INTEGER NOT NULL)"
            )
            db.execute("INSERT OR IGNORE INTO docking_limit VALUES (1, ?)", (limit,))
            if db.execute("SELECT evaluations FROM docking_limit").fetchone() != (limit,):
                raise ValueError("Cannot change the docking limit on resume")
            db.execute(
                """CREATE TABLE IF NOT EXISTS docking_batches (
                    batch_id TEXT PRIMARY KEY NOT NULL,
                    kind TEXT NOT NULL CHECK(kind IN ('candidate', 'retry', 'intermediate')),
                    requested TEXT NOT NULL,
                    admitted INTEGER NOT NULL CHECK(admitted >= 0),
                    state TEXT NOT NULL CHECK(state IN ('reserved', 'started', 'released'))
                )"""
            )

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        # Serialize the capacity read with the subsequent reservation, across processes.
        with closing(sqlite3.connect(self._path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def _counts(self, db: sqlite3.Connection) -> DockingCounts:
        totals = dict(db.execute("SELECT state, SUM(admitted) FROM docking_batches GROUP BY state"))
        started = totals.get("started", 0)
        reserved = totals.get("reserved", 0)
        return DockingCounts(started, reserved, self._limit - started - reserved)

    def counts(self) -> DockingCounts:
        with closing(sqlite3.connect(self._path)) as db:
            return self._counts(db)

    def reserve_batch(
        self, batch_id: str, *, control_id: str, candidate_ids: Sequence[str]
    ) -> tuple[str, ...]:
        """Return only admitted candidate IDs. The control consumes one additional slot."""
        candidates = _ids(candidate_ids)
        if control_id in candidates:
            raise ValueError("Control and candidate IDs must be distinct")
        ids = (_id(control_id), *candidates)
        return self._reserve(batch_id, "candidate", ids)[1:]

    def reserve_extra(
        self, batch_id: str, *, kind: Literal["retry", "intermediate"], input_ids: Sequence[str]
    ) -> tuple[str, ...]:
        """Reserve every input, including any controls, or none. Use a fresh ID per retry."""
        if kind not in ("retry", "intermediate"):
            raise ValueError("Unknown extra docking kind")
        return self._reserve(batch_id, kind, _ids(input_ids))

    def _reserve(self, batch_id: str, kind: str, ids: tuple[str, ...]) -> tuple[str, ...]:
        requested = json.dumps(ids)
        with self._transaction() as db:
            row = db.execute(
                "SELECT kind, requested, admitted FROM docking_batches WHERE batch_id = ?",
                (_id(batch_id),),
            ).fetchone()
            if row is not None:
                if row[:2] != (kind, requested):
                    raise ValueError("Conflicting docking batch ID")
                return ids[: row[2]]
            remaining = self._counts(db).remaining
            if kind == "candidate":
                n = min(len(ids), remaining)
                if n < 2:
                    n = 0
            else:
                n = len(ids) if len(ids) <= remaining else 0
            db.execute(
                "INSERT INTO docking_batches VALUES (?, ?, ?, ?, ?)",
                (batch_id, kind, requested, n, "reserved" if n else "released"),
            )
            return ids[:n]

    def trim(self, batch_id: str, keep: int) -> tuple[str, ...]:
        """Retain a candidate prefix after generation. Zero also frees the control."""
        if type(keep) is not int or keep < 0:
            raise ValueError("Expected a nonnegative number of candidates")
        with self._transaction() as db:
            row = db.execute(
                "SELECT requested, admitted, state FROM docking_batches "
                "WHERE batch_id = ? AND kind = 'candidate'",
                (_id(batch_id),),
            ).fetchone()
            if row is None:
                raise ValueError("Unknown candidate batch")
            requested, admitted, state = row
            n = keep + 1 if keep else 0
            if n > admitted or (state == "started" and n != admitted):
                raise ValueError("Cannot expand a reservation or trim started work")
            if n < admitted:
                db.execute(
                    "UPDATE docking_batches SET admitted = ?, state = ? WHERE batch_id = ?",
                    (n, "reserved" if n else "released", batch_id),
                )
            return tuple(json.loads(requested)[1:n])

    def start(self, batch_id: str) -> tuple[str, ...]:
        """Charge all inputs just before launch. Interrupted launches stay charged."""
        with self._transaction() as db:
            row = db.execute(
                "UPDATE docking_batches SET state = 'started' "
                "WHERE batch_id = ? AND state = 'reserved' RETURNING requested, admitted",
                (_id(batch_id),),
            ).fetchone()
            return tuple(json.loads(row[0])[: row[1]]) if row else ()

    def release_pending(self) -> None:
        """Release unused slots only when the run is terminal."""
        with self._transaction() as db:
            db.execute(
                "UPDATE docking_batches SET admitted = 0, state = 'released' "
                "WHERE state = 'reserved'"
            )

    def release(self, batch_id: str) -> int:
        """Cancel only unstarted work. Replays cannot resurrect this reservation."""
        with self._transaction() as db:
            row = db.execute(
                "SELECT admitted FROM docking_batches WHERE batch_id = ? AND state = 'reserved'",
                (_id(batch_id),),
            ).fetchone()
            if row is None:
                return 0
            db.execute(
                "UPDATE docking_batches SET admitted = 0, state = 'released' WHERE batch_id = ?",
                (batch_id,),
            )
            return row[0]
