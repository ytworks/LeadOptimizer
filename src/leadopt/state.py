"""Run ownership, content-bound checkpoints and atomic admission of complete paths."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from leadopt.config import Config


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path: Path, value) -> None:
    with TemporaryDirectory(dir=path.parent) as tmp:
        file = Path(tmp) / "record"
        file.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        file.replace(path)


class State:
    def __init__(self, path: Path, config: Config):
        self.path, self.config = path, config
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS checkpoints(
                    id TEXT PRIMARY KEY, request TEXT NOT NULL,
                    value TEXT NOT NULL, sha256 TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS calculations(
                    id TEXT PRIMARY KEY, generation INTEGER, a TEXT, b TEXT,
                    manifest TEXT, protocol TEXT);
                CREATE TABLE IF NOT EXISTS endpoints(
                    generation INTEGER, pose TEXT, PRIMARY KEY(generation, pose));
            """)

    def get(self, name, request):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "SELECT request,value,sha256 FROM checkpoints WHERE id=?", (name,)
            ).fetchone()
        if row is None:
            return None
        data = json.loads(row[1])
        if row[0] != key(request) or row[2] != key(data):
            raise ValueError(f"Stale or damaged checkpoint: {name}")
        return data

    def put(self, name, request, data):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO checkpoints VALUES(?,?,?,?)",
                (name, key(request), json.dumps(data, allow_nan=False), key(data)),
            )

    def count(self) -> int:
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT COUNT(*) FROM calculations").fetchone()[0]

    def reserve(self, generation: int, job, protocol: str) -> None:
        """Only called after the audited plan passes. Never refund a started calculation."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            cfg = self.config
            if not 1 <= generation <= cfg.search.max_generations:
                raise ValueError("Invalid reservation generation")
            for calc, (a, b) in job.calculations.items():
                row = (calc, generation, a, b, job.manifest_sha256, protocol)
                db.execute("INSERT OR IGNORE INTO calculations VALUES(?,?,?,?,?,?)", row)
                if db.execute("SELECT * FROM calculations WHERE id=?", (calc,)).fetchone() != row:
                    raise ValueError("Conflicting calculation identity")
            db.executemany(
                "INSERT OR IGNORE INTO endpoints VALUES(?,?)",
                [(generation, endpoint) for endpoint in job.endpoints],
            )
            total, current = db.execute(
                "SELECT COUNT(*),COUNT(CASE WHEN generation=? THEN 1 END) FROM calculations",
                (generation,),
            ).fetchone()
            targets = db.execute(
                "SELECT COUNT(*) FROM endpoints WHERE generation=?", (generation,)
            ).fetchone()[0]
            if (
                total > cfg.budget.max_rbfe_edges_total
                or current > cfg.budget.max_rbfe_edges_per_generation
                or targets > cfg.rbfe.max_new_endpoints_per_generation
            ):
                raise ValueError("RBFE path exceeds remaining budget")
