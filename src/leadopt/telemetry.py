"""Best-effort observation only. Nothing here can admit work or affect scientific QC."""

import csv
import json
import math
import sqlite3
import subprocess
from collections import defaultdict, deque
from contextlib import closing, suppress
from pathlib import Path
from statistics import median

from leadopt.allocation import total_edge_limit
from leadopt.config import Config
from leadopt.state import generation_limits


class DeviceActivity:
    """Sample assigned devices, never attribute machine-wide activity to a process."""

    def __init__(self, devices):
        self._devices = {uid: [0, 0, 0] for uid in devices}
        self.errors = 0

    def sample(self):
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=uuid,memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=True,
                text=True,
                timeout=1,
            )
            seen = set()
            for line in result.stdout.splitlines():
                uid, *metrics = [s.strip() for s in line.split(",")]
                if uid not in self._devices or uid in seen:
                    continue
                try:
                    memory, utilization = map(int, metrics)
                except ValueError:
                    continue
                if memory < 0 or not 0 <= utilization <= 100:
                    continue
                seen.add(uid)
                samples, peak, total = self._devices[uid]
                self._devices[uid] = samples + 1, max(memory, peak), total + utilization
            if seen != self._devices.keys():
                self.errors += 1
        except (OSError, subprocess.SubprocessError, UnicodeError):
            self.errors += 1

    def summary(self):
        return {
            "scope": "device",
            "sample_errors": self.errors,
            "devices": {
                uid: {
                    "samples": count,
                    "peak_used_MiB": peak if count else None,
                    "mean_utilization_pct": total / count if count else None,
                }
                for uid, (count, peak, total) in self._devices.items()
            },
        }


def _rows(path):
    with path.open(newline="") as stream:
        return sum(1 for _ in csv.DictReader(stream))


def workload(stage: str, cwd: Path, devices: list[str]):
    """Read only the current stage's already materialized input."""
    try:
        if stage == "docking_prepare":
            # The first batch also builds the receptor. Exclude that one-off cost.
            cache = cwd.parent.parent / "receptor-cache" / "prep"
            if not any(cache.glob("*/receptor.dms.sha256")):
                return None
            unit, count = "input_ligands", _rows(cwd / "candidates.csv")
        elif stage == "docking":
            folders = [cwd] if len(devices) == 1 else sorted(cwd.glob("batch-*"))
            jobs = [json.loads((p / "job.json").read_bytes()) for p in folders]
            if not jobs or len(jobs) != len(devices):
                return None
            unit = "explicit_ligands" if jobs[0]["mapping"] is not None else "auto_ligands"
            count = sum(len(job["paths"]) for job in jobs)
        elif stage == "boltz2":
            unit = "ligands"
            count = len(json.loads((cwd / "request.json").read_bytes())["jobs"])
        elif stage == "generation_flowr":
            jobs = json.loads((cwd / "request.json").read_bytes())["jobs"]
            (mode,) = {job["mode"] for job in jobs}
            unit, count = mode, sum(job["count"] for job in jobs)
        elif stage in {"prepare", "rbfe", "analyze"}:
            if stage == "rbfe" and any((cwd / "runs/0001/edges").glob("*/repeat_*")):
                # Resuming a partial job is not comparable to a full production run.
                return None
            folder = cwd / "map" if stage == "prepare" else cwd.parent
            unit, count = "edges", _rows(folder / "pairs.csv")
        else:
            return None
        if type(count) is int and count > 0:
            return {"unit": unit, "count": count, "devices": devices}
    except (OSError, ValueError, TypeError, KeyError, RecursionError, csv.Error):
        pass
    return None


class History:
    """Bounded per-stage history from this run, including earlier invocations."""

    def __init__(self):
        self._times = defaultdict(lambda: deque(maxlen=64))

    def load(self, path: Path):
        with suppress(OSError), path.open("rb") as stream:
            for line in stream:
                with suppress(ValueError, RecursionError):
                    self.observe(json.loads(line))

    def observe(self, event):
        try:
            if event["status"] != "completed":
                return
            work, seconds = event["workload"], event["elapsed_seconds"]
            if (
                isinstance(work, dict)
                and type(work["count"]) is int
                and work["count"] > 0
                and type(seconds) in (float, int)
                and math.isfinite(seconds)
                and seconds > 0
            ):
                self._times[event["stage"]].append((work, seconds))
        except (TypeError, ValueError, KeyError, OverflowError):
            pass

    def estimate(self, stage, work):
        if not work:
            return {}
        # Allow small preparation losses within a large batch. Native networks
        # must have exactly the same number of edges, including repair edges.
        margin = 0 if work["unit"] == "edges" else work["count"] // 10
        comparable = [
            elapsed
            for previous, elapsed in self._times[stage]
            if previous.get("unit") == work["unit"]
            and previous.get("devices") == work["devices"]
            and abs(previous["count"] - work["count"]) <= margin
        ][-7:]
        duration = median(comparable) if comparable else None
        return {
            "workload": work,
            "estimate_samples": len(comparable),
            "estimated_seconds": duration,
            "estimated_gpu_hours": None
            if duration is None
            else duration * len(work["devices"]) / 3600,
        }


def remaining_work(path: Path, generation: int | None, config: Config):
    """Read the durable ledger without creating a DB, acquiring a writer lock or waiting."""
    remaining = {}
    if not generation:
        return remaining
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
            total, active = db.execute(
                "SELECT COUNT(*), COUNT(CASE WHEN generation=? THEN 1 END) FROM calculations",
                (generation,),
            ).fetchone()
            (endpoints,) = db.execute(
                "SELECT COUNT(*) FROM endpoints WHERE generation=?", (generation,)
            ).fetchone()
            limits = generation_limits(db, config, generation)
            # During replay, later generations can already have spent the balance.
            available = max(0, total_edge_limit(config) - total)
            remaining = {
                "rbfe_edges_total": available,
                "rbfe_edges_generation": max(0, min(available, limits.edges - active)),
                "endpoints_generation": max(0, limits.endpoints - endpoints),
            }
            (reserved,) = db.execute(
                "SELECT COALESCE(SUM(admitted),0) FROM docking_batches WHERE state IN ('started','reserved')"
            ).fetchone()
            remaining["docking_evaluations"] = max(
                0, config.budget.max_docking_evaluations - reserved
            )
    except (sqlite3.Error, OSError, TypeError, ValueError, KeyError):
        pass
    return remaining
