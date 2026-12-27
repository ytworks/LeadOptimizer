"""Best-effort, read-only sampling progress. Never use log text for scientific decisions."""

import math
import re
from pathlib import Path

import yaml

_TIMING = re.compile(rb"\] iteration (\d+): ([0-9.]+) s/iteration,")


def _leg(folder, total):
    if (folder / "result.json").is_file():
        return {"state": "reported"}
    path = folder / "log.txt"
    if path.is_file():
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 16384))
            matches = _TIMING.findall(stream.read())
        if matches:
            number, seconds = matches[-1]
            iteration, speed = int(number), float(seconds)
            if 0 < iteration < total and speed > 0 and math.isfinite(speed):
                return {
                    "state": "sampling",
                    "iteration": iteration,
                    "total": total,
                    "eta_seconds": math.ceil((total - iteration) * speed),
                }
    return {"state": "pending"}


def sample_progress(folder: Path) -> dict:
    """Estimate remaining parallel sampling time only after all active legs report speed."""
    run = folder / "runs/0001"
    try:
        settings = yaml.safe_load((run / "resolved_config.yaml").read_text())["sampling"]
        if settings["repeats"] != 1:
            return {}
        interval = float(settings["time_per_iteration_ps"])
        # Same units and rounding as the pinned cuFEP workflow.planned_iterations.
        total = sum(
            max(least, round(float(settings[name]) * 1000 / interval))
            for name, least in (("equilibration_ns", 1), ("production_ns", 4))
        )
        progress = {
            f"{edge.name}/{leg}": _leg(edge / "repeat_0" / leg, total)
            for edge in sorted((run / "edges").glob("*~*"))
            if (edge / "prep").is_dir()
            for leg in ("complex", "solvent")
        }
        if not progress:
            return {}
        active = [data for data in progress.values() if data["state"] != "reported"]
        eta = None
        if active and all("eta_seconds" in data for data in active):
            eta = max(data["eta_seconds"] for data in active)
        return {"sampling": progress, "eta_seconds": eta, "eta_scope": "rbfe_sampling"}
    except (OSError, TypeError, ValueError, KeyError, ArithmeticError, yaml.YAMLError):
        # A worker may still be writing the resolved configuration or rotating its log.
        return {}
