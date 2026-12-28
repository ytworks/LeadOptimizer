"""Explicitly benchmark independent fresh LeadOpt networks. Plan only unless --execute."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmark_docking import _monitor
from rdkit import Chem

from leadopt.adapters import native
from leadopt.adapters.cufep import _audit
from leadopt.allocation import fep_limits, total_edge_limit
from leadopt.cli import _versions
from leadopt.config import Config, load_config
from leadopt.runtime import BudgetStop, Runtime
from leadopt.state import State, digest, key, write_json


def _layouts(count):
    accepted, skipped = {}, {}
    for name, width in (("8", 1), ("4x2", 2), ("2x4", 4)):
        if count < width:
            skipped[name] = f"Requires {width} independent prepared networks, found {count}"
        else:
            accepted[name] = width
    return accepted, skipped


def _fingerprint(work):
    """Hash all copied inputs. Neither extra output nor symlinks are allowed."""
    root = work / "map"
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a real FastMapper directory")
    if any(
        (work / name).exists()
        for name in ("launch.json", "production.json", "analysis.json", "state.sqlite")
    ):
        raise ValueError("Network already has launch or execution evidence")
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("Expected regular prepared inputs")
        if path.is_file():
            files[str(path.relative_to(root))] = digest(path)
    run = root / "cufep/runs"
    if not run.is_dir() or {p.name for p in run.iterdir()} != {"0001"}:
        raise ValueError("Expected one prepared component")
    component = run / "0001"
    if {p.name for p in component.iterdir()} != {"edges"} or any(
        {p.name for p in e.iterdir()} != {"prep"} for e in (component / "edges").iterdir()
    ):
        raise ValueError("Expected fresh networks without sampling results or checkpoints")
    return key(files)


def _load(work, cfg):
    request = json.loads((work / "map/leadopt-plan.json").read_text())["request"]
    job = native._load(work, request, cfg)
    if job is None or not job.edges:
        raise ValueError("No planned edges")
    return job


def _prepared_seconds(work):
    """Only report original preflight durations from a matching completed invocation."""
    events = work.parent.parent / "events.jsonl"
    if events.is_file():
        active = False
        for line in events.read_text().splitlines():
            event = json.loads(line)
            if event.get("stage") != "prepare":
                continue
            status = event.get("status")
            if status == "starting":
                active = str(work / "map") in event.get("argv", [])
            elif status == "completed" and active:
                value = float(event["elapsed_seconds"])
                if math.isfinite(value) and value >= 0:
                    return value
                break
            elif status in {"failed", "stopped"}:
                active = False
    return None


def _inputs(paths, out, cfg):
    jobs = []
    seen = set()
    for work in paths:
        others = [out, *(j["path"] for j in jobs)]
        if not work.is_dir() or any(
            work.is_relative_to(p) or p.is_relative_to(work) for p in others
        ):
            raise ValueError("Expected distinct, non-overlapping input and output directories")
        fingerprint = _fingerprint(work)
        job = _load(work, cfg)
        root = work / "map"
        _audit(root, set(job.edges))
        component = root / "cufep/runs/0001/edges"
        labels = json.loads((root / "common/manifest.json").read_text())["ligands"]
        engines = {row["id"]: name for name, row in labels.items()}
        if {p.name for p in component.iterdir()} != {
            f"{engines[a]}~{engines[b]}" for a, b in job.edges
        }:
            raise ValueError("Unexpected prepared edge directory")
        receptor = digest(root / "common/protein.pdb")
        molecules = {(receptor, Chem.MolToSmiles(Chem.RemoveHs(mol))) for mol in job.poses.values()}
        if seen & molecules:
            raise ValueError("Shared ligands or reversed edges are not independent networks")
        seen.update(molecules)
        jobs.append(
            {
                "path": work,
                "fingerprint": fingerprint,
                "edges": len(job.edges),
                "endpoints": len(job.endpoints),
                "original_preparation_seconds": _prepared_seconds(work),
            }
        )
    return jobs


class _Worker(Runtime):
    """Give interrupted jobs the same checkpoint and MPS shutdown grace as leadopt run."""

    def __init__(self, path, config, devices, stop):
        super().__init__(path, config)
        self._uuids = list(devices)
        self.stop = stop
        self.timing = {}

    def emit(self, stage, **kwargs):
        super().emit(stage, **kwargs)
        # Runtime._wait catches this on its next heartbeat and signals cuFEP.
        if self.stop.is_set() and kwargs.get("status") == "running":
            raise BudgetStop("benchmark_interrupted")

    def __call__(self, argv, *, cwd, stage, gpus):
        if stage not in {"rbfe", "analyze"}:
            raise ValueError("Benchmark may only execute a previously validated network")
        if self.stop.is_set():
            raise BudgetStop("benchmark_interrupted")
        started = time.monotonic()
        try:
            return super().__call__(argv, cwd=cwd, stage=stage, gpus=gpus)
        finally:
            self.timing[stage] = time.monotonic() - started


def _trial(job, config, devices, stop, started, protocol):
    result = {
        "wait_seconds": time.monotonic() - started,
        "gpu_count": len(devices),
        "qc": {},
        "rejected": {},
    }
    ledger = State(job.work / "state.sqlite", config)
    write_json(job.work / "resolved.json", config.model_dump(mode="json"))
    with _Worker(job.work, config, devices, stop) as run:

        def reserve(plan):
            run.check_rbfe(len(devices))
            if stop.is_set():
                raise BudgetStop("benchmark_interrupted")
            ledger.reserve(1, plan, protocol)

        try:
            with _monitor(devices) as activity:
                report = native.execute(
                    job, config=config, run=run, reserve=reserve, protocol=protocol
                )
            result["qc"] = {
                r.calculation_id: {"ddg": r.ddg, "se": r.se} for r in report.observations
            }
            result["rejected"] = report.rejected
            if report.execution_error:
                result["error"] = report.execution_error
        except BudgetStop as exc:
            result["budget_stop"] = exc.reason
            stop.set()
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
    result.update(
        started_edges=ledger.count(),
        stages_seconds=run.timing,
        observability=activity,
        **run.usage(),
    )
    write_json(job.work / "metrics.json", result)
    return result


def _layout(directory, inputs, width, cfg, inventory, protocol, start, charged):
    devices = inventory["gpu_uuids"]
    size = 8 // width
    started = time.monotonic()
    workers = cfg.resources.cpu_workers
    if workers == "auto":
        workers = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1
        )
    if workers < width:
        raise ValueError("Insufficient CPU workers for this layout")
    stop = threading.Event()
    jobs = []
    directory.mkdir()
    # Validate *all* copies before admitting any production edge in the layout.
    for i, item in enumerate(inputs):
        path = directory / f"job-{i:04d}"
        shutil.copytree(item["path"] / "map", path / "map", symlinks=True)
        if _fingerprint(path) != item["fingerprint"]:
            raise ValueError("Source changed since plan")
        job = _load(path, cfg)
        native._guard(job)
        jobs.append(job)
    ready = time.monotonic()
    results = []
    budget_stop = None
    with ThreadPoolExecutor(width) as pool:
        try:
            for offset in range(0, len(jobs), width):
                wave = jobs[offset : offset + width]
                settings = cfg.model_dump()
                settings["resources"].update(rbfe_gpu_limit=size, cpu_workers=workers // width)
                wall = cfg.budget.max_wall_hours
                if wall is not None:
                    wall -= (time.monotonic() - start) / 3600
                    if wall <= 0:
                        budget_stop = "max_wall_hours"
                        break
                    settings["budget"]["max_wall_hours"] = wall
                limit = cfg.budget.max_gpu_hours
                if limit is not None:
                    remaining = limit - charged - sum(r["gpu_hours"] for r in results)
                    if remaining <= 0:
                        budget_stop = "max_gpu_hours"
                        break
                    settings["budget"]["max_gpu_hours"] = remaining / len(wave)
                config = Config.model_validate(settings)
                pending = [
                    pool.submit(
                        _trial,
                        job,
                        config,
                        devices[i * size : (i + 1) * size],
                        stop,
                        ready,
                        protocol,
                    )
                    for i, job in enumerate(wave)
                ]
                results.extend(task.result() for task in pending)
                if stop.is_set():
                    reasons = [row["budget_stop"] for row in results if "budget_stop" in row]
                    budget_stop = next((r for r in reasons if r.startswith("max_")), reasons[0])
                    break
        except BaseException:
            stop.set()
            raise
    hours = sum(row["gpu_hours"] for row in results)
    passed = sum(len(row["qc"]) for row in results)
    total = sum(item["edges"] for item in inputs)
    failed = sum("error" in row for row in results)
    report = {
        "jobs": results,
        "budget_stop": budget_stop,
        "failed_jobs": failed,
        "failed_job_fraction": failed / len(results) if results else None,
        "started_edges": sum(row["started_edges"] for row in results),
        "expected_edges": total,
        "qc_passed": passed,
        "rejected_fraction": (total - passed) / total,
        "allocated_gpu_hours": hours,
        "qc_per_gpu_hour": passed / hours if hours else None,
        "preparation_copy_and_validation_seconds": ready - started,
        "elapsed_seconds_including_copy_and_validation": time.monotonic() - started,
    }
    write_json(directory / "metrics.json", report)
    return report


def _compare(first, other):
    def passed(layout):
        return {cid: r for job in layout["jobs"] for cid, r in job["qc"].items()}

    a, b = passed(first), passed(other)
    deltas = {k: abs(a[k]["ddg"] - b[k]["ddg"]) for k in sorted(a.keys() & b.keys())}
    return {
        "qc_both": len(deltas),
        "qc_only_one": len(a.keys() ^ b.keys()),
        "max_abs_ddg_difference": max(deltas.values(), default=None),
        "absolute_differences_kcal_mol": deltas,
        "z_independent_approximation": {
            k: v / math.hypot(a[k]["se"], b[k]["se"]) for k, v in deltas.items()
        },
    }


def main(argv=None):
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", nargs="*", type=Path, default=[])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    # This benchmark starts with precomputed networks and only diagnoses the MD stack.
    cfg.boltz2.enabled = False
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    inputs = _inputs([p.resolve() for p in args.work], out, cfg)
    layouts, skipped = _layouts(len(inputs))
    edges = sum(item["edges"] for item in inputs)
    reserved = edges * len(layouts)
    total = total_edge_limit(cfg)
    limits = fep_limits(cfg, remaining_edges=total)
    if (
        reserved > total
        or edges > limits.edges
        or sum(item["endpoints"] for item in inputs) > limits.endpoints
    ):
        raise ValueError("Benchmark exceeds configured RBFE budget")
    report = {
        "status": "planned" if layouts else "skipped",
        "skipped": skipped,
        "inputs": [{**r, "path": str(r["path"])} for r in inputs],
        "admitted": layouts,
        "reserved_edges": reserved,
        "started_edges": 0,
        "layouts": {},
        "comparisons": {},
    }
    out.mkdir(parents=True)
    path = out / "comparison.json"
    write_json(path, report)
    if args.execute and layouts:
        if cfg.resources.gpu_count != 8 or cfg.resources.rbfe_gpu_limit != 8:
            raise ValueError("Layout benchmark requires eight configured RBFE devices")
        versions = _versions()
        write_json(out / "versions.json", versions)
        protocol = key([versions, cfg.rbfe.model_dump(), "cupotential", "CUDA"])
        with Runtime(out, cfg) as run:
            env = run.diagnose()
            write_json(out / "environment.json", env)
            if len(env["gpu_uuids"]) != 8 or len(set(env["gpu_uuids"])) != 8:
                raise ValueError("Expected eight distinct GPUs")
            charged = run.usage()["gpu_hours"]
            report.update(status="running", diagnostics_gpu_hours=charged)
            write_json(path, report)
            for name, width in layouts.items():
                metric = _layout(out / name, inputs, width, cfg, env, protocol, start, charged)
                charged += metric["allocated_gpu_hours"]
                report["layouts"][name] = metric
                report["started_edges"] += metric["started_edges"]
                if name != "8":
                    report["comparisons"]["8_vs_" + name] = _compare(report["layouts"]["8"], metric)
                write_json(path, report)
                if metric["budget_stop"]:
                    report["budget_stop"] = metric["budget_stop"]
                    break
            passed = sum(layout["qc_passed"] for layout in report["layouts"].values())
            report.update(
                status="completed" if passed == reserved else "partial", gpu_hours=charged
            )
            write_json(path, report)
    print(json.dumps(report, allow_nan=False))
    return 3 if report["status"] == "partial" else 0


if __name__ == "__main__":
    raise SystemExit(main())
