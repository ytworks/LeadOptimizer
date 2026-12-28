"""Compare independent single-generation docking runs on the same inputs.

Mount this file read-only in the GPU image. For example, run with
--entrypoint /opt/leadopt/env/bin/python and pass the file path followed by
--protein /input/target.pdb --ligand /input/seed.sdf --config /input/limits.yaml
--out /results/docking-test --gpu-counts 1 2 4 --proposals 512 --batch-size 512.
Omit --proposals for a development check of up to 128 candidates per layout.
Each GPU count has its own budget. This harness never starts mapping or MD.
Generated counts include screened proposals. Rejection rates and score comparisons
cover only proposals eligible for docking. A layout with no raw scores returns 3.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import threading
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from leadopt.cli import _prepare_inputs
from leadopt.config import Config, load_config
from leadopt.generation_csv import write_generation_csv
from leadopt.receptor import prepare_receptor
from leadopt.runtime import Runtime
from leadopt.search import Search
from leadopt.state import digest, key, write_json


def _config(base: Config, count: int, proposals: int | None, batch_size: int | None) -> Config:
    if base.generation.provider != "rdkit_local":
        raise ValueError("Use rdkit_local for a deterministic comparison")
    if count > base.resources.gpu_count:
        raise ValueError("GPU count exceeds configured inventory")
    settings = base.model_dump()
    # Measure only docking even when the source example enables the full pipeline.
    settings["boltz2"]["enabled"] = False
    settings["resources"].update(
        gpu_count=count,
        docking_gpu_limit=count,
        rbfe_gpu_limit=1,
        generation_gpu_limit=0,
        boltz2_gpu_limit=1,
    )
    limit = min(base.generation.proposals_per_generation, base.generation.proposals_per_parent)
    if proposals is None:
        proposals = min(limit, 128)
    if proposals > limit:
        raise ValueError("Requested proposals exceed YAML limits")
    settings["generation"].update(
        proposals_per_generation=proposals, proposals_per_parent=proposals
    )
    if batch_size is not None:
        settings["docking"]["max_candidates_per_parent"] = batch_size
    return Config.model_validate(settings)


def _sample(devices: set[str], usage: dict):
    # Sample device-wide activity. These observations are not chargeable GPU hours.
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=uuid,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    rows = {uid.strip(): (used, load) for uid, used, load in csv.reader(result.stdout.splitlines())}
    memory, loads = zip(
        *[(int(rows[device][0]), int(rows[device][1])) for device in devices], strict=True
    )
    usage["peak_device_memory_MiB"] = max(max(memory), usage["peak_device_memory_MiB"] or 0)
    usage["samples"] += 1
    usage["idle_samples"] += int(not any(loads))


@contextmanager
def _monitor(devices):
    usage = {"peak_device_memory_MiB": None, "samples": 0, "idle_samples": 0, "sample_errors": 0}
    done = threading.Event()

    def collect():
        while not done.is_set():
            try:
                _sample(set(devices), usage)
            except (subprocess.SubprocessError, OSError, ValueError, KeyError):
                usage["sample_errors"] += 1
            done.wait(2)

    thread = threading.Thread(target=collect, daemon=True)
    thread.start()
    try:
        yield usage
    finally:
        done.set()
        thread.join()


def _run(args, config):
    n = config.resources.docking_gpu_limit
    out = args.out / f"gpu-{n}"
    out.mkdir()
    summary = {"run_id": uuid4().hex, "warnings": [], "artifacts": {}}
    with Runtime(out, config) as runtime:
        seed, core, box, _ = _prepare_inputs(args, config, out, summary)
        runtime.emit("inputs_checked", run_id=summary["run_id"])
        env = runtime.diagnose()
        write_json(out / "environment.json", env)
        records = {}
        started = time.monotonic()
        gpu_start = runtime.usage()["gpu_hours"]
        receptor = out / "receptor.pdb"
        search = Search(out, config, runtime, seed, core, box, receptor, "docking-only")
        search.attempts = {"seed": 0}
        search.offsets = search.attempts.copy()
        search.cores = {}
        try:
            with _monitor(env["gpu_uuids"]) as usage:
                prepare_receptor(out / "inputs/target.pdb", receptor, seed, runtime)
                for resample in range(config.search.max_resamples_without_promotion + 1):
                    search._generate(1, {"seed": search.seed}, bool(resample), records)
                seconds = time.monotonic() - started
                gpu_hours = runtime.usage()["gpu_hours"] - gpu_start
        finally:
            tables = write_generation_csv(
                out, 1, records.values(), fit=search._fit(), config=config, final_pose_ids=set()
            )
        if search.db.count() or any(r.fep_attempt_ids or r.fep_reused for r in records.values()):
            raise RuntimeError("Unexpected RBFE evidence in docking benchmark")
        events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
        launches = [e for e in events if e["stage"] == "docking" and e.get("status") == "starting"]
        durations = Counter()
        for event in events:
            if event.get("status") in {"completed", "failed"}:
                durations[event["stage"]] += event.get("elapsed_seconds", 0)
        ordered = list(records.values())
        eligible = [row for row in ordered if row.docking_reason != "predock_filtered"]
        filter_reasons = Counter(reason for row in ordered for reason in row.filter_reasons)
        successful = sum(row.docking_score is not None for row in eligible)
        failures = Counter(row.docking_reason for row in eligible if row.docking_score is None)
        expected = min(
            config.generation.proposals_per_generation, config.generation.proposals_per_parent
        )
        summary.update(
            requested=expected,
            generated=len(records),
            predock_filtered=len(ordered) - len(eligible),
            filter_reasons=dict(filter_reasons),
            docking_eligible=len(eligible),
            accepted=successful,
            raw_scores=sum(bool(row.raw_docking) for row in eligible),
            failures=dict(failures),
            rejected_fraction=failures.total() / len(eligible) if eligible else None,
            total_evaluations=search.budget.counts().started,
            rbfe_edges=0,
            wall_seconds_including_preparation=seconds,
            preparation_seconds=durations["receptor_prepare"] + durations["docking_prepare"],
            docking_seconds=durations["docking"],
            outside_gpu_launch_seconds=max(0, seconds - durations["docking"]),
            allocated_gpu_hours=gpu_hours,
            actual_gpus_per_launch=dict(Counter(len(e["logical_gpus"]) for e in launches)),
            accepted_per_gpu_hour=successful / gpu_hours if gpu_hours else None,
            observability=usage,
            all_csv_sha256=digest(tables["all"]),
            receptor_sha256=digest(receptor),
            seed_sha256=digest(out / "inputs/seed.sdf"),
            ordered_proposals_sha256=key(
                [(r.proposal_id, r.candidate.structure_id) for r in ordered]
            ),
        )
        if len(records) < expected:
            summary["warnings"].append("Generated fewer candidates than requested")
        if records and not eligible:
            summary["warnings"].append("All generated candidates were filtered before docking")
        elif not any(len(e["logical_gpus"]) == n for e in launches):
            summary["warnings"].append("Requested GPU count not reached by any batch")
        write_json(out / "summary.json", summary)
    return summary


def _compare(directory, first, count):
    def scores(n):
        with (directory / f"gpu-{n}/generations/0001/all.csv").open(newline="") as f:
            return {
                (r["proposal_id"], r["smiles"]): float(r["docking_score"])
                if r["docking_score"]
                else None
                for r in csv.DictReader(f)
                if r["docking_reason"] != "predock_filtered"
            }

    a, b = scores(first), scores(count)
    if a.keys() != b.keys():
        raise ValueError("GPU comparison requires identical proposals after screening")
    deltas = [abs(a[k] - b[k]) for k in a if a[k] is not None and b[k] is not None]
    return {
        "accepted_both": len(deltas),
        "accepted_only_one": sum((a[k] is None) != (b[k] is None) for k in a),
        "max_abs_score_difference": max(deltas, default=None),
        "mean_abs_score_difference": sum(deltas) / len(deltas) if deltas else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protein", "ligand", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gpu-counts", type=int, choices=[1, 2, 4, 8], nargs="+", required=True)
    parser.add_argument("--proposals", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.set_defaults(resume=False, dry_run=False)
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    if len(args.gpu_counts) != len(set(args.gpu_counts)):
        parser.error("GPU counts must be distinct")
    base = load_config(args.config)
    configs = [_config(base, n, args.proposals, args.batch_size) for n in args.gpu_counts]
    args.out.mkdir(parents=True, exist_ok=False)
    result = {"runs": {}, "comparisons": {}}
    first = args.gpu_counts[0]
    success = True
    for n, config in zip(args.gpu_counts, configs, strict=True):
        report = _run(args, config)
        result["runs"][str(n)] = report
        if n != first:
            baseline = result["runs"][str(first)]
            for field in ("receptor_sha256", "seed_sha256", "ordered_proposals_sha256"):
                if report[field] != baseline[field]:
                    raise ValueError(f"Cannot compare different {field}")
            result["comparisons"][f"{first}_vs_{n}"] = _compare(args.out, first, n)
        write_json(args.out / "comparison.json", result)
        success &= bool(
            report["raw_scores"]
            and report["generated"] == report["requested"]
            and n in report["actual_gpus_per_launch"]
        )
    print(json.dumps(result, allow_nan=False))
    return 0 if success else 3


if __name__ == "__main__":
    raise SystemExit(main())
