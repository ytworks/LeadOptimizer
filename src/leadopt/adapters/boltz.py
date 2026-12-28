"""Rescore a parent-local docking shortlist without replacing its poses."""

import json
import math
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from leadopt.adapters import boltz_database
from leadopt.adapters.boltz_msa import prepare_msa
from leadopt.adapters.boltz_worker import ASSETS, STANDARDIZATION_CHANGED, VERSION
from leadopt.chemistry.generate import canonical
from leadopt.config import Config
from leadopt.generation_csv import GenerationRecord
from leadopt.runtime import DiagnosticError, PendingExecution
from leadopt.state import State, key, write_json
from leadopt.workers import cpu_workers

_FIELDS = {
    "affinity_pred_value": "boltz2_affinity",
    "affinity_probability_binary": "boltz2_probability",
    "ligand_iptm": "boltz2_ligand_iptm",
    "confidence_score": "boltz2_confidence",
}


def diagnose(runtime):
    for program in ("leadopt-boltz2", "mmseqs", "colabfold_search"):
        if not shutil.which(program):
            raise DiagnosticError(f"Boltz-2 image required: missing {program}")
    root = Path(runtime.config.boltz2.msa_database_dir)
    try:
        metadata = boltz_database.verify(root)
    except (OSError, ValueError) as exc:
        raise DiagnosticError(f"Damaged MSA database: {exc}") from exc
    check = runtime(["leadopt-boltz2", "--check"], cwd=runtime.out, stage="boltz2_check", gpus=1)
    report = json.loads(check.stdout)
    if report["boltz"] != VERSION or report["sha256"] != ASSETS or report["cuda"] is not True:
        raise DiagnosticError("Unexpected Boltz-2 model or CUDA check")
    return {**report, "msa_database": key(metadata)}


def _outcome(job, output):
    """Only an exact, candidate-bound rejection is final without a prediction."""
    if output == {**job, "rejected": STANDARDIZATION_CHANGED}:
        return {"boltz2_reason": STANDARDIZATION_CHANGED, "fep_reason": "boltz2_failed"}
    if (
        not isinstance(output, dict)
        or "rejected" in output
        or any(output.get(k) != v for k, v in job.items())
    ):
        raise ValueError("Boltz-2 result does not match the candidate")
    scores = {}
    for source, target in _FIELDS.items():
        value = output.get(source)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Missing or invalid {source}")
        if source != "affinity_pred_value" and not 0 <= value <= 1:
            raise ValueError(f"Invalid {source} range")
        scores[target] = value
    return {**scores, "boltz2_reason": "awaiting_rank"}


def _collect(work, pending, records, db, identity):
    for name, job in list(pending.items()):
        path = work / "results" / f"{name}.json"
        if not path.is_file():
            continue
        try:
            result = json.loads(path.read_bytes())
            values = _outcome(job, result)
        except (ValueError, OverflowError):
            records[name] = replace(records[name], boltz2_reason="invalid_result")
            continue
        db.put("boltz2-score-" + name, identity, result)
        records[name] = replace(records[name], **values)
        del pending[name]


def screen(
    queues: dict[str, list[str]],
    records: dict[str, GenerationRecord],
    *,
    generation: int,
    resample: bool,
    out: Path,
    receptor: Path,
    config: Config,
    db: State,
    runtime,
) -> dict[str, list[str]]:
    """Freeze the complete wave before spending any FEP slots, including on replay."""
    jobs = {}
    for parent in sorted(queues):
        for rank, name in enumerate(queues[parent], 1):
            row = records[name]
            c = row.candidate
            if c.pose_id != name or c.parent_pose_id != parent or name in jobs:
                raise ValueError("Invalid Boltz-2 shortlist identity")
            jobs[name] = {"id": name, "smiles": canonical(c.mol)}
            records[name] = replace(
                row, docking_rank=rank, boltz2_reason="pending", fep_reason="boltz2_pending"
            )
    if not jobs:
        return queues
    msa = prepare_msa(receptor=receptor, out=out, config=config, db=db, runtime=runtime)
    wave = f"boltz2-g{generation:04d}-r{int(resample)}"
    identity = key([VERSION, ASSETS, msa["fingerprint"], config.model_dump(), queues, jobs])
    frozen = db.get(wave, identity)
    pending = {}
    for name, job in jobs.items():
        saved = db.get("boltz2-score-" + name, identity)
        if saved is None:
            pending[name] = job
        else:
            records[name] = replace(records[name], **_outcome(job, saved))
    if frozen is None:
        if runtime.replaying or runtime.analysis_only:
            raise ValueError("Missing Boltz-2 ranking on replay")
        for attempt in range(config.budget.max_transient_retries + 1):
            if not pending:
                break
            gpus = min(config.resources.boltz2_gpu_limit, len(pending))
            request = {
                **msa,
                "jobs": list(pending.values()),
                "seed": config.seed,
                "threads": cpu_workers(config.resources.cpu_workers, auto_limit=8 * gpus),
                "gpus": gpus,
            }
            runtime.emit(
                "boltz2_batch",
                generation=generation,
                resample=resample,
                attempt=attempt,
                candidates=len(pending),
                gpus=gpus,
            )
            with TemporaryDirectory(dir=out / "boltz2") as folder:
                work = Path(folder)
                write_json(work / "request.json", request)
                try:
                    runtime(["leadopt-boltz2", "request.json"], cwd=work, stage="boltz2", gpus=gpus)
                except subprocess.CalledProcessError as exc:
                    runtime.emit("boltz2_worker_error", returncode=exc.returncode)
                finally:
                    # A stopped GPU worker can leave complete results on the other devices.
                    _collect(work, pending, records, db, identity)
        transient = {
            n: "invalid_result"
            if records[n].boltz2_reason == "invalid_result"
            else "prediction_failed"
            for n in pending
        }
    else:
        # Rejections require an individual checkpoint. Only unresolved jobs have none.
        transient = {
            n: reason
            for n, reason in frozen["failures"].items()
            if reason in ("invalid_result", "prediction_failed")
        }

    rejected = {
        n: STANDARDIZATION_CHANGED
        for n in jobs
        if records[n].boltz2_reason == STANDARDIZATION_CHANGED
    }
    failures = rejected | transient
    if frozen is not None and (
        transient.keys() != pending.keys() or failures != frozen["failures"]
    ):
        raise ValueError("Missing or unexpected Boltz-2 results on replay")
    for name, reason in transient.items():
        records[name] = replace(records[name], boltz2_reason=reason, fep_reason="boltz2_failed")
    if pending and len(failures) == len(jobs):
        raise PendingExecution("No Boltz-2 predictions succeeded. Check logs and resume.")
    ordered = {}
    limit = config.docking.shortlist_per_parent
    for parent, source in queues.items():
        ranked = sorted(
            (k for k in source if k not in failures),
            key=lambda k: (records[k].boltz2_affinity, records[k].docking_rank),
        )
        for rank, name in enumerate(ranked, 1):
            selected = rank <= limit
            records[name] = replace(
                records[name],
                boltz2_rank=rank,
                boltz2_reason="" if selected else "outside_shortlist",
                fep_reason="shortlisted_not_run" if selected else "not_shortlisted",
            )
        ordered[parent] = ranked[:limit]
    decision = {"failures": failures, "ordered": ordered}
    if frozen is None:
        db.put(wave, identity, decision)
        runtime.emit(
            "boltz2_ranked",
            generation=generation,
            resample=resample,
            scored=len(jobs) - len(failures),
            failed=len(failures),
            shortlisted=sum(map(len, ordered.values())),
        )
    elif decision != frozen:
        raise ValueError("Changed Boltz-2 ranking on replay")
    return ordered
