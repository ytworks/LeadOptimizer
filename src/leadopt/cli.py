"""Noninteractive leadopt CLI. Only the final JSON document goes to stdout."""

import argparse
import csv
import json
import math
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Sequence
from contextlib import closing, redirect_stdout
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from rdkit import rdBase

from leadopt.chemistry.generate import RULESET_VERSION, canonical, generate
from leadopt.chemistry.poses import fixed_core, read_seed, seed_box, validate_docking_core
from leadopt.chemistry.properties import calculate_properties
from leadopt.chemistry.screening import screen
from leadopt.config import Config, load_config
from leadopt.runtime import BudgetStop, DiagnosticError, PendingExecution, Runtime
from leadopt.state import digest, key, write_json


def prepare_receptor(*args, **kwargs):
    from leadopt.receptor import prepare_receptor as prepare

    return prepare(*args, **kwargs)


def _versions():
    package = Path(__file__).resolve().parent
    lock = package.parents[1] / "docker/dependencies.lock.json"
    return {
        "rdkit": rdBase.rdkitVersion,
        "rules": RULESET_VERSION,
        "source": key({str(p.relative_to(package)): digest(p) for p in package.rglob("*.py")}),
        "dependencies": json.loads(lock.read_text()) if lock.exists() else None,
    }


def _biohop_report(cfg):
    from leadopt.chemistry.biohop import catalog_report

    try:
        return catalog_report(cfg)
    except (ImportError, ValueError, OSError, RuntimeError) as exc:
        raise DiagnosticError(f"BioIsosterHopping unavailable: {exc}") from exc


def _preview(out, cfg, seed, core, runtime, box):
    path = out / "preview.csv"
    generated = 0
    seen = {canonical(seed)}
    limit = min(128, cfg.docking.max_candidates_per_parent)
    attempts = min(cfg.generation.max_attempts_per_parent, 4096)
    extra = []
    if cfg.biohop.enabled:
        from leadopt.generation_seeds import SeedPool
        from leadopt.search import Parent

        parent = Parent("seed", seed, core, "")
        preview = cfg.model_copy(
            update={
                "generation": cfg.generation.model_copy(
                    update={"max_attempts_per_parent": attempts}
                )
            }
        )
        pool = SeedPool(parent, 1, preview, None, runtime, None, box, parent)
        proposals = pool.draw(
            count=min(
                limit, cfg.generation.proposals_per_parent, cfg.generation.proposals_per_generation
            ),
            resample=False,
            offset=0,
            seen=seen,
            outside=lambda *args: None,
            origins=set(),
            progress=lambda n: None,
            work=out,
        )
        extra = ["generation_seed_id", "generation_seed_smiles", "generator"]
    else:
        proposals = generate(
            seed,
            config=cfg,
            seed=cfg.seed,
            fixed=core,
            seen=seen,
            limit=limit,
            max_attempts=attempts,
        )
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "smiles",
                "site",
                "predock_filtered",
                "filter_reasons",
                *extra,
                *calculate_properties(seed),
            ],
        )
        writer.writeheader()
        for proposal in proposals:
            reasons = screen(proposal.mol, cfg.predock_filter)
            origin = pool.seeds[proposal.seed_id].origin(proposal) if extra else {}
            writer.writerow(
                {
                    "smiles": proposal.smiles,
                    "site": proposal.site,
                    **{k: origin[k] for k in extra},
                    "predock_filtered": int(bool(reasons)),
                    "filter_reasons": json.dumps(reasons, separators=(",", ":")) if reasons else "",
                    **calculate_properties(proposal.mol),
                }
            )
            generated += 1
    return generated


def _prepare_inputs(args, cfg, out, summary):
    from leadopt.receptor import inspect_receptor

    files = {"target.pdb": args.protein, "seed.sdf": args.ligand, "constraints.yaml": args.config}
    versions = _versions()
    if cfg.biohop.enabled:
        versions["biohop"] = _biohop_report(cfg)
    request = {
        "inputs": {k: digest(path) for k, path in files.items()},
        "settings": key(cfg.model_dump()),
        "versions": key(versions),
        "dry_run": args.dry_run,
    }
    inputs = out / "inputs"
    manifest = out / "inputs.json"
    if args.resume:
        saved = json.loads(manifest.read_text())
        if saved["request"] != request or any(
            digest(inputs / k) != v for k, v in request["inputs"].items()
        ):
            raise ValueError("Input, settings or engine changed on resume")
        for name, field in (("resolved.json", "settings"), ("versions.json", "versions")):
            if key(json.loads((out / name).read_bytes())) != request[field]:
                raise ValueError(f"Changed {name} on resume")
        summary["run_id"] = saved["run_id"]
    else:
        if manifest.exists() or inputs.exists():
            raise ValueError("Output is already in use. Choose a new directory or --resume")
        inputs.mkdir()
        for k, path in files.items():
            shutil.copyfile(path, inputs / k)
            if digest(inputs / k) != request["inputs"][k]:
                raise ValueError("Input changed while being read")
        write_json(manifest, {"request": request, "run_id": summary["run_id"]})
        write_json(out / "versions.json", versions)
        write_json(out / "resolved.json", cfg.model_dump(mode="json"))
    seed = read_seed(inputs / "seed.sdf")
    core = fixed_core(
        seed,
        smarts=cfg.generation.fixed_core_smarts,
        indices=cfg.generation.fixed_seed_heavy_atom_indices,
    )
    validate_docking_core(seed, core)
    box = seed_box(
        seed, padding=cfg.docking.box_padding_per_side_A, min_edge=cfg.docking.min_box_edge_A
    )
    info = inspect_receptor(inputs / "target.pdb", seed)
    summary["warnings"].extend(info["warnings"])
    if alerts := screen(seed, cfg.predock_filter):
        summary["warnings"].append(
            f"Seed matches pre-docking rules ({', '.join(alerts)}). "
            "The seed is retained, but proposals with these matches will be excluded."
        )
    summary["input_check"] = {
        "box_A": asdict(box),
        "fixed_core": core,
        "seed": canonical(seed),
        "properties": calculate_properties(seed),
        "protein": info,
    }
    summary["artifacts"].update(
        {k: k for k in ("inputs.json", "versions.json", "resolved.json", "events.jsonl")}
    )
    return seed, core, box, versions


def _check_ledger(out, prior):
    """A missing ledger must never silently open up a new set of compute slots."""
    usage = prior.get("budget_used", {})
    if prior or (out / "events.jsonl").exists():
        times = json.loads((out / "runtime.json").read_bytes())
        for name in (
            "wall_hours",
            "gpu_hours",
            "analysis_extra_hours",
            "boltz2_gpu_hours",
            "boltz2_wall_hours",
            "msa_wall_hours",
        ):
            if times.get(name, 0) < usage.get(name, 0):
                raise ValueError(f"Regressed {name} in runtime.json")
    path = out / "state.sqlite"
    if (
        not path.exists()
        and "rbfe_edges" not in usage
        and not any(
            (out / key).exists() for key in ("generation", "docking", "networks", "generations")
        )
    ):
        return
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            (edges,) = db.execute("SELECT COUNT(*) FROM calculations").fetchone()
            (docked,) = db.execute(
                "SELECT COALESCE(SUM(admitted), 0) FROM docking_batches WHERE state='started'"
            ).fetchone()
    except sqlite3.Error as exc:
        raise ValueError(f"Cannot read resume ledger state.sqlite: {exc}") from exc
    if edges < usage.get("rbfe_edges", 0) or docked < usage.get("docking_evaluations", 0):
        raise ValueError("Regressed compute counts in state.sqlite")


def _best(top):
    return {
        "structure_id": top.candidate.structure_id,
        "pose_id": top.candidate.pose_id,
        "smiles": canonical(top.candidate.mol),
        "ddg_vs_seed": top.seed.ddg,
        "se_vs_seed": top.seed.se,
        "unit": "kcal/mol",
    }


def _run(args, summary):
    extra = args.analysis_extra_hours
    if extra is not None and (
        not args.resume or args.dry_run or not math.isfinite(extra) or extra <= 0
    ):
        raise ValueError("--analysis-extra-hours requires --resume and a finite positive value")
    cfg = load_config(args.config)
    if cfg.schema_version == 2:
        summary.update(n_recommended=0, best_recommended=None)
    out = args.out.resolve()
    if args.resume and not (out / "inputs.json").is_file():
        raise ValueError("No checkpoint to resume")
    if not args.resume and out.exists() and any(out.iterdir()):
        raise ValueError("Nonempty output directory. Choose a new directory or --resume")
    with Runtime(out, cfg, defer_accounting=args.resume) as runtime:
        seed, core, box, versions = _prepare_inputs(args, cfg, out, summary)
        saved = out / "summary.json"
        data = {}
        if args.resume and saved.exists():
            data = json.loads(saved.read_text())
            if data.get("run_id") != summary["run_id"]:
                raise ValueError("Unexpected run identity")
            if data["status"] in ("completed", "dry_run"):
                for name, expected in data["output_sha256"].items():
                    if digest(out / name) != expected:
                        raise ValueError(f"Output changed since completion: {name}")
                return 0, data
        if args.resume:
            _check_ledger(out, data)
            pending = runtime.pending_rbfe = data.get("pending_rbfe")
            runtime.replaying = bool(pending)
            analysis = pending and pending["stage"] == "analysis"
            if extra and not analysis:
                raise ValueError("No existing production result awaiting analysis")
            if analysis:
                network = pending["network"]
                if not network or Path(network).name != network or network == "..":
                    raise ValueError("Invalid analysis network")
                runtime.resume_analysis(
                    out / "networks" / network, extra or 0, previous_stop=data["stop_reason"]
                )
                if runtime.analysis_only:
                    # No fresh diagnostics or preparation on CPU-only recovery.
                    # Reject changes before recording any extra wall allowance.
                    for name in ("environment.json", "receptor.pdb"):
                        if digest(out / name) != data["output_sha256"].get(name):
                            raise ValueError(f"Output changed before analysis: {name}")
        runtime.start_accounting()
        runtime.emit("inputs_checked", run_id=summary["run_id"])
        if recovery := runtime.analysis_only:
            if extra and not recovery.extra_hours:
                summary["warnings"].append(
                    "Ignoring --analysis-extra-hours because max_wall_hours is unlimited."
                )
            runtime.emit(
                "resume_analysis",
                network=recovery.work.name,
                analysis_extra_hours=recovery.extra_hours,
                stop_reason=recovery.stop_reason,
            )
        search = None
        code = 0
        try:
            if args.dry_run:
                if cfg.boltz2.enabled:
                    summary["warnings"].append("Dry run skips MSA and Boltz-2. Check with doctor.")
                if cfg.generation.provider == "rdkit_local":
                    count = _preview(out, cfg, seed, core, runtime, box)
                    summary["artifacts"]["preview.csv"] = "preview.csv"
                elif not shutil.which("leadopt-flowr"):
                    raise DiagnosticError("This image does not include FLOWR.ROOT weights")
                else:
                    count = 0
                    summary["warnings"].append(
                        "Dry run skips GPU inference. Use doctor to check the checkpoint."
                    )
                summary.update(status="dry_run", stop_reason="dry_run", preview_count=count)
            else:
                from leadopt.adapters.mapping_audit import MappingAudit
                from leadopt.search import Search

                if runtime.pending_rbfe:
                    runtime.check()
                if not runtime.analysis_only:
                    env = runtime.diagnose()
                    if cfg.biohop.enabled:
                        env["biohop"] = versions["biohop"]
                    write_json(out / "environment.json", env)
                summary["artifacts"]["environment.json"] = "environment.json"
                receptor = out / "receptor.pdb"
                info = prepare_receptor(out / "inputs/target.pdb", receptor, seed, runtime)
                summary["artifacts"]["receptor.pdb"] = "receptor.pdb"
                summary["warnings"].extend(info["warnings"])
                protocol = key(
                    [digest(receptor), versions, cfg.rbfe.protocol, "cupotential", "CUDA", False]
                )
                search = Search(
                    out,
                    cfg,
                    runtime,
                    seed,
                    core,
                    box,
                    receptor,
                    protocol,
                    audit=MappingAudit(runtime),
                )
                reason = search.run()
                summary.update(status="completed", stop_reason=reason)
        except DiagnosticError as exc:
            code = 2
            summary.update(
                status="invalid_environment", stop_reason="invalid_environment", error=str(exc)
            )
            summary["warnings"].append(str(exc))
            runtime.emit("diagnostic_failed", reason=str(exc))
        except BudgetStop as exc:
            summary.update(status="completed", stop_reason=exc.reason)
        except PendingExecution as exc:
            code = 3
            summary.update(status="partial", stop_reason="execution_failed")
            summary["warnings"].append(str(exc))
            runtime.emit("execution_failed", reason=str(exc), exception=type(exc).__name__)
        except KeyboardInterrupt:
            summary.update(status="interrupted", stop_reason="interrupted")
            code = 3
        except Exception as exc:
            if search is None and not isinstance(exc, (subprocess.SubprocessError, RuntimeError)):
                raise
            code = 3 if search and search.history else 1
            summary.update(
                status="partial" if code == 3 else "failed", stop_reason="execution_failed"
            )
            summary["warnings"].append(str(exc))
            runtime.emit("execution_failed", reason=str(exc), exception=type(exc).__name__)
        if runtime.pending_rbfe:
            summary["pending_rbfe"] = runtime.pending_rbfe
            if not code:
                summary["status"] = "partial"
                code = 3
        if search is not None and search.errors:
            summary["warnings"].extend(search.errors)
            if code == 0:
                code = 3
                summary["status"] = "partial"
        summary["budget_used"] = runtime.usage() if search is None else search.usage()
        if search is not None and not runtime.replaying:
            summary["generations_completed"] = len(search.history)
            summary["generations"] = search.counts_by_generation()
            summary["artifacts"].update(search.files)
            if search.result:
                summary["n_final"] = len(search.result.finals)
                if search.result.finals:
                    summary["best"] = _best(search.result.finals[0])
                if cfg.schema_version == 2:
                    summary["n_recommended"] = len(search.result.recommended)
                    if search.result.recommended:
                        from leadopt.selection import selection_reason

                        top = search.result.recommended[0]
                        summary["best_recommended"] = {
                            **_best(top),
                            "recommendation_reason": selection_reason(top.seed),
                            "is_final": any(
                                d.candidate.pose_id == top.candidate.pose_id
                                for d in search.result.finals
                            ),
                        }
        # A retry may run out of time or fail diagnostics before reaching the
        # pending job. Keep the saved scientific results and all prior charges.
        if data and (search is None or search.result is None or runtime.replaying):
            for name in (
                "generations",
                "generations_completed",
                "n_final",
                "best",
                "n_recommended",
                "best_recommended",
            ):
                if name in data:
                    summary[name] = data[name]
            summary["artifacts"].update(data["artifacts"])
            for name in ("rbfe_edges", "docking_evaluations"):
                if name in data["budget_used"]:
                    summary["budget_used"].setdefault(name, data["budget_used"][name])
            if data["status"] == "partial" and not code:
                summary["warnings"].extend(data["warnings"])
                summary["status"] = "partial"
                code = 3
        summary["warnings"] = list(dict.fromkeys(summary["warnings"]))
        if search is not None and summary["status"] == "completed":
            search.budget.release_pending()
        runtime.emit("finished", status=summary["status"], reason=summary["stop_reason"])
        outputs = [out / k for k in summary["artifacts"].values() if (out / k).is_file()]
        outputs.extend((out / "generations").glob("*/*.csv"))
        summary["output_sha256"] = {str(p.relative_to(out)): digest(p) for p in sorted(outputs)}
        write_json(saved, summary)
        return code, summary


def _main(args):
    if args.command == "schema":
        schema = Config.model_json_schema()
        if args.config is None:
            return 0, schema
        return 0, {
            "status": "ok",
            "schema": schema,
            "resolved": load_config(args.config).model_dump(mode="json"),
        }
    if args.command == "doctor":
        cfg = load_config(args.config) if args.config else Config()
        catalog = _biohop_report(cfg)
        with TemporaryDirectory() as tmp, Runtime(Path(tmp), cfg) as runtime:
            return 0, {"status": "ok", "environment": {**runtime.diagnose(), "biohop": catalog}}
    return _run(
        args,
        {
            "status": "",
            "stop_reason": "",
            "run_id": uuid4().hex,
            "generations_completed": 0,
            "n_final": 0,
            "best": None,
            "budget_used": {},
            "warnings": [],
            "artifacts": {},
        },
    )


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(f"{self.prog}: {message}")


def report_error(command: str | None, exc: Exception, *, compact: bool) -> int:
    """Share the CLI error document with the launcher's offline config check."""
    if isinstance(exc, (OSError, ValueError, ImportError)):
        code = 2
        status = (
            "invalid_environment"
            if isinstance(exc, (DiagnosticError, ImportError))
            else "invalid_input"
        )
    else:
        import traceback

        traceback.print_exception(exc, file=sys.stderr)
        code, status = 1, "failed"
    data = {"status": status, "error": str(exc)}
    if command == "run":
        data.update(
            stop_reason=status,
            run_id=None,
            generations_completed=0,
            n_final=0,
            best=None,
            budget_used={},
            warnings=[data["error"]],
            artifacts={},
        )
    print(json.dumps(data, indent=None if compact else 2, ensure_ascii=False, allow_nan=False))
    return code


def main(argv: Sequence[str] | None = None) -> int:
    parser = _Parser(prog="leadopt", allow_abbrev=False)
    commands = parser.add_subparsers(required=True, dest="command")
    for name in ["schema", "doctor", "run"]:
        cmd = commands.add_parser(name, allow_abbrev=False)
        cmd.add_argument("--json", action="store_true", help="Write one compact JSON document")
        cmd.add_argument("--config", type=Path, required=name == "run")
        if name == "run":
            for field in ("protein", "ligand", "out"):
                cmd.add_argument(f"--{field}", type=Path, required=True)
            cmd.add_argument(
                "--dry-run",
                action="store_true",
                help="CPU input checks and small RDKit preview only",
            )
            cmd.add_argument("--resume", action="store_true")
            cmd.add_argument(
                "--analysis-extra-hours",
                type=float,
                help="With --resume, grant extra wall time only to analyze existing production",
            )
    arguments = sys.argv[1:] if argv is None else argv
    args = argparse.Namespace(command=next(iter(arguments), None), json="--json" in arguments)
    try:
        args = parser.parse_args(arguments)
        with redirect_stdout(sys.stderr):
            code, data = _main(args)
    except Exception as exc:  # noqa: BLE001 - last-resort CLI JSON boundary
        return report_error(args.command, exc, compact=args.json)
    print(json.dumps(data, indent=None if args.json else 2, ensure_ascii=False, allow_nan=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
