"""Deterministic generation barriers. No engine produces a promotion decision."""

import base64
import sqlite3
import subprocess
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from math import ceil
from pathlib import Path

from rdkit import Chem

from leadopt.adapters import docking, native
from leadopt.adapters.ankyra import DockingScore
from leadopt.adapters.history import (
    available_anchors,
    extension,
    prefix,
    same_pose,
    verification_anchor,
)
from leadopt.adapters.replan import failed_mappings, recorded_rejection, surviving_endpoints
from leadopt.adapters.results import QCReport
from leadopt.allocation import DockingBatch, fep_limits, reserve_generation, total_edge_limit
from leadopt.artifacts import publish
from leadopt.chemistry import docking_core
from leadopt.chemistry.generate import canonical, generate
from leadopt.chemistry.poses import core_rmsd
from leadopt.chemistry.screening import screen
from leadopt.chemistry.stereo import bridge_core
from leadopt.docking_budget import DockingBudget
from leadopt.generation import GenerationResult, finish_generation
from leadopt.generation_csv import GenerationRecord, outside_neighborhood, write_generation_csv
from leadopt.generation_seeds import SeedPool, write_seed_ledger
from leadopt.network import fit_network
from leadopt.runtime import BudgetStop, PendingExecution
from leadopt.selection import (
    Candidate,
    final_candidates,
    has_template_gain,
    next_templates,
    ranked_candidates,
)
from leadopt.shortlist import shortlist
from leadopt.state import State, digest, key


class DockingError(RuntimeError):
    def __init__(self, name, reason):
        self.reason = reason
        super().__init__(f"{reason}: {name}")


@dataclass
class Parent:
    name: str
    mol: Chem.Mol
    core: tuple[int, ...]
    lineage: str


def _number(seed, *parts):
    return int(key([seed, *parts])[:8], 16) % (2**31 - 1) or 1


def _encode(result):
    pose = result.pose
    raw = [asdict(item) for item in result.raw_docking]
    if pose is None:
        return {"reason": ",".join(result.reasons) or "no_pose", "raw": raw}
    return {
        "score": pose.score,
        "raw": raw,
        "coordinates": base64.b64encode(pose.mol.ToBinary()).decode("ascii"),
        "source": str(pose.source_path),
        "record": pose.record_index,
        "pose_number": pose.pose_number,
        "dump": str(pose.dump_path),
    }


def _pose(entry):
    return Chem.Mol(base64.b64decode(entry["coordinates"]))


def _underfunded_paths(targets, job, edge_cap):
    """Replay the planner's primary-edge usage at each budget rejection."""
    if "insufficient_path_budget" not in job.rejected.values():
        return
    used = set()
    for target in targets:
        if target in job.paths:
            used.update(frozenset(pair) for pair in pairwise(job.paths[target]))
        elif job.rejected.get(target) == "insufficient_path_budget":
            yield target, edge_cap - len(used)


def _unattempted(record):
    return not (record.fep_attempt_ids or record.helper_attempt_ids or record.fep_reused)


def _next_queues(original, queues, records, underfunded, edges):
    """Merge untouched and budget-deferred targets in the original shortlist order."""
    eligible = {k for k, previous in underfunded.items() if edges > previous}
    for pid, order in original.items():
        pending = set(queues[pid]) | eligible
        queues[pid] = [k for k in order if k in pending and _unattempted(records[k])]


def _requeue(queue, targets, records):
    """Undo only provisional decisions. Keep the original mapping diagnostics."""
    pending = tuple(k for k in targets if _unattempted(records[k]))
    for k in pending:
        records[k] = replace(records[k], fep_reason="shortlisted_not_run")
    queue[:] = list(dict.fromkeys((*pending, *queue)))
    return pending


def _recovery_candidates(paths, queue, records):
    """Another parent may have spent the surplus since these paths passed preflight."""
    targets = tuple(k for k in paths if k in queue)
    if not targets:
        return (), ()
    bridges = {k for target in targets for k in paths[target][1:-1]} - paths.keys()
    helpers = tuple(k for k in queue if k in bridges and _unattempted(records[k]))
    return targets, helpers


class Search:
    audit = None

    def __init__(
        self, out: Path, config, runtime, seed, core, box, receptor, protocol, *, audit=None
    ):
        self.out, self.config, self.runtime = out, config, runtime
        self.seed = Parent("seed", seed, core, "")
        self.box, self.receptor, self.protocol = box, receptor, protocol
        self.db = State(out / "state.sqlite", config)
        self.budget = DockingBudget(out / "state.sqlite", config.budget.max_docking_evaluations)
        self.history, self.poses, self.edges, self.observations = {}, {}, {}, []
        self._quarantine = ()
        self._verification_attempts = set()
        self.seen = {canonical(seed)}
        self.other_origins = set()
        self.seed_pools = {}
        self.allocations = {}
        self.audit = audit
        self.errors = []
        self.result = None
        self.files = {}

    def usage(self):
        return dict(
            self.runtime.usage(),
            docking_evaluations=self.budget.counts().started,
            rbfe_edges=self.db.count(),
        )

    def counts_by_generation(self):
        """Compare to the hypothetical cost of one direct edge per proposal, without running it."""
        if self.result is None:
            return []
        excluded = self._fit().excluded
        latest = {d.candidate.pose_id for d in self.result.finals}
        history = {**self.history, max(self.result.files): self.result.records}
        stats = []
        for generation, rows in sorted(history.items()):
            charged = [e for e in self.edges.values() if e["generation"] == generation]
            stats.append(
                {
                    "generation": generation,
                    **self.allocations.get(generation, {}),
                    "completed": generation in self.history,
                    "generated": len(rows),
                    "predock_filtered": sum(bool(r.filter_reasons) for r in rows),
                    "filter_reasons": dict(Counter(k for r in rows for k in r.filter_reasons)),
                    "docking_accepted": sum(r.docking_score is not None for r in rows),
                    "fep_endpoints": sum(bool(r.fep_attempt_ids) for r in rows),
                    "new_edges": len(charged),
                    "qc_passed_edges": sum(
                        "ddg" in e and not e["reason"] and e["calculation_id"] not in excluded
                        for e in charged
                    ),
                    "templates": sum(r.is_template for r in rows),
                    "finals": sum(r.candidate.pose_id in latest for r in rows),
                    "direct_edge_difference_vs_all": len(rows) - len(charged),
                }
            )
            if self.config.boltz2.enabled:
                stats[-1].update(
                    boltz2_candidates=sum(r.docking_rank is not None for r in rows),
                    boltz2_scored=sum(r.boltz2_affinity is not None for r in rows),
                    boltz2_failed=sum(r.fep_reason == "boltz2_failed" for r in rows),
                    boltz2_shortlisted=sum(
                        r.boltz2_rank is not None
                        and r.boltz2_rank <= self.config.docking.shortlist_per_parent
                        for r in rows
                    ),
                )
        return stats

    def _fit(self):
        fit = fit_network(
            "seed",
            self.observations,
            protocol=self.protocol,
            cycle_z_max=self.config.rbfe.cycle_z_max,
            quarantined=self._quarantine,
        )
        self._quarantine = tuple(c for c in fit.cycles if c.inconsistent)
        return fit

    def _dock(self, parent, name, control, mols, cores):
        request = [
            parent.name,
            key(Chem.MolToMolBlock(parent.mol)),
            [(k, canonical(m), cores[k]) for k, m in mols.items()],
        ]
        cached = self.db.get(name, request)
        if cached is not None:
            return cached
        failure = self.db.get("failure-" + name, request)
        if failure is not None:
            raise DockingError(name, failure["reason"])
        for retry in range(self.config.budget.max_transient_retries + 1):
            batch = name if not retry else f"{name}-retry{retry}"
            limits = self.config.budget
            if limits.max_wall_hours is not None or limits.max_gpu_hours is not None:
                # Cached results above need no GPU. Check admission before
                # converting the reserved batch into charged evaluations.
                self.runtime.check(1)
            if retry and not self.budget.reserve_extra(
                batch, kind="retry", input_ids=[control, *mols]
            ):
                break
            claimed = self.budget.start(batch)
            if not claimed:
                continue
            if claimed != (control, *mols):
                raise ValueError("Docking reservation differs from generated inputs")
            try:
                result = docking.dock_batch(
                    self.out / "docking" / batch,
                    receptor=self.receptor,
                    parent_id=control,
                    parent=parent.mol,
                    candidates=mols,
                    box=self.box,
                    config=self.config,
                    run=self.runtime,
                    seed=_number(self.config.seed, batch),
                    cores={control: parent.core, **cores},
                    seed_pose=self.seed.mol,
                    seed_core=self.seed.core,
                )
                if result.keys() != set(claimed):
                    raise ValueError("Missing docking outcomes")
                data = {k: _encode(v) for k, v in result.items()}
                self.db.put(name, request, data)
                return data
            except subprocess.CalledProcessError as exc:
                transient = (
                    exc.returncode in (-9, 137) or "out of memory" in str(exc.stderr).lower()
                )
                self.runtime.emit(
                    "docking_error", batch=batch, returncode=exc.returncode, transient=transient
                )
                if not transient:
                    self.db.put("failure-" + name, request, {"reason": "docking_process_failed"})
                    raise DockingError(name, "docking_process_failed") from exc
        raise DockingError(name, "docking_retry_exhausted")

    def _bridge(self, parent, name, mol):
        reasons = screen(mol, self.config.predock_filter)
        if reasons:
            self.runtime.emit(
                "intermediate_rejected",
                intermediate=name,
                reason="predock_filtered",
                filter_reasons=reasons,
            )
            return None
        core = ()
        if parent.core:
            core = bridge_core(Chem.RemoveAllHs(parent.mol), parent.core, mol)
            if core is None:
                return None
        excluded = docking_core.screened_out(
            self.db, name, parent.mol, parent.core, self.config, {name: mol}
        )
        if name in excluded:
            self.runtime.emit("intermediate_rejected", intermediate=name, reason=excluded[name])
            return None
        control = name + "-control"
        if not self.budget.reserve_extra(name, kind="intermediate", input_ids=[control, name]):
            return None
        try:
            data = self._dock(parent, name, control, {name: mol}, {name: core})
        except DockingError as exc:
            self.runtime.emit("intermediate_rejected", intermediate=name, reason=exc.reason)
            return None
        if "score" in data[control] and "score" in data[name]:
            return _pose(data[name])
        return None

    def _attempted(self, pid, used):
        if self.config.budget.max_wall_hours is not None and (
            used // 64 > (self.attempts[pid] - self.offsets[pid]) // 64
        ):
            self.runtime.check()
        self.attempts[pid] = max(self.attempts[pid], self.offsets[pid] + used)

    def _generate(self, generation, parents, resample, records):
        with outside_neighborhood(
            self.out, generation, resample, biohop=self.config.biohop.enabled
        ) as outside:
            return self._draw(generation, parents, resample, records, outside)

    def _draw(self, generation, parents, resample, records, outside):
        cfg = self.config
        # Preserve the original draw sizes before filtering frees unused docking
        # slots. A sparse (even empty) batch can consume the entire attempt
        # budget. Replaying it must use the same model requests and offsets.
        checkpoint = f"generation-slots-{generation:04d}-r{int(resample)}"
        request = [sorted(parents), self.offsets, cfg.model_dump(mode="json")]
        saved = self.db.get(checkpoint, request)
        if saved is None:
            batches = reserve_generation(
                cfg, self.budget, generation=generation, parents=list(parents), resample=resample
            )
            self.db.put(checkpoint, request, [asdict(batch) for batch in batches])
        else:
            batches = [
                DockingBatch(
                    row["batch_id"],
                    row["parent_pose_id"],
                    row["control_id"],
                    tuple(row["proposal_ids"]),
                )
                for row in saved
            ]

        def register(parent, batch, name, item):
            pid = parent.name
            structure = "S" + key(item.smiles)[:24]
            candidate = Candidate(
                structure, "", pid, generation, parent.lineage or structure, item.mol
            )
            reasons = screen(item.mol, cfg.predock_filter)
            origin = {}
            if cfg.biohop.enabled:
                origin = self.seed_pools[generation, pid].seeds[item.seed_id].origin(item)
            records[name] = GenerationRecord(
                candidate,
                name,
                batch.batch_id,
                None,
                "predock_filtered" if reasons else "docking_incomplete",
                filter_reasons=reasons,
                fep_reason="predock_filtered" if reasons else "",
                edit_site=item.site,
                attempt=item.attempt + self.offsets[pid],
                **origin,
            )

        streams = {}
        for pid in sorted(parents):
            p = parents[pid]
            total = sum(len(b.proposal_ids) for b in batches if b.parent_pose_id == pid)
            if cfg.biohop.enabled:
                if not total:
                    continue
                if (generation, pid) not in self.seed_pools:
                    self.seed_pools[generation, pid] = SeedPool(
                        p,
                        generation,
                        cfg,
                        self.db,
                        self.runtime,
                        self.receptor,
                        self.box,
                        self.seed,
                    )
                pool = self.seed_pools[generation, pid]
                slots = (
                    (batch, name)
                    for batch in batches
                    if batch.parent_pose_id == pid
                    for name in batch.proposal_ids
                )

                def on_draw(item, slots=slots, p=p):
                    # Preserve partially generated waves before invoking the next provider.
                    batch, name = next(slots)
                    register(p, batch, name, item)

                draws = pool.draw(
                    count=total,
                    on_draw=on_draw,
                    resample=resample,
                    offset=self.offsets[pid],
                    seen=self.seen,
                    outside=outside,
                    origins=self.other_origins,
                    progress=lambda used, pid=pid: self._attempted(pid, used),
                    work=self.out / "generation" / f"g{generation:04d}-r{int(resample)}-{pid}",
                )
                streams[pid] = iter(draws)
                continue
            provider = generate
            options = {}
            if cfg.generation.provider != "rdkit_local":
                from leadopt.adapters import flowr

                provider = flowr.generate
                options = {
                    "run": self.runtime,
                    "receptor": self.receptor,
                    "work": self.out / "generation" / f"g{generation:04d}-r{int(resample)}-{pid}",
                }
            streams[pid] = provider(
                p.mol,
                config=cfg,
                fixed=p.core,
                seed=_number(cfg.seed, generation, pid, resample),
                seen=self.seen,
                limit=total,
                max_attempts=cfg.generation.max_attempts_per_parent - self.attempts[pid],
                progress=lambda used, pid=pid: self._attempted(pid, used),
                on_duplicate=lambda smiles, site, pid=pid: self.other_origins.add(
                    ("S" + key(smiles)[:24], generation, pid, site)
                ),
                on_outside=lambda attempt, *row, pid=pid: outside(
                    pid, self.offsets[pid] + attempt, *row
                ),
                **options,
            )
        sites, controls = {}, {}
        for batch in batches:
            pid = batch.parent_pose_id
            parent = parents[pid]
            proposed = {}
            rejected = Counter()
            filtered_count = 0
            generated = set()
            # Keep every proposal even if the generator or its docking process is interrupted.
            for name, item in zip(batch.proposal_ids, streams[pid], strict=False):
                if name not in records:
                    register(parent, batch, name, item)
                reasons = records[name].filter_reasons
                generated.add(item.smiles)
                if reasons:
                    filtered_count += 1
                    rejected.update(reasons)
                else:
                    proposed[name] = item
                self._attempted(pid, item.attempt)
            self.seen.update(generated)
            excluded = docking_core.screened_out(
                self.db,
                batch.batch_id,
                parent.mol,
                parent.core,
                cfg,
                {k: v.mol for k, v in proposed.items()},
            )
            for name, reason in excluded.items():
                del proposed[name]
                records[name] = replace(records[name], docking_reason=reason, fep_reason=reason)
            retained = self.budget.retain(batch.batch_id, tuple(proposed))
            if retained != tuple(proposed):
                raise ValueError("Generated IDs differ from reserved slots")
            if rejected:
                self.runtime.emit(
                    "predock_filtered",
                    generation=generation,
                    batch=batch.batch_id,
                    excluded=filtered_count,
                    admitted=len(proposed) + len(excluded),
                    filter_reasons=dict(rejected),
                )
            if excluded:
                self.runtime.emit(
                    "docking_core_rejected",
                    generation=generation,
                    batch=batch.batch_id,
                    min_core_atoms=docking_core.threshold(parent.mol, parent.core, cfg),
                    reasons=dict(Counter(excluded.values())),
                    admitted=len(proposed),
                )
            if not proposed:
                continue
            cores = {k: v.fixed for k, v in proposed.items()}
            self.cores.update(cores)
            try:
                data = self._dock(
                    parent,
                    batch.batch_id,
                    batch.control_id,
                    {k: v.mol for k, v in proposed.items()},
                    cores,
                )
            except DockingError as exc:
                for k in proposed:
                    records[k] = replace(records[k], docking_reason=exc.reason)
                raise
            control = data[batch.control_id]
            if "score" in control:
                controls[batch.batch_id] = control["score"]
            else:
                self.runtime.emit(
                    "control_rejected", batch=batch.batch_id, reason=control["reason"]
                )
            for name, item in proposed.items():
                row = data[name]
                candidate = records[name].candidate
                if "score" in row:
                    candidate = replace(candidate, pose_id=name, mol=_pose(row))
                sites[name] = item.site
                records[name] = replace(
                    records[name],
                    candidate=candidate,
                    docking_score=row.get("score"),
                    control_score=controls.get(batch.batch_id),
                    docking_reason=row.get("reason", ""),
                    raw_docking=tuple(DockingScore(**score) for score in row.get("raw", [])),
                    fep_reason="not_shortlisted" if "score" in control else "invalid_control",
                )
            self.runtime.emit(
                "docked",
                generation=generation,
                batch=batch.batch_id,
                generated=len(generated),
                docking_eligible=len(proposed),
                remaining_docking=self.budget.counts().remaining,
            )
        queues = {}
        for pid, parent in parents.items():
            group = [records[k] for k in sites if records[k].candidate.parent_pose_id == pid]
            queues[pid] = shortlist(
                group, parent=parent.mol, controls=controls, sites=sites, config=cfg
            )
            if not cfg.boltz2.enabled:
                for name in queues[pid]:
                    records[name] = replace(records[name], fep_reason="shortlisted_not_run")
        self.offsets = self.attempts.copy()
        if cfg.boltz2.enabled:
            from leadopt.adapters.boltz import screen as screen_boltz

            return screen_boltz(
                queues,
                records,
                generation=generation,
                resample=resample,
                out=self.out,
                receptor=self.receptor,
                config=cfg,
                db=self.db,
                runtime=self.runtime,
            )
        return queues

    def _admitted(self, job, generation):
        # The signal can arrive just after commit, or during analysis on resume
        # when native.execute no longer calls reserve. Read the durable decision.
        with closing(sqlite3.connect(self.db.path)) as db:
            return all(
                db.execute(
                    "SELECT generation, a, b, manifest, protocol FROM calculations WHERE id = ?",
                    (calc,),
                ).fetchone()
                == (generation, a, b, job.manifest_sha256, self.protocol)
                for calc, (a, b) in job.calculations.items()
            )

    def _route_base(self, parent_id, fit):
        """Dock against the generating parent, but measure from a connected node."""
        if self.config.schema_version == 2 and parent_id not in fit.estimates:
            return "seed"
        return parent_id

    def _check_anchors(self, job, records):
        limit = self.config.docking.max_pose_transfer_rmsd_A
        known = {**self.poses, "seed": self.seed.mol}
        for name in job.poses.keys() & known.keys():
            if not same_pose(job.poses[name], known[name], max_rmsd=limit):
                raise ValueError(f"Changed pose for an existing network node: {name}")
        # A generated proposal retains its docking contract even if the
        # planner uses it only to connect another endpoint.
        helpers = {k for route in job.paths.values() for k in route[1:-1] if k in records}
        for name in sorted(job.paths.keys() | helpers):
            proposal = records[name].candidate
            pose = job.poses[name]
            if not same_pose(pose, proposal.mol, max_rmsd=limit):
                raise ValueError(f"Transferred pose differs from the accepted docking pose: {name}")
            if self.seed.core:
                if name not in self.cores:
                    raise ValueError(f"Missing fixed core mapping: {name}")
                pairs = list(zip(self.seed.core, self.cores[name], strict=True))
                if (
                    core_rmsd(self.seed.mol, pose, [pairs])
                    > self.config.generation.max_fixed_core_rmsd_A
                ):
                    raise ValueError(f"Transferred fixed core displaced from the seed: {name}")
        fit = self._fit()
        for target, route in job.paths.items():
            parent = records[target].candidate.parent_pose_id
            base = self._route_base(parent, fit)
            if base != route[0] and not prefix(base, route[0], fit, self.observations):
                if base != parent:
                    raise ValueError("An exploratory parent's child needs a seed-connected route")
                raise ValueError("No validated prefix to the proposed extension")

    def _compute(self, job, generation, records):
        self._check_anchors(job, records)
        production = job.work / "production.json"
        partial = job.work / "partial.json"
        checkpoint = "partial-" + job.work.name
        request = [generation, job.manifest_sha256, job.calculations, self.protocol]
        fingerprint = self.db.get(checkpoint, request)
        if fingerprint and (not partial.is_file() or digest(partial) != fingerprint):
            raise ValueError("Missing or changed partial result on resume")
        published = production.is_file() or partial.is_file()
        if published and not self._admitted(job, generation):
            raise ValueError("Uncharged production result")
        pending = getattr(self.runtime, "pending_rbfe", None)
        recovering = pending and pending["network"] == job.work.name
        if recovering and pending["stage"] == "analysis" and not production.is_file():
            raise ValueError("Missing production result for pending analysis")
        if recovering:
            self.runtime.replaying = False

        def unfinished():
            self.runtime.pending_rbfe = {
                "network": job.work.name,
                "stage": "analysis" if production.is_file() else "production",
                "generation": generation,
            }

        # Replaying an existing production marker never incurs a second charge.
        def reserve(active):
            self.runtime.check_rbfe(self.config.resources.rbfe_gpu_limit, work=active.work)
            self.db.reserve(generation, active, self.protocol)
            self.runtime.emit(
                "admitted",
                generation=generation,
                edges=len(active.edges),
                endpoints=len(active.endpoints),
                usage=self.usage(),
            )

        try:
            # Reading a finished job does not require a fresh production window.
            # A new one must fit the shutdown margin even before GPU preflight.
            if not published:
                # Reconstruct the rejected round without a GPU call so the
                # pending replacement's CPU analysis remains reachable.
                if recorded_rejection(job) and not self._admitted(job, generation):
                    raise native.PreparationError(
                        f"Native preparation already rejected this network: {job.work.name}"
                    )
                self.runtime.check_rbfe(self.config.resources.rbfe_gpu_limit, work=job.work)
            report = native.execute(
                job, config=self.config, protocol=self.protocol, run=self.runtime, reserve=reserve
            )
        except (BudgetStop, KeyboardInterrupt):
            if self._admitted(job, generation):
                unfinished()
                incomplete = QCReport((), {k: ("incomplete",) for k in job.calculations})
                self._record(job, generation, records, incomplete)
            else:
                for target in job.endpoints:
                    records[target] = replace(records[target], fep_reason="not_admitted")
            raise
        except (subprocess.CalledProcessError, OSError, RuntimeError, ValueError, TypeError) as exc:
            # A failed process can belong to preparation, production or analysis.
            # Only the committed path proves the MD attempt consumed the budget.
            if not self._admitted(job, generation):
                if not isinstance(exc, (native.PreparationError, subprocess.CalledProcessError)):
                    raise
                self.runtime.emit("preparation_rejected", reason=str(exc), endpoints=job.endpoints)
                for target in job.endpoints:
                    records[target] = replace(records[target], fep_reason="preparation_rejected")
                return False
            report = QCReport(
                (),
                {k: ("execution_failed",) for k in job.calculations},
                f"MD or analysis failed: {job.work.name} ({exc})",
            )
        self._record(job, generation, records, report)
        if error := getattr(report, "execution_error", None):
            if not report.observations or not partial.is_file():
                # Retrying could change the evidence. Do not commit dependent
                # waves, parent choices or generation reservations yet.
                unfinished()
                raise PendingExecution(error)
            if not fingerprint:
                self.db.put(checkpoint, request, digest(partial))
            self.errors.append(error)
        if recovering:
            self.runtime.pending_rbfe = None
            recovery = getattr(self.runtime, "analysis_only", None)
            if recovery and recovery.work == job.work:
                # Publish the recovered evidence at the original budget stop.
                raise BudgetStop(recovery.stop_reason)
        return True

    def _record(self, job, generation, records, report):
        before = self._fit()
        prior = tuple(self.observations)
        # Keep the first checked input as the coordinate reference. Repeated
        # transfers may each differ by a fraction of an SDF rounding unit.
        for name, pose in job.poses.items():
            self.poses.setdefault(name, pose)
        self.observations.extend(report.observations)
        passed = {obs.calculation_id: obs for obs in report.observations}
        by_pair = {}
        for calc, (a, b) in job.calculations.items():
            by_pair[frozenset((a, b))] = calc
            row = {
                "calculation_id": calc,
                "generation": generation,
                "a": a,
                "b": b,
                "protocol": self.protocol,
                "reason": ",".join(report.rejected.get(calc, ())),
            }
            if calc in passed:
                row.update(asdict(passed[calc]))
            self.edges[calc] = row
        for target, path in job.paths.items():
            origin = path[0]
            ids = tuple(by_pair[frozenset(pair)] for pair in pairwise(path))
            # Some bridges have proposal rows of their own. Show only the
            # admitted prefix to each, never downstream attempts or failures.
            for i, helper in enumerate(path[1:-1], 1):
                if helper not in records or helper in job.paths:
                    continue
                row = records[helper]
                if row.helper_attempt_ids or row.fep_attempt_ids or row.fep_reused:
                    continue
                causes = [r for k in ids[:i] for r in report.rejected.get(k, ())]
                records[helper] = replace(
                    row,
                    helper_attempt_ids=ids[:i],
                    fep_path=tuple(path[: i + 1]),
                    fep_origin=origin,
                    fep_reason=",".join(causes) or "intermediate_only",
                )
            reasons = [reason for i in ids for reason in report.rejected.get(i, ())]
            record = records[target]
            source = self._route_base(record.candidate.parent_pose_id, before)
            reused = ()
            if source != path[0]:
                existing = prefix(source, path[0], before, prior)
                if not existing:
                    raise ValueError("Disconnected path prefix")
                via, reused = existing
                path = (*via[:-1], *path)
            candidate = replace(record.candidate, mol=self.poses[target])
            cached = record.candidate.chemistry
            if cached.data is not None and canonical(candidate.mol) == cached.data.smiles:
                candidate.chemistry.store(cached.rules, cached.data)
            records[target] = replace(
                record,
                candidate=candidate,
                fep_attempt_ids=ids,
                fep_path=tuple(path),
                fep_origin=origin,
                fep_reused=bool(reused),
                reused_ids=reused,
                fep_reason=",".join(reasons),
            )

    def _evaluate(self, n, parents, records, queues, wave, endpoints, edges, *, prior=None):
        """Redistribute spare slots and return the last budget-only refusals."""
        round_no = 0
        retry = {}
        deferred = {}
        prior = dict(prior or {})
        # A parent can exhaust its local redistribution queue before the
        # generation releases the resample hold. Preserve that evidence.
        underfunded = {}
        redistributing = False
        exploratory = self.config.schema_version == 2
        order = sorted(parents)
        if exploratory and order:
            # Rotate priority when an explicit cap cannot cover every parent.
            offset = max(n - 2, 0) % len(order)
            order = order[offset:] + order[:offset]
        served = Counter(
            r.candidate.parent_pose_id
            for r in records.values()
            if exploratory and r.fep_attempt_ids
        )
        while endpoints > 0 and edges > 0:
            first = []
            if exploratory and not redistributing:
                first = [pid for pid in order if queues[pid] and not served[pid]]
                # Exhaust first choices before spending on seconds. A deferred
                # multi-edge path may fit once other parents used only one edge.
                if not first:
                    for pid in order:
                        if served[pid] or pid not in deferred:
                            continue
                        entries = deferred.pop(pid)
                        queues[pid].extend(
                            k
                            for k, previous in entries.items()
                            if edges > previous and _unattempted(records[k])
                        )
                        if queues[pid]:
                            first = [pid]
                            break
            if not any(queues.values()):
                # A parent's fair share may have been too small for a complete
                # bridge. Revisit only where the *remaining* allowance grew.
                if redistributing:
                    break
                for pid, entries in deferred.items():
                    queues[pid].extend(
                        k
                        for k, previous in entries.items()
                        if edges > previous and _unattempted(records[k])
                    )
                if not any(queues.values()):
                    break
                redistributing = True
            active = first or [pid for pid in order if queues[pid]]
            if exploratory:
                active.sort(key=lambda pid: served[pid])
            for i, pid in enumerate(active):
                if not endpoints or not edges:
                    return underfunded
                p = parents[pid]
                queue = queues[pid]
                if redistributing:
                    # Earlier parents can spend the surplus in this same round.
                    queue[:] = [k for k in queue if edges > deferred[pid][k]]
                    if not queue:
                        continue
                count = len(active) - i
                share = edges if redistributing else ceil(edges / count)
                if prior:
                    # The generation balance may have grown while this
                    # parent's share is unchanged or has already shrunk.
                    for k in tuple(queue):
                        if prior.get(k, 0) >= share:
                            deferred.setdefault(pid, {})[k] = prior[k]
                            queue.remove(k)
                    if not queue:
                        continue
                limit = min(ceil(endpoints / count), share)
                if exploratory and len(parents) > 1 and not served[pid]:
                    limit = 1
                work = self.out / "networks" / f"g{n:04d}-{wave}-{round_no:03d}-{pid}"
                # A failed multi-edge preflight can still identify complete paths.
                # Rebuild those once in isolation, with no optional new closures.
                recovering, helpers = _recovery_candidates(retry.pop(pid, {}), queue, records)
                targets = recovering or tuple(queue)
                if recovering:
                    limit = min(limit, len(recovering))
                fit = self._fit() if exploratory or self.observations else None
                base = self._route_base(pid, fit)
                source_pose = self.seed.mol if base != pid else p.mol
                origin, pose = base, source_pose
                if base != pid:
                    self.runtime.emit("seed_anchor", parent=pid, generation=n, origin=base)
                blocked = self.audit.blocked if self.audit else set()
                prefer_history = False
                if not recovering and self.observations:
                    anchors = {k: self.poses[k] for k in fit.nodes if k != base and k in self.poses}
                    if base in fit.nodes and anchors:
                        prefer_history = self.audit is not None
                        for index, target in enumerate(targets):
                            via = extension(
                                source_pose,
                                records[target].candidate.mol,
                                available_anchors(anchors, target, blocked),
                                self.receptor,
                                self.config,
                                direct_blocked=frozenset((base, target)) in blocked,
                            )
                            if not via:
                                continue
                            # Plan the higher-priority prefix first. Leave the
                            # anchored endpoint queued for its one-edge job.
                            if index:
                                targets = targets[:index]
                            else:
                                origin, pose = via, anchors[via]
                                targets = (target,)
                                self.runtime.emit(
                                    "reuse_prefix", parent=pid, via=via, target=target
                                )
                            break
                edge_cap = 1 if origin != base else share
                for k in targets:
                    underfunded.pop(k, None)
                    prior.pop(k, None)
                job = native.plan(
                    work,
                    receptor=self.receptor,
                    parent_id=origin,
                    docking_parent_id=pid if exploratory else None,
                    parent=pose,
                    candidates={k: records[k].candidate.mol for k in (*targets, *helpers)},
                    helper_only=frozenset(helpers),
                    config=self.config,
                    max_edges=edge_cap,
                    audit=self.audit,
                    excluded=blocked,
                    prefer_history=prefer_history,
                    max_closures=0 if recovering else ceil(self.repair_remaining / count),
                    max_endpoints=limit,
                    intermediate_pose=lambda name, mol, p=p: self._bridge(p, name, mol),
                )
                route_base = base if exploratory else None
                reasons = (
                    self.audit.collect(work, records, route_base=route_base) if self.audit else {}
                )
                if job is None:
                    if prefer_history and "retry_with_history" in reasons.values():
                        continue
                    if not recovering and origin == base:
                        # Without diagnostics keep the old in-wave estimate,
                        # but only explicit budget refusals cross the barrier.
                        mapping = self.config.mapping
                        possible = (
                            not self.audit
                            and (mapping.intermediates != "off" or len(targets) > 1)
                            and share <= mapping.max_intermediates_per_path
                        )
                        for k in targets:
                            if reasons.get(k) == "insufficient_path_budget":
                                underfunded[k] = share
                            elif not possible:
                                continue
                            if share < edges:
                                deferred.setdefault(pid, {})[k] = share
                    for k in targets:
                        records[k] = replace(
                            records[k], fep_reason=reasons.get(k, "no_feasible_path")
                        )
                        queue.remove(k)
                    continue
                if not job.endpoints or not set(job.endpoints) <= set(targets):
                    raise ValueError("Unplanned endpoint")
                if not 0 < len(job.edges) <= edge_cap or len(job.endpoints) > limit:
                    raise ValueError("Native route exceeds the current parent allocation")
                for k in job.endpoints:
                    queue.remove(k)
                for k, reason in job.rejected.items():
                    if reason in {"allocation_limit", "intermediate_only"}:
                        continue
                    if k in targets and k in queue:
                        queue.remove(k)
                        records[k] = replace(records[k], fep_reason=reason)
                admitted = self._compute(job, n, records)
                if not admitted and self.audit and (issues := failed_mappings(job)):
                    # No reservation has been made. Each retry must remove a
                    # newly failed pair and re-export the whole input afresh.
                    if any(frozenset((e["a"], e["b"])) in blocked for e in issues):
                        raise ValueError("Rejected mapping reappeared in native preflight")
                    self.audit.record_rejections(
                        work, origin, records, issues, route_base=route_base
                    )
                    pending = _requeue(queue, targets, records)
                    self.runtime.emit("preparation_replan", endpoints=pending, parent=pid)
                    continue
                # Only a surviving plan establishes a meaningful per-target
                # allowance. A discarded plan would leave stale retry entries.
                if not recovering and origin == base:
                    for k, available in _underfunded_paths(targets, job, edge_cap):
                        underfunded[k] = available
                        if not redistributing and available < edges:
                            deferred.setdefault(pid, {})[k] = available
                if admitted:
                    # Only a committed route consumes a shortlisted bridge.
                    queue[:] = [k for k in queue if job.rejected.get(k) != "intermediate_only"]
                    endpoints -= len(job.endpoints)
                    served[pid] += len(job.endpoints)
                    edges -= len(job.edges)
                    overhead = len(job.edges) - len(job.endpoints)
                    self.repair_remaining = max(0, self.repair_remaining - overhead)
                elif not recovering and (survivors := surviving_endpoints(job)):
                    pending = _requeue(queue, survivors, records)
                    if pending:
                        retry[pid] = {k: job.paths[k] for k in pending}
                        self.runtime.emit("preparation_replan", endpoints=pending, parent=pid)
            round_no += 1
        return underfunded

    def _verify_cycles(self, n, records, edge_limit):
        """Reconnect current held endpoints through one unused direct edge each."""
        spent = sum(e["generation"] == n for e in self.edges.values())
        spare = min(
            self.repair_remaining,
            edge_limit - spent,
            total_edge_limit(self.config) - len(self.edges),
        )
        if spare <= 0:
            return
        fit = self._fit()
        if not self._quarantine:
            return
        for target in sorted(k for k, r in records.items() if r.fep_attempt_ids):
            old = records[target]
            parent = old.candidate.parent_pose_id
            if (
                old.candidate.generation != n
                or (n, target) in self._verification_attempts
                or target not in self.poses
                or self._route_base(parent, fit) not in fit.estimates
                or fit.contrast("seed", target).status != "pending"
            ):
                continue
            blocked = {frozenset((e["a"], e["b"])) for e in self.edges.values()}
            if self.audit:
                blocked.update(self.audit.blocked)
            anchors = {
                a: self.poses[a]
                for a in fit.nodes
                if a in self.poses and frozenset((a, target)) not in blocked
            }
            child = self.poses[target]
            job = None
            while anchors:
                via = verification_anchor(
                    parent, target, child, anchors, self.receptor, self.config
                )
                if not via:
                    break
                work = self.out / "networks" / f"g{n:04d}-verify-{key([via, target])[:24]}"
                job = native.plan(
                    work,
                    receptor=self.receptor,
                    parent_id=via,
                    parent=anchors.pop(via),
                    candidates={target: child},
                    config=self.config,
                    max_edges=1,
                    audit=self.audit,
                    excluded=self.audit.blocked if self.audit else (),
                    max_endpoints=1,
                    max_closures=0,
                    intermediate_pose=lambda *_: None,
                )
                if self.audit:
                    self.audit.collect(work, records, route_base=self._route_base(parent, fit))
                if (
                    job is not None
                    or not self.audit
                    or frozenset((via, target)) not in self.audit.blocked
                ):
                    break
            self._verification_attempts.add((n, target))
            if job is None:
                continue
            if (
                job.paths != {target: (via, target)}
                or job.endpoints != (target,)
                or len(job.edges) != 1
                or frozenset(job.edges[0]) != frozenset((via, target))
            ):
                raise ValueError("Unexpected verification route")
            trial = {target: old}
            try:
                self._compute(job, n, trial)
            finally:
                if job.calculations.keys() <= self.edges.keys():
                    self.repair_remaining -= 1
                    spare -= 1
                    fit = self._fit()
                    verified = trial[target]
                    records[target] = replace(
                        verified if target in fit.estimates else old,
                        fep_attempt_ids=(*old.fep_attempt_ids, *job.calculations),
                        fep_reason=verified.fep_reason,
                    )
                    self.runtime.emit(
                        "cycle_verification",
                        generation=n,
                        target=target,
                        original_path=old.fep_path,
                        original_attempts=old.fep_attempt_ids,
                        original_reused=old.reused_ids,
                        verification_path=verified.fep_path,
                        verification_attempts=verified.fep_attempt_ids,
                        verification_reused=verified.reused_ids,
                        status=fit.contrast("seed", target).status,
                    )
            if spare <= 0:
                return

    def _admissible(self, records):
        if self.config.schema_version == 2:
            return has_template_gain(records.values(), self._fit(), self.config)
        return next_templates(
            [r.candidate for r in records.values() if r.fep_attempt_ids], self._fit(), self.config
        )

    def _explore(self, n, parents, records):
        self.attempts = dict.fromkeys(parents, 0)
        self.offsets = self.attempts.copy()
        self.cores = {}
        cfg = self.config
        if cfg.schema_version == 2:
            limits = self.db.start_generation(n, sorted(parents))
            self.allocations[n] = {
                "parent_count": len(parents),
                "parent_ids": sorted(parents),
                "fep_endpoint_limit": limits.endpoints,
                "rbfe_edge_limit": limits.edges,
                "repair_priority": limits.repair_priority,
            }
        else:
            limits = fep_limits(cfg, remaining_edges=total_edge_limit(cfg) - len(self.edges))
        self.repair_remaining = limits.repair_priority
        self.runtime.emit("generation", generation=n, parents=list(parents), limits=asdict(limits))
        queues = self._generate(n, parents, False, records)
        original = {pid: tuple(queue) for pid, queue in queues.items()}
        underfunded = self._evaluate(
            n, parents, records, queues, "first", limits.initial_endpoints, limits.initial_edges
        )
        self._verify_cycles(n, records, limits.initial_edges)
        # On resume the database may already include later waves. Count only
        # replayed attempts through this barrier, including cycle verification.
        edges = limits.edges - sum(e["generation"] == n for e in self.edges.values())
        endpoints = limits.endpoints - sum(bool(r.fep_attempt_ids) for r in records.values())
        if edges > 0 and endpoints > 0:
            if self._admissible(records):
                if limits.held_endpoint:
                    _next_queues(original, queues, records, underfunded, edges)
                    self._evaluate(
                        n, parents, records, queues, "next", endpoints, edges, prior=underfunded
                    )
            elif cfg.search.max_resamples_without_promotion:
                q = self._generate(n, parents, True, records)
                self._evaluate(n, parents, records, q, "resample", endpoints, edges)
        self._verify_cycles(n, records, limits.edges)

    def _publish(self, fit):
        self.files = publish(
            self.out,
            result=self.result,
            history=self.history,
            fit=fit,
            edges=list(self.edges.values()),
            poses=self.poses,
            other_origins=sorted(self.other_origins),
            biohop=self.config.biohop.enabled,
            boltz2=self.config.boltz2.enabled,
            schema_version=self.config.schema_version,
        )
        self.files["generations"] = "generations"
        if self.audit:
            self.files.update(self.audit.publish(self.out))
        if self.config.biohop.enabled:
            n = max(self.result.files)
            pools = [pool for (generation, _), pool in self.seed_pools.items() if generation == n]
            if pools:
                write_seed_ledger(self.out / "generations" / f"{n:04d}", pools, self.result.records)

    def _snapshot(self, n, records):
        """Publish the current evidence without choosing parents or completing the generation."""
        fit = self._fit()
        rows = tuple(records.values())
        history = {**self.history, n: rows}
        verified = (
            r.candidate
            for group in history.values()
            for r in group
            if (r.fep_attempt_ids or r.fep_reused) and r.fep_reason != "incomplete"
        )
        finals = tuple(final_candidates(verified, fit, self.config))
        final_ids = {d.candidate.pose_id for d in finals}
        files = {
            i: write_generation_csv(
                self.out, i, group, fit=fit, config=self.config, final_pose_ids=final_ids
            )
            for i, group in history.items()
        }
        recommendations = ()
        if self.config.schema_version == 2:
            # An interrupted generation cannot overturn a committed recommendation.
            recommendations = tuple(
                ranked_candidates(
                    (r for group in self.history.values() for r in group),
                    fit,
                    self.config,
                    recommend=True,
                )
            )
        self.result = GenerationResult(rows, (), finals, files, recommendations)
        self._publish(fit)

    def generation(self, n, parents):
        records = {}
        try:
            self._explore(n, parents, records)
            fit = self._fit()
            self.result = finish_generation(
                self.out,
                n,
                records.values(),
                previous=self.history,
                fit=fit,
                config=self.config,
                write_csv=not getattr(self.runtime, "replaying", False),
            )
        except (
            BudgetStop,
            KeyboardInterrupt,
            RuntimeError,
            OSError,
            ValueError,
            subprocess.CalledProcessError,
        ):
            if records and not getattr(self.runtime, "replaying", False):
                self._snapshot(n, records)
            raise
        finally:
            # Do not flag a transiently rejected bundle if isolated replanning
            # recovered all of its endpoints. Unresolved failures stay visible.
            failed = [k for k, r in records.items() if r.fep_reason == "preparation_rejected"]
            if failed:
                self.errors.append(f"Unresolved native preparation for {', '.join(failed)}")
        self.history[n] = self.result.records
        if self.result.files:
            self._publish(fit)
        self.runtime.emit(
            "generation_completed",
            generation=n,
            generated=len(records),
            n_templates=len(self.result.templates),
            n_final=len(self.result.finals),
            usage=self.usage(),
        )
        selected = {}
        for row in self.result.templates:
            c = row.candidate
            # _record binds FEP endpoints to their validated RBFE input.
            # An unmeasured template retains its accepted docking conformer.
            selected[c.pose_id] = Parent(c.pose_id, c.mol, self.cores[c.pose_id], c.lineage)
        return selected

    def _docking_exhausted(self, next_generation):
        if self.budget.counts().started + 2 <= self.config.budget.max_docking_evaluations:
            return False
        # The final affordable batch can be interrupted between charging the
        # ledger and writing its checkpoint. Revisit it to report the original
        # proposals even when a fresh retry would exceed the remaining budget.
        with closing(sqlite3.connect(self.db.path)) as db:
            return (
                db.execute(
                    "SELECT 1 FROM docking_batches WHERE state='started' "
                    "AND kind='candidate' AND batch_id GLOB ? LIMIT 1",
                    (f"g{next_generation:04d}-p*-r0-b*",),
                ).fetchone()
                is None
            )

    def run(self):
        parents = {"seed": self.seed}
        cfg = self.config.search
        best = None
        stale = 0
        for n in range(1, cfg.max_generations + 1):
            self.runtime.check()
            parents = self.generation(n, parents)
            score = self.result.finals[0].seed_bound if self.result.finals else None
            if (
                score is not None
                and cfg.target_vs_seed_kcal_mol is not None
                and score <= cfg.target_vs_seed_kcal_mol
            ):
                return "target_reached"
            if score is not None and (
                best is None or (score < best and best - score >= cfg.min_best_gain_kcal_mol)
            ):
                best, stale = score, 0
            elif best is not None:
                stale += 1
                if stale >= cfg.stop_after_stale_generations:
                    return "stale_generations"
            if not self.result.records:
                return "candidates_exhausted"
            if all(r.filter_reasons for r in self.result.records):
                return "all_filtered"
            if n == cfg.max_generations:
                return "max_generations"
            if len(self.edges) >= total_edge_limit(self.config):
                return "max_rbfe_edges_total"
            if self._docking_exhausted(n + 1):
                return "max_docking_evaluations"
            if not parents:
                return "no_eligible_poses" if self.config.schema_version == 2 else "no_promotion"
        return "max_generations"
