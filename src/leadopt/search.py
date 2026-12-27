"""Deterministic generation barriers. No engine produces a promotion decision."""

import base64
import subprocess
from dataclasses import asdict, dataclass, replace
from itertools import islice, pairwise
from math import ceil
from pathlib import Path

from rdkit import Chem

from leadopt.adapters import docking, native
from leadopt.allocation import fep_limits, reserve_generation
from leadopt.artifacts import publish
from leadopt.chemistry.generate import canonical, generate
from leadopt.docking_budget import DockingBudget
from leadopt.generation import finish_generation
from leadopt.generation_csv import GenerationRecord
from leadopt.network import fit_network
from leadopt.selection import Candidate, next_templates
from leadopt.shortlist import shortlist
from leadopt.state import State, key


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
    if pose is None:
        return {"reason": ",".join(result.reasons) or "no_pose"}
    return {
        "score": pose.score,
        "coordinates": base64.b64encode(pose.mol.ToBinary()).decode("ascii"),
        "source": str(pose.source_path),
        "record": pose.record_index,
        "pose_number": pose.pose_number,
        "dump": str(pose.dump_path),
    }


def _pose(entry):
    return Chem.Mol(base64.b64decode(entry["coordinates"]))


class Search:
    def __init__(self, out: Path, config, runtime, seed, core, box, receptor, protocol):
        self.out, self.config, self.runtime = out, config, runtime
        self.seed = Parent("seed", seed, core, "")
        self.box, self.receptor, self.protocol = box, receptor, protocol
        self.db = State(out / "state.sqlite", config)
        self.budget = DockingBudget(out / "state.sqlite", config.budget.max_docking_evaluations)
        self.history, self.poses, self.edges, self.observations = {}, {}, {}, []
        self.seen = {canonical(seed)}
        self.errors = []
        self.result = None
        self.files = {}

    def usage(self):
        return dict(
            self.runtime.usage(),
            docking_evaluations=self.budget.counts().started,
            rbfe_edges=self.db.count(),
        )

    def _fit(self):
        return fit_network(
            "seed",
            self.observations,
            protocol=self.protocol,
            cycle_z_max=self.config.rbfe.cycle_z_max,
        )

    def _dock(self, parent, name, control, mols, cores):
        request = [
            parent.name,
            key(Chem.MolToMolBlock(parent.mol)),
            [(k, canonical(m), cores[k]) for k, m in mols.items()],
        ]
        cached = self.db.get(name, request)
        if cached is not None:
            return cached
        for retry in range(self.config.budget.max_transient_retries + 1):
            batch = name if not retry else f"{name}-retry{retry}"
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
                if not transient:
                    raise
        raise RuntimeError(f"Interrupted or failed docking without retry budget: {name}")

    def _bridge(self, parent, name, mol):
        core = ()
        if parent.core:
            query = Chem.MolFromSmarts(
                Chem.MolFragmentToSmarts(
                    Chem.RemoveAllHs(parent.mol), atomsToUse=list(parent.core), isomericSmarts=True
                )
            )
            if query is None:
                return None
            matches = mol.GetSubstructMatches(query, useChirality=True, maxMatches=2)
            original = Chem.RemoveAllHs(parent.mol).GetSubstructMatches(query, useChirality=True)
            orders = [m for m in original if set(m) == set(parent.core)]
            if len(matches) != 1 or len(orders) != 1:
                return None
            core = tuple(matches[0][orders[0].index(i)] for i in parent.core)
        control = name + "-control"
        if not self.budget.reserve_extra(name, kind="intermediate", input_ids=[control, name]):
            return None
        data = self._dock(parent, name, control, {name: mol}, {name: core})
        if "score" in data[control] and "score" in data[name]:
            return _pose(data[name])
        return None

    def _generate(self, generation, parents, resample):
        cfg = self.config
        batches = reserve_generation(
            cfg, self.budget, generation=generation, parents=list(parents), resample=resample
        )
        streams = {}
        for pid, p in parents.items():
            total = sum(len(b.proposal_ids) for b in batches if b.parent_pose_id == pid)
            streams[pid] = generate(
                p.mol,
                config=cfg,
                fixed=p.core,
                seed=_number(cfg.seed, generation, pid, resample),
                seen=self.seen,
                limit=total,
                max_attempts=cfg.generation.max_attempts_per_parent - self.attempts[pid],
            )
        records = {}
        sites, controls = {}, {}
        for batch in batches:
            pid = batch.parent_pose_id
            parent = parents[pid]
            proposals = list(islice(streams[pid], len(batch.proposal_ids)))
            keys = self.budget.trim(batch.batch_id, len(proposals))
            if not proposals:
                continue
            self.attempts[pid] = self.offsets[pid] + proposals[-1].attempt
            self.seen.update(item.smiles for item in proposals)
            proposed = dict(zip(keys, proposals, strict=True))
            cores = {k: v.fixed for k, v in proposed.items()}
            self.cores.update(cores)
            data = self._dock(
                parent,
                batch.batch_id,
                batch.control_id,
                {k: v.mol for k, v in proposed.items()},
                cores,
            )
            control = data[batch.control_id]
            if "score" in control:
                controls[batch.batch_id] = control["score"]
            else:
                self.runtime.emit(
                    "control_rejected", batch=batch.batch_id, reason=control["reason"]
                )
            for name, item in proposed.items():
                row = data[name]
                valid = "score" in row
                structure = "S" + key(item.smiles)[:24]
                c = Candidate(
                    structure,
                    name if valid else "",
                    pid,
                    generation,
                    parent.lineage or structure,
                    _pose(row) if valid else item.mol,
                )
                sites[name] = item.site
                records[name] = GenerationRecord(
                    c,
                    name,
                    batch.batch_id,
                    row.get("score"),
                    row.get("reason", ""),
                    fep_reason="not_shortlisted" if "score" in control else "invalid_control",
                )
            self.runtime.emit(
                "docked",
                generation=generation,
                batch=batch.batch_id,
                generated=len(proposed),
                remaining_docking=self.budget.counts().remaining,
            )
        queues = {}
        for pid, parent in parents.items():
            group = [r for r in records.values() if r.candidate.parent_pose_id == pid]
            queues[pid] = shortlist(
                group, parent=parent.mol, controls=controls, sites=sites, config=cfg
            )
        self.offsets = self.attempts.copy()
        return records, queues

    def _compute(self, job, generation, records):
        # Replaying an existing production marker never incurs a second charge.
        def reserve(active):
            self.runtime.check_rbfe(self.config.resources.rbfe_gpu_limit)
            self.db.reserve(generation, active, self.protocol)
            self.runtime.emit(
                "admitted",
                generation=generation,
                edges=len(active.edges),
                endpoints=len(active.endpoints),
                usage=self.usage(),
            )

        try:
            report = native.execute(
                job, config=self.config, protocol=self.protocol, run=self.runtime, reserve=reserve
            )
        except native.PreparationError as exc:
            self.runtime.emit("preparation_rejected", reason=str(exc), endpoints=job.endpoints)
            for target in job.endpoints:
                records[target] = replace(records[target], fep_reason="preparation_rejected")
            return False
        except subprocess.CalledProcessError as exc:
            from leadopt.adapters.results import QCReport

            self.errors.append(f"MD or analysis failed: {job.work.name} ({exc.returncode})")
            report = QCReport((), {k: ("execution_failed",) for k in job.calculations})
        self.poses.update(job.poses)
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
            ids = tuple(by_pair[frozenset(pair)] for pair in pairwise(path))
            reasons = [reason for i in ids for reason in report.rejected.get(i, ())]
            record = records[target]
            records[target] = replace(
                record,
                candidate=replace(record.candidate, mol=job.poses[target]),
                fep_attempt_ids=ids,
                fep_reason=",".join(reasons),
            )
        return True

    def _evaluate(self, n, parents, records, queues, wave, endpoints, edges):
        """Redistribute spare slots, keeping the parent of each proposal fixed."""
        round_no = 0
        while endpoints > 0 and edges > 0 and any(queues.values()):
            active = [pid for pid in sorted(parents) if queues[pid]]
            for i, pid in enumerate(active):
                if not endpoints or not edges:
                    return
                p = parents[pid]
                queue = queues[pid]
                count = len(active) - i
                limit = min(ceil(endpoints / count), ceil(edges / count))
                work = self.out / "networks" / f"g{n:04d}-{wave}-{round_no:03d}-{pid}"
                job = native.plan(
                    work,
                    receptor=self.receptor,
                    parent_id=pid,
                    parent=p.mol,
                    candidates={k: records[k].candidate.mol for k in queue},
                    config=self.config,
                    max_edges=ceil(edges / count),
                    max_endpoints=limit,
                    intermediate_pose=lambda name, mol, p=p: self._bridge(p, name, mol),
                )
                if job is None:
                    for k in queue:
                        records[k] = replace(records[k], fep_reason="no_feasible_path")
                    queue.clear()
                    continue
                if not job.endpoints or not set(job.endpoints) <= set(queue):
                    raise ValueError("Unplanned endpoint")
                for k in job.endpoints:
                    queue.remove(k)
                for k, reason in job.rejected.items():
                    if k in queue and reason != "allocation_limit":
                        records[k] = replace(records[k], fep_reason=reason)
                if self._compute(job, n, records):
                    endpoints -= len(job.endpoints)
                    edges -= len(job.edges)
            round_no += 1

    def _admissible(self, records):
        return next_templates(
            [r.candidate for r in records.values() if r.fep_attempt_ids], self._fit(), self.config
        )

    def generation(self, n, parents):
        self.attempts = dict.fromkeys(parents, 0)
        self.offsets = self.attempts.copy()
        self.cores = {}
        cfg = self.config
        limits = fep_limits(cfg, remaining_edges=cfg.budget.max_rbfe_edges_total - len(self.edges))
        self.runtime.emit("generation", generation=n, parents=list(parents), limits=asdict(limits))
        records, queues = self._generate(n, parents, False)
        self._evaluate(
            n, parents, records, queues, "first", limits.initial_endpoints, limits.initial_edges
        )
        if self._admissible(records):
            self._evaluate(
                n, parents, records, queues, "next", limits.held_endpoint, limits.held_edge
            )
        elif cfg.search.max_resamples_without_promotion:
            # Use the unspent balance of this generation only. Never top up the limits.
            spent = sum(e["generation"] == n for e in self.edges.values())
            slots = sum(bool(r.fep_attempt_ids) for r in records.values())
            left = limits.initial_edges + limits.held_edge - spent
            if left and slots < cfg.rbfe.max_new_endpoints_per_generation:
                extra, q = self._generate(n, parents, True)
                records.update(extra)
                self._evaluate(
                    n,
                    parents,
                    records,
                    q,
                    "resample",
                    cfg.rbfe.max_new_endpoints_per_generation - slots,
                    left,
                )
        fit = self._fit()
        self.result = finish_generation(
            self.out, n, records.values(), previous=self.history, fit=fit, config=cfg
        )
        self.history[n] = self.result.records
        self.files = publish(
            self.out,
            result=self.result,
            history=self.history,
            fit=fit,
            edges=list(self.edges.values()),
            poses=self.poses,
        )
        self.files["generations"] = "generations"
        self.runtime.emit(
            "generation_completed",
            generation=n,
            generated=len(records),
            n_templates=len(self.result.templates),
            n_final=len(self.result.finals),
            usage=self.usage(),
        )
        return {
            c.pose_id: Parent(c.pose_id, self.poses[c.pose_id], self.cores[c.pose_id], c.lineage)
            for row in self.result.templates
            for c in (row.candidate,)
        }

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
            if len(self.edges) >= self.config.budget.max_rbfe_edges_total:
                return "max_rbfe_edges_total"
            if self.budget.counts().started + 2 > self.config.budget.max_docking_evaluations:
                return "max_docking_evaluations"
            if not self.result.records:
                return "candidates_exhausted"
            if not parents:
                return "no_promotion"
        return "max_generations"
