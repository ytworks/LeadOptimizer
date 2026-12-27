"""Expand a template into independently editable seeds without adding FEP parents."""

import base64
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import islice
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

from rdkit import Chem, DataStructs

from leadopt.chemistry import biohop, docking_core
from leadopt.chemistry.generate import _FP, Proposal, canonical, core_signature, generate
from leadopt.chemistry.properties import calculate_properties
from leadopt.state import key


def _number(*parts):
    return int(key(parts)[:8], 16) % (2**31 - 1) or 1


def _encode(mol):
    return base64.b64encode(mol.ToBinary(Chem.PropertyPickleOptions.CoordsAsDouble)).decode()


def _decode(text):
    return Chem.Mol(base64.b64decode(text, validate=True))


@dataclass(frozen=True)
class Draw(Proposal):
    seed_id: str
    generator: str
    similarity: float


@dataclass
class Seed:
    id: str
    variant: biohop.Variant
    similarity: float
    outside: str
    status: str
    pose_status: str = ""
    allocated: int = 0
    attempts: int = 0
    common_core_atoms: int | None = None
    core_issue: str = ""

    def origin(self, draw):
        v = self.variant
        routes = v.valid_routes
        return {
            "generation_seed_id": self.id,
            "generation_seed_smiles": v.smiles,
            "generation_seed_type": "biohop" if v.routes else "template",
            "is_biohop_product": draw.generator == "biohop",
            "biohop_rule_ids": tuple(r["rule_id"] for r in routes),
            "biohop_atom_indices": tuple(tuple(r["atom_indices"]) for r in routes),
            "biohop_reference_ids": tuple(tuple(r["reference_ids"]) for r in routes),
            "generator": draw.generator,
            "parent_tanimoto": draw.similarity,
        }


def _ranked(seeds):
    """Prefer viable anchors, then unused sites and fingerprint diversity."""
    remaining = {s.id: s for s in seeds}
    fps = {s.id: _FP.GetFingerprint(s.variant.mol) for s in seeds}
    nearest = dict.fromkeys(remaining, 0.0)
    sites = Counter()
    while remaining:

        def rank(s):
            site = tuple(s.variant.routes[0]["atom_indices"])
            return bool(s.core_issue), sites[site], nearest[s.id], -s.similarity, s.id

        winner = min(remaining.values(), key=rank)
        yield remaining.pop(winner.id)
        sites[tuple(winner.variant.routes[0]["atom_indices"])] += 1
        for k in remaining:
            nearest[k] = max(nearest[k], DataStructs.TanimotoSimilarity(fps[k], fps[winner.id]))


def _diverse(seeds, limit):
    if len(seeds) <= limit:
        return sorted(seeds, key=lambda s: (bool(s.core_issue), s.id))
    return list(islice(_ranked(seeds), limit))


def _split(n, seeds):
    if not seeds:
        return {}
    base, extra = divmod(n, len(seeds))
    return {s.id: base + (i < extra) for i, s in enumerate(seeds) if base or i < extra}


class SeedPool:
    """One catalog enumeration per parent per generation, shared by both waves."""

    def __init__(self, parent, generation, config, db, run, receptor, box, initial):
        self.parent, self.generation, self.config = parent, generation, config
        self.db, self.run, self.receptor, self.box, self.initial = db, run, receptor, box, initial
        self.name = f"biohop-g{generation:04d}-{parent.name}"
        self.request = [
            generation,
            parent.name,
            _encode(parent.mol),
            parent.core,
            config.model_dump(mode="json"),
        ]
        self.heavy = Chem.RemoveHs(parent.mol)
        self.min_core_atoms = docking_core.threshold(parent.mol, parent.core, config)
        self._primary = set()
        self.fp = _FP.GetFingerprint(self.heavy)
        self.core = core_signature(self.heavy, parent.core)
        original = biohop.Variant(parent.mol, canonical(parent.mol), parent.core, (), "", ())
        self.original = self._seed(original)
        self.original.common_core_atoms = self.heavy.GetNumHeavyAtoms()
        variants = self._inventory()
        self.seeds = {s.id: s for s in [self.original, *map(self._seed, variants)]}
        if len(self.seeds) != len(variants) + 1:
            raise ValueError("Conflicting generation seed identity")
        self.eligible = [
            s for s in self.seeds.values() if s.variant.routes and not s.variant.reason
        ]
        # A weak anchor may still generate a useful descendant. Freeze the
        # selection input so an MCS timeout cannot change a resumed wave.
        sizes = self._cached(
            self.name + "-cores",
            self.request,
            lambda: {
                s.id: docking_core.core_size(self.heavy, s.variant.mol) for s in self.eligible
            },
        )
        for s in self.eligible:
            s.common_core_atoms = sizes[s.id]
            if s.common_core_atoms is None:
                s.core_issue = "common_core_timeout"
            elif s.common_core_atoms < self.min_core_atoms:
                s.core_issue = "no_common_core"
        run.emit(
            "biohop_seeds",
            generation=generation,
            parent=parent.name,
            enumerated=len(variants),
            eligible=len(self.eligible),
            core_compatible=sum(not s.core_issue for s in self.eligible),
            min_core_atoms=self.min_core_atoms,
            rejected=dict(Counter(v.reason for v in variants if v.reason)),
        )

    def _cached(self, name, request, compute):
        if self.db is None:
            return compute()
        record = self.db.get(name, request)
        if record is None:
            if getattr(self.run, "analysis_only", None):
                raise ValueError(f"Missing seed checkpoint during analysis: {name}")
            record = compute()
            self.db.put(name, request, record)
        return record

    def _inventory(self):
        def compute():
            variants, errors = biohop.enumerate_variants(
                self.parent.mol, self.parent.core, self.config
            )
            return {
                "variants": [dict(vars(v), mol=_encode(v.mol)) for v in variants],
                "errors": errors,
            }

        saved = self._cached(self.name, self.request, compute)
        if saved["errors"]:
            self.run.emit(
                "biohop_rejected_edits",
                parent=self.parent.name,
                generation=self.generation,
                errors=saved["errors"],
            )
        return [
            biohop.Variant(
                _decode(v["mol"]),
                v["smiles"],
                tuple(v["fixed"]),
                tuple(v["routes"]),
                v["reason"],
                tuple(v["filter_reasons"]),
            )
            for v in saved["variants"]
        ]

    def _neighborhood(self, mol):
        g = self.config.generation
        similarity = DataStructs.TanimotoSimilarity(self.fp, _FP.GetFingerprint(mol))
        if (
            abs(mol.GetNumHeavyAtoms() - self.heavy.GetNumAtoms())
            > g.max_heavy_atom_delta_from_parent
        ):
            return similarity, "heavy_atom_delta"
        return similarity, "parent_similarity" if similarity < g.min_parent_tanimoto else ""

    def _seed(self, variant):
        sid = "B" + key([self.name, variant.smiles])[:24]
        sim, outside = self._neighborhood(variant.mol) if variant.routes else (1.0, "")
        return Seed(sid, variant, sim, outside, variant.reason or "unallocated")

    def _source(self, s):
        if not s.variant.routes or self.config.generation.provider == "rdkit_local":
            return s.variant.mol

        def compute():
            self.run.check()
            try:
                pose = biohop.pose_for_variant(
                    s.variant,
                    self.parent.mol,
                    self.receptor,
                    self.box,
                    self.initial.mol,
                    self.initial.core,
                    self.config,
                    _number(self.config.seed, s.id, "pose"),
                )
            except ValueError as exc:
                return {"error": str(exc)}
            return {"pose": _encode(pose)}

        saved = self._cached(self.name + "-pose-" + s.id, [self.request, s.id], compute)
        s.pose_status = saved.get("error", "verified")
        return _decode(saved["pose"]) if "pose" in saved else None

    def _quotas(self, count, *, resample=False):
        opts = self.config.biohop
        seeds = [s for s in self.eligible if s.status != "pose_failed"]
        selected = [s for s in seeds if s.status == "selected"]
        # A small first wave may have left every transformed seed unused.
        reuse = resample and bool(selected)
        if reuse:
            seeds = selected
        original = ceil(count * opts.template_fraction) if seeds else count
        transformed = count - original
        slots = transformed if reuse else max(1, transformed // 2)
        limit = min(opts.max_seeds_per_parent or len(seeds), slots)
        choices = _diverse(seeds, limit) if transformed else []
        quotas = _split(transformed, choices)
        if original:
            quotas[self.original.id] = original
        return quotas

    def _prepare_sources(self, quotas, seen):
        """Replace unusable generation poses before spending a direct-product slot."""
        standby = (
            s for s in _ranked(self.eligible) if s.id not in quotas and s.status == "unallocated"
        )
        assigned, sources = {}, {}
        for sid, size in quotas.items():
            seed = self.seeds[sid]
            # Even a one-slot seed can inherit unused slots from other
            # streams. Skip pose preparation only for a sole direct product.
            direct_only = (
                len(quotas) == size == 1
                and seed.status == "unallocated"
                and not seed.outside
                and seed.variant.smiles not in seen
            )
            if not direct_only or sid == self.original.id:
                while (pose := self._source(seed)) is None:
                    seed.status = "pose_failed"
                    seed = next(standby, None)
                    if seed is None:
                        # The direct product can still go through normal docking.
                        seed = self.seeds[sid]
                        break
                else:
                    sources[seed.id] = pose
            assigned[seed.id] = size
        return assigned, sources

    def draw(
        self, *, count, resample, offset, seen, outside, origins, progress, work, on_draw=None
    ):
        """Freeze one parent wave before docking. Replay must not launch any provider."""
        cap = self.config.generation.max_attempts_per_parent - offset
        if count == 0 or cap <= 0:
            return []
        name = self.name + f"-wave-{int(resample)}"
        request = [self.request, resample, offset, count, key(sorted(seen))]

        draws = []

        def deliver(item):
            if item.smiles in seen:
                raise ValueError("Previously evaluated generation seed proposal")
            seen.add(item.smiles)
            self._primary.add((item.smiles, item.site, item.seed_id))
            draws.append(item)
            if on_draw:
                on_draw(item)

        def compute():
            return self._produce(
                min(count, cap), cap, resample, offset, seen, progress, work, deliver
            )

        saved = self._cached(name, request, compute)
        for sid, (allocated, attempts, status, pose) in saved["stats"].items():
            s = self.seeds[sid]
            s.allocated = allocated
            s.attempts = attempts
            s.status = status
            s.pose_status = pose
        if not draws:
            for binary, text, fixed, site, attempt, sid, provider, sim in saved["draws"]:
                deliver(
                    Draw(_decode(binary), text, tuple(fixed), site, attempt, sid, provider, sim)
                )
        progress(saved["used"])
        for text, site, sid in saved["duplicates"]:
            if (text, site, sid) in self._primary:
                continue
            if text == self.seeds[sid].variant.smiles and not site.startswith("biohop:"):
                continue
            origins.add(("S" + key(text)[:24], self.generation, self.parent.name, site, sid))
        for row in saved["outside"]:
            outside(self.parent.name, *row)
        self.run.emit(
            "biohop_wave",
            generation=self.generation,
            parent=self.parent.name,
            resample=resample,
            generated=len(draws),
            attempts=saved["used"],
            by_generator=dict(Counter(d.generator for d in draws)),
        )
        return draws

    def _produce(self, count, cap, resample, offset, seen, progress, work, deliver):
        cfg = self.config
        quotas, sources = self._prepare_sources(self._quotas(count, resample=resample), seen)
        original = self.original.id
        prior = {k: s.allocated for k, s in self.seeds.items()}
        draws, outside, duplicates = [], [], set()
        used = 0

        def accept(s, item, generator, attempt):
            sim, reason = self._neighborhood(item.mol)
            if self.parent.core and self.core != core_signature(item.mol, item.fixed):
                reason = "fixed_core_mismatch"
            if reason:
                outside.append([offset + attempt, item.site, item.smiles, reason, sim, s.id])
            elif item.smiles in seen:
                duplicates.add((item.smiles, item.site, s.id))
            else:
                deliver(
                    Draw(
                        item.mol, item.smiles, item.fixed, item.site, attempt, s.id, generator, sim
                    )
                )
                draws.append(
                    [
                        _encode(item.mol),
                        item.smiles,
                        item.fixed,
                        item.site,
                        attempt,
                        s.id,
                        generator,
                        sim,
                    ]
                )
                return True
            return False

        # Give the direct transformations priority over later duplicate edits.
        # An out-of-neighborhood product can still serve as a generation seed.
        for sid, size in quotas.items():
            s = self.seeds[sid]
            s.allocated += size
            if sid == original or s.status == "selected":
                continue
            v = s.variant
            site = "biohop:" + ",".join(map(str, v.routes[0]["atom_indices"]))
            used += 1
            s.attempts += 1
            if accept(s, Proposal(v.mol, v.smiles, v.fixed, site, used), "biohop", used):
                quotas[sid] -= 1
            if s.status != "pose_failed":
                s.status = "selected"

        # Allocate spare output and attempt slots only within this template.
        # Refill with active seeds, never with an unrequested provider.
        quotas = {sid: size for sid, size in quotas.items() if sid in sources}
        round_no = 0
        while quotas and used < cap and len(draws) < count:
            active = []
            remaining = sum(quotas.values())
            pending = sum(size > 0 for size in quotas.values())
            for sid, size in quotas.items():
                s = self.seeds[sid]
                if not size:
                    # Its direct evaluation filled its quota, leaving the
                    # provider untested and eligible to absorb spare slots.
                    active.append(s)
                    continue
                pending -= 1
                # Reserve an attempt for each following stream, including
                # the original parent after out-of-neighborhood products.
                left = cap - used
                allowance = min(left - pending, ceil(left * size / remaining))
                remaining -= size
                if allowance <= 0:
                    continue
                s.status = "selected"
                start = used
                before = len(draws)
                provider = generate
                options = {}
                if cfg.generation.provider != "rdkit_local":
                    from leadopt.adapters import flowr

                    provider = flowr.generate
                    options = {
                        "run": self.run,
                        "receptor": self.receptor,
                        "work": work / sid / f"round-{round_no:04d}",
                    }

                def advance(n, start=start, allowance=allowance, seed=s):
                    nonlocal used
                    if not 0 <= n <= allowance:
                        raise ValueError("Seed exceeded attempt allowance")
                    seed.attempts += max(0, start + n - used)
                    used = max(used, start + n)
                    progress(used)

                def rejected(n, *row, start=start, sid=sid):
                    outside.append([offset + start + n, *row, sid])

                for item in provider(
                    sources[sid],
                    config=cfg,
                    fixed=s.variant.fixed,
                    template=self.heavy,
                    seed=_number(
                        cfg.seed, self.generation, self.parent.name, sid, resample, round_no
                    ),
                    limit=size,
                    max_attempts=allowance,
                    seen=seen,
                    progress=advance,
                    on_duplicate=lambda text, site, sid=sid: duplicates.add((text, site, sid)),
                    on_outside=rejected,
                    **options,
                ):
                    advance(item.attempt)
                    kind = "flowr_root" if item.site.startswith("flowr:") else "rdkit_local"
                    accept(s, item, kind, start + item.attempt)
                if len(draws) - before == size:
                    active.append(s)
            if used >= cap or len(draws) == count or not active:
                break
            # Transfer only if another round will actually start. Preserve
            # fulfilled slots and the preceding wave's complete allocations.
            quotas = _split(count - len(draws), active)
            committed = Counter(row[5] for row in draws)
            for sid, seed in self.seeds.items():
                seed.allocated = prior[sid] + committed[sid] + quotas.get(sid, 0)
            round_no += 1
        return {
            "used": used,
            "draws": draws,
            "outside": outside,
            "duplicates": sorted(duplicates),
            "stats": {
                sid: [s.allocated, s.attempts, s.status, s.pose_status]
                for sid, s in self.seeds.items()
            },
        }


def write_seed_ledger(directory: Path, pools, records):
    """One row per template and unique transformed structure, even if excluded."""
    by_seed = defaultdict(list)
    for record in records:
        by_seed[record.generation_seed_id].append(record)
    directory.mkdir(exist_ok=True, parents=True)
    filename = "generation_seeds.csv"
    with TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / filename
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = None
            for pool in pools:
                for s in pool.seeds.values():
                    v = s.variant
                    rows = by_seed[s.id]
                    row = {
                        "generation": pool.generation,
                        "parent_pose_id": pool.parent.name,
                        "generation_seed_id": s.id,
                        "generation_seed_type": "biohop" if v.routes else "template",
                        "smiles": v.smiles,
                        "parent_tanimoto": s.similarity,
                        "reason": s.status,
                        "common_core_atoms": s.common_core_atoms,
                        "min_core_atoms": pool.min_core_atoms,
                        "evaluation_exclusion": s.outside or s.core_issue,
                        "filter_reasons": json.dumps(v.filter_reasons),
                        "routes": json.dumps(v.routes, sort_keys=True, separators=(",", ":")),
                        "fixed_indices": json.dumps(v.fixed),
                        "pose_status": s.pose_status,
                        "allocated": s.allocated,
                        "attempts": s.attempts,
                        "generated": len(rows),
                        "docking_accepted": sum(r.docking_score is not None for r in rows),
                        "fep_endpoints": sum(bool(r.fep_attempt_ids) for r in rows),
                        "templates": sum(r.is_template for r in rows),
                        **calculate_properties(v.mol),
                    }
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
        path.replace(directory / filename)
