"""Separate the parent-relative promotion gate from the all-generation final list."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from math import fsum, ulp
from typing import Literal, get_args

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from leadopt.chemistry.properties import (
    IntervalEvaluation,
    PropertyEvaluation,
    PropertyRule,
    calculate_properties,
    evaluate_properties,
)
from leadopt.chemistry.screening import pains_catalog
from leadopt.config import Config, PropertyName
from leadopt.network import Contrast, NetworkFit

_NAMES = get_args(PropertyName)


@dataclass(frozen=True, slots=True)
class ChemicalRules:
    properties: dict[str, PropertyRule]
    forbidden: tuple[tuple[str, Chem.Mol], ...]
    required: tuple[tuple[str, Chem.Mol], ...]
    pains: str


def chemical_rules(config: Config) -> ChemicalRules:
    """Cache by ordered constraint contents, including changes to nested config lists."""
    filters = config.structural_filters
    return _compile(
        tuple(
            (name, tuple(r.final), tuple(r.target), r.scale, r.weight)
            for name, r in config.properties.items()
        ),
        tuple(filters.forbidden_smarts),
        tuple(filters.required_final_smarts),
        filters.pains,
    )


@lru_cache(maxsize=8)
def _compile(properties, forbidden, required, pains):
    queries = {s: Chem.MolFromSmarts(s) for s in dict.fromkeys((*forbidden, *required))}
    return ChemicalRules(
        {
            name: PropertyRule(final=final, target=target, scale=scale, weight=weight)
            for name, final, target, scale, weight in properties
        },
        tuple((s, queries[s]) for s in forbidden),
        tuple((s, queries[s]) for s in required),
        pains,
    )


@dataclass(frozen=True, slots=True)
class MolecularData:
    """Retain compact tuples in history, never a mutable Decision or per-row rule dictionaries."""

    smiles: str
    values: tuple[int | float, ...]
    final: tuple[tuple[str, float | None], ...]
    target: tuple[tuple[str, float | None], ...]
    final_total: float | None
    target_total: float | None
    forbidden: tuple[str, ...]
    missing: tuple[str, ...]
    pains: tuple[str, ...]

    def penalties(self, rules):
        def interval(scores, total):
            penalties = dict.fromkeys(rules.properties, 0.0)
            penalties.update(scores)
            return IntervalEvaluation(penalties, total)

        return PropertyEvaluation(
            interval(self.final, self.final_total), interval(self.target, self.target_total)
        )


def score_molecule(molecule, rules: ChemicalRules) -> MolecularData:
    mol = Chem.RemoveHs(molecule)
    values = calculate_properties(mol)
    properties = evaluate_properties(values, rules.properties)
    forbidden = tuple(s for s, q in rules.forbidden if mol.HasSubstructMatch(q, useChirality=True))
    missing = tuple(s for s, q in rules.required if not mol.HasSubstructMatch(q, useChirality=True))
    pains = ()
    if rules.pains != "off":
        pains = tuple(sorted(hit.GetDescription() for hit in pains_catalog().GetMatches(mol)))
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)

    def compact(interval):
        # Passing intervals are exactly zero. Preserve missing values explicitly.
        return tuple((name, v) for name, v in interval.penalties.items() if v != 0)

    return MolecularData(
        Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
        tuple(values[name] for name in _NAMES),
        compact(properties.final),
        compact(properties.target),
        properties.final.total,
        properties.target.total,
        forbidden,
        missing,
        pains,
    )


@dataclass(slots=True)
class _ChemistryCache:
    rules: ChemicalRules | None = None
    data: MolecularData | None = None

    def store(self, rules, data):
        self.rules, self.data = rules, data


@dataclass(frozen=True)
class Candidate:
    """The generator assigns the comparison parent and lineage before seeing any RBFE."""

    structure_id: str
    pose_id: str
    parent_pose_id: str
    generation: int
    lineage: str
    mol: Chem.Mol
    role: Literal["candidate", "intermediate", "control"] = "candidate"
    # dataclasses.replace starts a fresh cache when a new pose is bound.
    chemistry: _ChemistryCache = field(
        default_factory=_ChemistryCache, init=False, compare=False, repr=False
    )

    def molecular_data(self, rules: ChemicalRules) -> MolecularData:
        if self.chemistry.rules is not rules:
            self.chemistry.store(rules, score_molecule(self.mol, rules))
        return self.chemistry.data


@dataclass(frozen=True)
class Decision:
    candidate: Candidate
    values: dict[str, int | float]
    properties: PropertyEvaluation
    pains: tuple[str, ...]
    parent: Contrast
    seed: Contrast
    seed_bound: float | None
    promotion_failures: tuple[str, ...]
    final_failures: tuple[str, ...]
    smiles: str


def _bound(result: Contrast, multiplier: float) -> float | None:
    if result.status not in ("checked", "unchecked") or result.ddg is None or result.se is None:
        return None
    return fsum((result.ddg, multiplier * result.se))


def _improved(result: Contrast, multiplier: float, threshold: float) -> bool:
    bound = _bound(result, multiplier)
    if bound is None:
        return False
    # Do not turn equality into a promotion through QR roundoff.
    tolerance = 16 * ulp(max(1.0, abs(result.ddg), threshold))
    return bound + threshold < -tolerance


def assess(
    candidate: Candidate, fit: NetworkFit, config: Config, *, rules: ChemicalRules | None = None
) -> Decision:
    """Evaluate a validated pose using the current network, independent of docking score."""
    seed = fit.nodes[0]
    parent = candidate.parent_pose_id
    if candidate.role == "candidate" and (
        not parent or not candidate.lineage or candidate.pose_id in (seed, parent)
    ):
        raise ValueError("Expected a new candidate with a preassigned parent and lineage")
    rules = rules or chemical_rules(config)
    data = candidate.molecular_data(rules)
    values = dict(zip(_NAMES, data.values, strict=True))
    properties = data.penalties(rules)
    common = []
    if candidate.role != "candidate":
        common.append("non_candidate")
    if values["formal_charge"] != 0:
        common.append("non_neutral")
    if properties.final.total is None or properties.target.total is None:
        common.append("missing_property")

    common.extend(f"forbidden:{s}" for s in data.forbidden)
    final = common.copy()
    final.extend(f"property:{name}" for name in properties.final.violations)
    final.extend(f"required:{s}" for s in data.missing)
    if data.pains and rules.pains == "exclude_final":
        final.append("pains")

    def comparison(origin):
        if origin == candidate.pose_id or candidate.role != "candidate":
            return Contrast(None, None, "pending")
        return fit.contrast(origin, candidate.pose_id)

    vs_parent, vs_seed = comparison(parent), comparison(seed)
    r = config.rbfe
    k = r.uncertainty_multiplier
    if not _improved(vs_parent, k, r.min_gain_vs_parent_kcal_mol):
        common.append(f"parent:{vs_parent.status}" if vs_parent.ddg is None else "no_parent_gain")
    if not _improved(vs_seed, k, r.min_gain_vs_seed_kcal_mol):
        final.append(f"seed:{vs_seed.status}" if vs_seed.ddg is None else "no_seed_gain")
    return Decision(
        candidate,
        values,
        properties,
        data.pains,
        vs_parent,
        vs_seed,
        _bound(vs_seed, k),
        tuple(common),
        tuple(final),
        data.smiles,
    )


def _unambiguous(candidates: Iterable[Candidate]) -> list[Candidate]:
    rows = list(candidates)
    seen = set()
    for c in rows:
        if c.role != "candidate":
            continue
        if c.pose_id in seen:
            raise ValueError("Ambiguous comparison parent for candidate pose")
        seen.add(c.pose_id)
    return rows


def final_candidates(
    history: Iterable[Candidate], fit: NetworkFit, config: Config
) -> list[Decision]:
    """Reassess every generation and retain the best qualifying pose per structure."""
    rules = chemical_rules(config)
    rows = [
        assess(c, fit, config, rules=rules) for c in _unambiguous(history) if c.role == "candidate"
    ]
    rows = [r for r in rows if not r.final_failures]
    rows.sort(
        key=lambda r: (
            r.seed_bound,
            r.properties.target.total,
            r.candidate.structure_id,
            r.candidate.pose_id,
        )
    )
    selected = {}
    for row in rows:
        selected.setdefault(row.candidate.structure_id, row)
    return list(selected.values())


def next_templates(batch: Iterable[Candidate], fit: NetworkFit, config: Config) -> list[Decision]:
    """Prefer one child per lineage, then fill from non-dominated, diverse improvements."""
    batch = _unambiguous(batch)
    if len({c.generation for c in batch}) > 1:
        raise ValueError("Select parents from one generation at a time")
    pool = {}
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    fingerprints = {}
    rules = chemical_rules(config)
    for candidate in batch:
        row = assess(candidate, fit, config, rules=rules)
        if row.promotion_failures or row.seed_bound is None:
            continue
        key = (candidate.structure_id, candidate.pose_id)
        pool[key] = row
        fingerprints[key] = fp.GetFingerprint(Chem.RemoveHs(candidate.mol))

    counts = Counter()
    chosen = []
    selected = []
    search = config.search
    while pool and len(chosen) < search.parents_per_generation:
        objectives = {}
        for key, row in pool.items():
            lineage = row.candidate.lineage
            if counts[lineage] >= search.max_children_per_lineage:
                continue
            similarity = max(
                (
                    DataStructs.TanimotoSimilarity(fingerprints[key], fingerprints[other])
                    for other in chosen
                ),
                default=0.0,
            )
            if similarity > config.generation.max_tanimoto_between_templates:
                continue
            objectives[key] = (row.seed_bound, row.properties.final.total, similarity)
        if not objectives:
            break
        primary = [key for key in objectives if counts[pool[key].candidate.lineage] == 0]
        eligible = primary or list(objectives)

        def dominates(x, y):
            return x != y and all(a <= b for a, b in zip(x, y, strict=True))

        front = [
            key
            for key in eligible
            if not any(dominates(objectives[other], objectives[key]) for other in eligible)
        ]
        if not chosen:
            # Preserve the strongest conservative gain, even when still off-range.
            winner = min(front, key=lambda key: (objectives[key][0], key))
        else:
            # Count strictly better values on the current front, sharing ranks on ties.
            # Every percentile has the same denominator, so sum the integer ranks.
            ranks = Counter()
            for axis in range(3):
                first = {}
                for i, key in enumerate(sorted(front, key=lambda k: objectives[k][axis])):
                    ranks[key] += first.setdefault(objectives[key][axis], i)
            winner = min(front, key=lambda key: (ranks[key], key))
        selected.append(pool[winner])
        chosen.append(winner)
        counts[pool[winner].candidate.lineage] += 1
        pool = {key: row for key, row in pool.items() if key[0] != winner[0]}
    return selected
