"""Rank exploratory poses separately from quality-checked evidence of improvement."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from math import fsum, isfinite, ulp
from typing import TYPE_CHECKING, Literal, get_args

import numpy as np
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

if TYPE_CHECKING:
    from leadopt.generation_csv import GenerationRecord

_NAMES = get_args(PropertyName)
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)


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
    fingerprint: DataStructs.ExplicitBitVect | None = None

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

    def fingerprint(self):
        if self.chemistry.fingerprint is None:
            self.chemistry.fingerprint = _MORGAN.GetFingerprint(Chem.RemoveHs(self.mol))
        return self.chemistry.fingerprint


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


def conservative_bound(result: Contrast, multiplier: float) -> float | None:
    """Return the one-sided ranking value for a usable network contrast."""
    if result.status not in ("checked", "unchecked") or result.ddg is None or result.se is None:
        return None
    if not isfinite(result.ddg) or not isfinite(result.se) or result.se <= 0:
        return None
    return fsum((result.ddg, multiplier * result.se))


def improved(result: Contrast, multiplier: float, threshold: float) -> bool:
    """Test strict evidence of improvement independently of the ranking."""
    bound = conservative_bound(result, multiplier)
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
    if not improved(vs_parent, k, r.min_gain_vs_parent_kcal_mol):
        common.append(f"parent:{vs_parent.status}" if vs_parent.ddg is None else "no_parent_gain")
    if not improved(vs_seed, k, r.min_gain_vs_seed_kcal_mol):
        final.append(f"seed:{vs_seed.status}" if vs_seed.ddg is None else "no_seed_gain")
    return Decision(
        candidate,
        values,
        properties,
        data.pains,
        vs_parent,
        vs_seed,
        conservative_bound(vs_seed, k),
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
    fingerprints = {}
    rules = chemical_rules(config)
    for candidate in batch:
        row = assess(candidate, fit, config, rules=rules)
        if row.promotion_failures or row.seed_bound is None:
            continue
        key = (candidate.structure_id, candidate.pose_id)
        pool[key] = row
        fingerprints[key] = candidate.fingerprint()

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


def percentiles(values: Iterable[float]) -> dict[float, float]:
    """Fraction of observations strictly better, sharing ranks on ties."""
    ordered = sorted(values)
    ranks = {}
    for i, value in enumerate(ordered):
        ranks.setdefault(value, i / len(ordered))
    return ranks


def selection_reason(contrast: Contrast) -> str:
    """The sign is a ranking aid. Only improved can confirm a gain."""
    value = conservative_bound(contrast, 0.0)
    if value is None or abs(value) <= 16 * ulp(max(1.0, abs(value))):
        return "docking_rank"
    return "rbfe_favorable" if value < 0 else "rbfe_unfavorable"


@dataclass(slots=True)
class _Option:
    candidate: Candidate
    reason: str
    delta: float
    signal: float
    final: float
    target: float
    similarity: float = 0.0


def _template_origin(candidate: Candidate, fit: NetworkFit) -> str:
    """Prefer the generator even if its child was calculated via a different anchor."""
    parent = candidate.parent_pose_id
    return parent if parent in fit.estimates else fit.nodes[0]


def selection_evidence(decision: Decision, fit: NetworkFit) -> tuple[str, Contrast]:
    """Freeze the comparison that assigned this template to its selection tier."""
    parent = _template_origin(decision.candidate, fit) == decision.candidate.parent_pose_id
    contrast = decision.parent if parent else decision.seed
    if selection_reason(contrast) == "docking_rank":
        return "docking", Contrast(None, None, "pending")
    return ("parent" if parent else "seed"), contrast


def _eligible(records, config):
    """Shared pose, control and chemical gates for v2 ranking and resampling."""
    rules = chemical_rules(config)
    seen = set()
    for row in records:
        c = row.candidate
        if (
            c.role != "candidate"
            or not c.pose_id
            or row.filter_reasons
            or row.docking_reason
            or row.helper_attempt_ids
            or row.fep_reason == "invalid_control"
            or row.docking_score is None
            or row.control_score is None
            or not isfinite(row.docking_score - row.control_score)
            or c.mol.GetNumConformers() != 1
            or not c.mol.GetConformer().Is3D()
            or not np.isfinite(c.mol.GetConformer().GetPositions()).all()
        ):
            continue
        if c.pose_id in seen or not c.structure_id or not c.lineage:
            raise ValueError("Ambiguous pose or missing candidate identity")
        seen.add(c.pose_id)
        data = c.molecular_data(rules)
        if (
            data.forbidden
            or data.values[_NAMES.index("formal_charge")] != 0
            or data.final_total is None
            or data.target_total is None
            or not isfinite(data.final_total + data.target_total)
        ):
            continue
        yield row, data


def has_template_gain(
    records: Iterable["GenerationRecord"], fit: NetworkFit, config: Config
) -> bool:
    """Release the held slot on a strict gain, even outside the final property range."""
    rbfe = config.rbfe
    endpoints = (r for r in records if r.fep_attempt_ids or r.fep_reused)
    for row, _ in _eligible(endpoints, config):
        c = row.candidate
        origin = _template_origin(c, fit)
        threshold = (
            rbfe.min_gain_vs_parent_kcal_mol
            if origin == c.parent_pose_id
            else rbfe.min_gain_vs_seed_kcal_mol
        )
        if improved(fit.contrast(origin, c.pose_id), rbfe.uncertainty_multiplier, threshold):
            return True
    return False


def _options(records, fit, config, recommend):
    """Keep only scalar scores alongside cached molecules, even for the full history."""
    grouped = defaultdict(list)
    seed = fit.nodes[0]
    for row, data in _eligible(records, config):
        c = row.candidate
        origin = seed if recommend else _template_origin(c, fit)
        contrast = fit.contrast(origin, c.pose_id)
        reason = selection_reason(contrast)
        delta = row.docking_score - row.control_score
        signal = 0.0
        if reason != "docking_rank":
            if not (row.fep_attempt_ids or row.fep_reused):
                raise ValueError("Missing FEP provenance for a ranked pose")
            # Local gains decide the tier. All parents must share an origin
            # for the first pick and the subsequent within-tier percentiles.
            cumulative = contrast if origin == seed else fit.contrast(seed, c.pose_id)
            signal = conservative_bound(cumulative, config.rbfe.uncertainty_multiplier)
            if signal is None:
                raise ValueError("Missing seed contrast for a measured ranking")
        grouped[c.generation, c.parent_pose_id].append(
            _Option(c, reason, delta, signal, data.final_total, data.target_total)
        )
    if not recommend and len({n for n, _ in grouped}) > 1:
        raise ValueError("Select parents from one generation at a time")
    for group in grouped.values():
        ranks = percentiles(x.delta for x in group)
        for x in group:
            if x.reason == "docking_rank":
                x.signal = ranks[x.delta]
            yield x


def _pick(eligible: list[_Option], first_gain: bool) -> Candidate:
    signal = percentiles(x.signal for x in eligible)
    final = percentiles(x.final for x in eligible)
    target = percentiles(x.target for x in eligible)
    diversity = percentiles(x.similarity for x in eligible)

    def priority(x):
        quality = (final[x.final] + target[x.target]) / 2
        rank = fsum((signal[x.signal], quality, diversity[x.similarity]))
        return x.signal if first_gain else 0, rank, x.candidate.structure_id, x.candidate.pose_id

    return min(eligible, key=priority).candidate


def ranked_candidates(
    records: Iterable["GenerationRecord"], fit: NetworkFit, config: Config, *, recommend=False
) -> list[Decision]:
    """Use parent-relative tiers for templates and seed-relative tiers for recommendations.

    Rank measured candidates within either tier by the same seed-relative bound.
    Maintain each pose's nearest selected neighbour in linear memory.
    """
    search = config.search
    limit = search.recommended_count if recommend else search.parents_per_generation
    pool = list(_options(records, fit, config, recommend))
    counts = Counter()
    selected = []
    for reason in ("rbfe_favorable", "docking_rank", "rbfe_unfavorable"):
        while pool and len(selected) < limit:
            eligible = [x for x in pool if x.reason == reason]
            if not eligible:
                break
            if not recommend:
                primary = [x for x in eligible if not counts[x.candidate.lineage]]
                eligible = primary or eligible
            # First take the strongest conservative gain. Later slots
            # balance binding or docking, property fit and diversity.
            winner = _pick(eligible, first_gain=not selected and reason == "rbfe_favorable")
            selected.append(assess(winner, fit, config))
            if len(selected) == limit:
                break
            counts[winner.lineage] += 1
            sims = DataStructs.BulkTanimotoSimilarity(
                winner.fingerprint(), [x.candidate.fingerprint() for x in pool]
            )
            remaining = []
            for x, similarity in zip(pool, sims, strict=True):
                x.similarity = max(x.similarity, similarity)
                if (
                    x.candidate.structure_id != winner.structure_id
                    and x.similarity <= config.generation.max_tanimoto_between_templates
                    and (recommend or counts[x.candidate.lineage] < search.max_children_per_lineage)
                ):
                    remaining.append(x)
            pool = remaining
    return selected
