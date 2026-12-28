"""Parent-local priorities for Boltz-2 or mapping, independent of promotion."""

from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from math import inf, isfinite
from operator import attrgetter

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from leadopt.config import Config
from leadopt.generation_csv import GenerationRecord, prepare_chemistry
from leadopt.selection import percentiles


@dataclass(frozen=True)
class _Pose:
    structure: str
    pose: str
    site: str
    fingerprint: DataStructs.ExplicitBitVect
    similarity: float
    delta: float
    final: float
    target: float
    generation_seed_id: str


def _front(rows: list[_Pose]) -> set[str]:
    """Find the 3D Pareto front in O(n log n) time and linear memory.

    Sweep by delta, then final and target. A Fenwick tree stores the best
    target penalty seen for each prefix of final penalties. Equal triples
    enter together so they cannot dominate one another.
    """
    indices = {v: i for i, v in enumerate(sorted({r.final for r in rows}), 1)}
    best = [inf] * (len(indices) + 1)
    front = set()
    key = attrgetter("delta", "final", "target")
    for (_, final, target), group in groupby(sorted(rows, key=key), key):
        i = indices[final]
        smallest = inf
        while i:
            smallest = min(smallest, best[i])
            i -= i & -i
        if smallest > target:
            front.update(row.pose for row in group)
            i = indices[final]
            while i < len(best):
                best[i] = min(best[i], target)
                i += i & -i
    return front


def _diversify(rows: list[_Pose], config: Config) -> list[_Pose]:
    front = _front(rows)
    # Equal deltas get the same parent-local percentile. Penalties already
    # use the user's scales and weights; no raw score crosses batch boundaries.
    ranks = percentiles(row.delta for row in rows)

    def priority(row):
        return (
            row.pose not in front,
            ranks[row.delta] + row.final + row.target,
            row.delta,
            -row.similarity,
            row.structure,
            row.pose,
        )

    # Bound the number of reference fingerprints even for unusually large
    # YAML shortlists. Clusters and sites get first choices before repeats;
    # the template similarity cap is only a soft preference at this stage.
    leaders = []
    sites, clusters, seeds = Counter(), Counter(), Counter()
    multiple_seeds = config.biohop.enabled and len({r.generation_seed_id for r in rows}) > 1
    order = {}
    limit = 64
    threshold = config.generation.max_tanimoto_between_templates
    for row in sorted(rows, key=priority):
        sims = DataStructs.BulkTanimotoSimilarity(row.fingerprint, leaders)
        nearest = max(sims, default=0.0)
        if len(leaders) < limit and nearest < 1 and nearest <= threshold:
            cluster = len(leaders)
            leaders.append(row.fingerprint)
        else:
            cluster = sims.index(nearest)
        # A local edit site is meaningful only in its own generation seed.
        site = row.generation_seed_id, row.site
        repeats = seeds[row.generation_seed_id] if multiple_seeds else 0
        order[row.pose] = (
            row.pose not in front,
            max(sites[site], clusters[cluster], repeats),
            sites[site] + clusters[cluster] + repeats,
            priority(row),
        )
        sites[site] += 1
        clusters[cluster] += 1
        seeds[row.generation_seed_id] += 1
    return sorted(rows, key=lambda row: order[row.pose])


def shortlist(
    records: list[GenerationRecord],
    *,
    parent: Chem.Mol,
    controls: dict[str, float],
    sites: dict[str, str],
    config: Config,
) -> list[str]:
    """Rank one parent's validated poses and keep one improving off-range option."""
    batch = {
        (r.candidate.generation, r.candidate.parent_pose_id)
        for r in records
        if r.candidate.role == "candidate"
    }
    if len(batch) > 1:
        raise ValueError("Shortlist requires a single parent and generation")
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )
    parent_fp = generator.GetFingerprint(Chem.RemoveHs(parent))
    seen = set()
    best = {}
    for record in records:
        c = record.candidate
        score = record.docking_score
        control = controls.get(record.batch_id)
        if (
            c.role != "candidate"
            or not c.pose_id
            or record.docking_reason
            or score is None
            or control is None
            or not isfinite(score)
            or not isfinite(control)
            or not isfinite(score - control)
        ):
            continue
        if c.pose_id in seen or not c.structure_id:
            raise ValueError("Ambiguous pose or missing structure identity")
        seen.add(c.pose_id)
        # The best control-relative pose represents each structure. Preserve
        # the other origins in the caller's complete generation records.
        entry = (score - control, c.pose_id, record)
        if c.structure_id not in best or entry[:2] < best[c.structure_id][:2]:
            best[c.structure_id] = entry

    rows = []
    rules = None
    if config.properties:
        rules = prepare_chemistry((r.candidate for _, _, r in best.values()), config)
    for delta, pose, record in best.values():
        candidate = record.candidate
        if Chem.GetFormalCharge(candidate.mol):
            continue
        final = target = 0.0
        if rules is not None:
            data = candidate.molecular_data(rules)
            final, target = data.final_total, data.target_total
        if final is None or target is None or not isfinite(final + target):
            continue
        fp = candidate.fingerprint()
        rows.append(
            _Pose(
                candidate.structure_id,
                pose,
                sites.get(pose, ""),
                fp,
                DataStructs.TanimotoSimilarity(parent_fp, fp),
                delta,
                final,
                target,
                record.generation_seed_id if config.biohop.enabled else "",
            )
        )
    ranked = _diversify(rows, config)
    limit = (
        config.boltz2.candidates_per_parent
        if config.boltz2.enabled
        else config.docking.shortlist_per_parent
    )
    chosen = ranked[:limit]
    # A negative delta makes a violation worth exploring. Never use that
    # heuristic in the independent RBFE promotion or final-candidate gates.
    if len(chosen) > 1 and not any(r.final > 0 and r.delta < 0 for r in chosen):
        promising = next((r for r in ranked if r.final > 0 and r.delta < 0), None)
        if promising is not None:
            chosen[-1] = promising
    return [r.pose for r in chosen]
