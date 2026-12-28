"""Extend validated pose states already in this run with one new edge."""

from collections import defaultdict, deque

import numpy as np
from fastmapper.planner import Settings
from fastmapper.pose import read_pocket
from rdkit import Chem

from leadopt.adapters.fastmapper import _fixed_pose, assess_pairs, closure_quality
from leadopt.chemistry.generate import canonical
from leadopt.workers import cpu_workers


def prefix(start, end, fit, observations):
    """Only provenance. Contrasts still use the covariance of the entire network."""
    if start not in fit.estimates or end not in fit.estimates:
        return None
    graph = defaultdict(list)
    for e in observations:
        if e.calculation_id not in fit.excluded:
            graph[e.a].append((e.b, e.calculation_id))
            graph[e.b].append((e.a, e.calculation_id))
    pending = deque([((start,), ())])
    visited = {start}
    while pending:
        path, edges = pending.popleft()
        if path[-1] == end:
            return path, edges
        for node, calc in sorted(graph[path[-1]]):
            if node not in visited:
                pending.append(((*path, node), (*edges, calc)))
                visited.add(node)
    return None


def same_pose(a, b, *, max_rmsd=float("inf")):
    """Require the ordered stereochemical graph and original SDF frame."""
    if canonical(a) != canonical(b):
        return False
    a, b = Chem.RemoveHs(a), Chem.RemoveHs(b)
    if a.GetNumAtoms() != b.GetNumAtoms():
        return False
    order = tuple(range(a.GetNumAtoms()))
    if order not in a.GetSubstructMatches(b, useChirality=True, uniquify=False):
        return False
    delta = a.GetConformer().GetPositions() - b.GetConformer().GetPositions()
    return bool(
        np.all(np.abs(delta) <= 5.1e-5) and np.sqrt(np.mean(np.sum(delta**2, axis=1))) <= max_rmsd
    )


def anchor_quality_floor(direct, cfg):
    """Minimum quality for one new edge to a paid prefix, or None to keep the direct edge."""
    if direct is None:
        return 0.0
    if cfg.intermediates == "auto" and direct < cfg.hard_quality:
        return max(cfg.hard_quality, direct + cfg.min_improvement)
    return None


def available_anchors(anchors, target, blocked):
    """Exclude incompatible pose pairs even if the probe ran in reverse."""
    return {
        name: mol
        for name, mol in anchors.items()
        if name != target and frozenset((name, target)) not in blocked
    }


def extension(parent, target, anchors, receptor, config, *, direct_blocked=False):
    """Prefer a paid prefix to a new intermediate for missing or weak direct edges."""
    if not anchors:
        return None
    cfg = Settings(
        **config.mapping.model_dump(),
        seed=config.seed,
        workers=cpu_workers(config.resources.cpu_workers, auto_limit=8),
        budget=1,
    )
    try:
        child = _fixed_pose("endpoint", target)
    except ValueError:
        # Native selection will record this proposal's specific rejection.
        return None
    # A failed native correspondence makes the direct edge unavailable,
    # regardless of its geometric score in FastMapper.
    direct = None
    if not direct_blocked:
        origin = _fixed_pose("origin", parent)
        pocket = read_pocket(receptor, origin)
        rows, _, _ = assess_pairs([origin, child], [(0, 1)], pocket, cfg)
        direct = rows[0, 1].get("quality")
    minimum = anchor_quality_floor(direct, cfg)
    if minimum is None:
        return None
    identity = canonical(target)
    choices = []
    for name in sorted(anchors):
        if canonical(anchors[name]) == identity:
            continue
        # Match native planning's reference molecule, pocket and mapping direction.
        try:
            anchor = _fixed_pose(name, anchors[name])
            pocket = read_pocket(receptor, anchor)
        except ValueError:
            continue
        rows, _, _ = assess_pairs([anchor, child], [(0, 1)], pocket, cfg)
        quality = rows[0, 1].get("quality")
        if quality is not None and quality >= minimum:
            choices.append((-quality, name))
    return min(choices)[1] if choices else None


def verification_anchor(parent_id, target_id, target, anchors, receptor, config):
    """Prefer the comparison parent, then the best high-quality independent link."""
    cfg = Settings(
        **config.mapping.model_dump(),
        seed=config.seed,
        workers=cpu_workers(config.resources.cpu_workers, auto_limit=8),
        budget=1,
    )
    child = _fixed_pose(target_id, target)
    identity = canonical(target)
    choices = []
    for name in sorted(anchors, key=lambda k: (k != parent_id, k)):
        if canonical(anchors[name]) == identity:
            continue
        origin = _fixed_pose(name, anchors[name])
        rows, _, _ = assess_pairs([origin, child], [(0, 1)], read_pocket(receptor, origin), cfg)
        row = rows[0, 1]
        if closure_quality(row, cfg):
            if name == parent_id:
                return name
            choices.append((-row["quality"], name))
    return min(choices)[1] if choices else None
