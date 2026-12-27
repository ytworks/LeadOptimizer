"""Extend validated pose states already in this run with one new edge."""

from collections import defaultdict, deque

import numpy as np
from fastmapper.planner import Settings
from fastmapper.pose import read_pocket
from rdkit import Chem

from leadopt.adapters.fastmapper import _fixed_pose, assess_pairs, closure_quality
from leadopt.chemistry.generate import canonical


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


def extension(parent, target, anchors, receptor, config):
    """Give a direct edge priority. Look for earlier anchors when no direct edge exists."""
    if not anchors:
        return None
    cfg = Settings(**config.mapping.model_dump(), seed=config.seed, workers=1, budget=1)
    origin = _fixed_pose("origin", parent)
    child = _fixed_pose("endpoint", target)
    pocket = read_pocket(receptor, origin)
    rows, _, _ = assess_pairs([origin, child], [(0, 1)], pocket, cfg)
    direct = rows[0, 1].get("quality")
    if direct is not None:
        return None
    names = [name for name in sorted(anchors) if canonical(anchors[name]) != canonical(target)]
    if not names:
        return None
    mols = [child, *(_fixed_pose(k, anchors[k]) for k in names)]
    pairs = [(0, i) for i in range(1, len(mols))]
    rows, _, _ = assess_pairs(mols, pairs, pocket, cfg)
    choices = [(-row["quality"], names[i - 1]) for (_, i), row in rows.items() if "quality" in row]
    return min(choices)[1] if choices else None


def verification_anchor(parent_id, target_id, target, anchors, receptor, config):
    """Prefer the comparison parent, then the best high-quality independent link."""
    cfg = Settings(**config.mapping.model_dump(), seed=config.seed, workers=1, budget=1)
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
