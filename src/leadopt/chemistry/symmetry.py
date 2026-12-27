"""No-fit core comparisons, including highly symmetric molecules."""

import numpy as np
from rdkit import Chem

from leadopt.chemistry.stereo import extend_order, topology

# Small sets fit in one vectorized comparison. Beyond this use distance pruning,
# never a prefix of RDKit's traversal as the set of valid mappings.
_VECTOR_LIMIT = 128


def _distance_matches(query, parent, child, ref, xyz, bound, *, fixed=False):
    """Search large sets of embeddings directly in the receptor frame.

    These queries are either an induced core or RDKit MCS atom/bond predicates.
    Grow both matches in connected query order, trying the closest pairs first.
    Partial squared distances are a lower bound, so even a failed search does
    not require materializing every full-graph permutation or their product.
    """
    distances = np.sum((ref[:, None, :] - xyz[None, :, :]) ** 2, axis=2)
    options = []
    edges = []
    for atom in query.GetAtoms():
        i = atom.GetIdx()
        left = [i] if fixed else [a.GetIdx() for a in parent.GetAtoms() if atom.Match(a)]
        right = [a.GetIdx() for a in child.GetAtoms() if atom.Match(a)]
        options.append(sorted((distances[a, b], a, b) for a in left for b in right))
        edges.append({bond.GetOtherAtomIdx(i): bond for bond in atom.GetBonds()})
    if not all(options):
        return
    order = []
    remaining = set(range(len(options)))
    while remaining:
        i = min(remaining, key=lambda j: (-len(edges[j].keys() & set(order)), len(options[j]), j))
        remaining.remove(i)
        order.append(i)
    links = [[(j, edges[i][j]) for j in order[:k] if j in edges[i]] for k, i in enumerate(order)]
    before, after = {}, {}

    def fits(graph, mapping, atom, neighbors):
        for j, query_bond in neighbors:
            bond = graph.GetBondBetweenAtoms(atom, mapping[j])
            if bond is None or not query_bond.Match(bond):
                return False
        return True

    def visit(k, total):
        if k == len(order):
            yield total, tuple(after[i] for i in range(k))
            return
        i = order[k]
        for cost, a, b in options[i]:
            if total + cost > bound():
                break
            if a in before.values() or b in after.values():
                continue
            if not fixed and not fits(parent, before, a, links[k]):
                continue
            if not fits(child, after, b, links[k]):
                continue
            before[i], after[i] = a, b
            yield from visit(k + 1, total + cost)
            del before[i], after[i]

    yield from visit(0, 0.0)


def fixed_symmetry(graph, core):
    """Project onto the chosen atom set before extending to all heavy atoms."""
    query = topology(graph, core)

    def extend(match):
        return extend_order(graph, core, tuple(core[i] for i in match))

    orders = query.GetSubstructMatches(query, uniquify=False, maxMatches=_VECTOR_LIMIT + 1)
    if len(orders) <= _VECTOR_LIMIT:
        # All permutations of remote groups project to one core ordering.
        choices = [(m, p) for m in orders if (p := extend(m))]
        if len(choices) < 2:
            return None
        indices, permutations = map(np.asarray, zip(*choices, strict=True))

        def closest(seed_xyz, xyz):
            delta = xyz[indices] - seed_xyz
            return permutations[np.argmin(np.sum(delta**2, axis=(1, 2)))]

        return closest

    def closest_large(seed_xyz, xyz):
        best = tuple(range(graph.GetNumAtoms()))
        limit = np.sum((xyz - seed_xyz) ** 2)
        matches = _distance_matches(query, query, query, seed_xyz, xyz, lambda: limit, fixed=True)
        for cost, match in matches:
            if cost < limit and (permutation := extend(match)):
                best, limit = permutation, cost
        return best

    return closest_large


def common_gate(query: Chem.Mol, parent: Chem.Mol, child: Chem.Mol):
    """Build the parent-relative RMSD predicate once per prepared molecule."""
    left, right = (
        np.asarray(mol.GetSubstructMatches(query, uniquify=False, maxMatches=_VECTOR_LIMIT + 1))
        for mol in (parent, child)
    )
    if not left.size or not right.size:
        raise ValueError("unmatched_common_core")
    reference = parent.GetConformer().GetPositions()
    if max(len(left), len(right)) > _VECTOR_LIMIT:

        def within_large(xyz, limit):
            bound = query.GetNumAtoms() * limit**2
            matches = _distance_matches(query, parent, child, reference, xyz, lambda: bound)
            return next(matches, None) is not None

        return within_large
    references = reference[left]

    def within(positions, limit):
        xyz = positions[right]
        return any(
            np.any(np.mean(np.sum((xyz - ref) ** 2, axis=2), axis=1) <= limit**2)
            for ref in references
        )

    return within
