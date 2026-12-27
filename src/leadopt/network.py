"""Seed-anchored RBFE estimates for QC-passing observations in kcal/mol.

Each node identifies one pose state. The covariance assumes independent errors
between calculations and does not include systematic force-field errors.
"""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum, hypot, isfinite, sqrt
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class Observation:
    calculation_id: str
    a: str
    b: str
    ddg: float
    se: float
    protocol: str


@dataclass(frozen=True)
class Cycle:
    terms: tuple[tuple[str, int], ...]  # (calculation ID, direction)
    residual: float
    se: float
    z: float
    inconsistent: bool


@dataclass(frozen=True)
class Contrast:
    ddg: float | None
    se: float | None
    status: Literal["checked", "unchecked", "pending", "disconnected"]


@dataclass(frozen=True)
class NetworkFit:
    nodes: tuple[str, ...]  # seed first, in covariance order
    estimates: dict[str, float]
    covariance: np.ndarray
    cycles: tuple[Cycle, ...]
    excluded: dict[str, str]
    _pending: set[str]
    _bridges: dict[str, frozenset[str]]

    def contrast(self, a: str, b: str) -> Contrast:
        """Return g[b] - g[a], cancelling uncertainty on any shared path."""
        if a == b:
            raise ValueError("A contrast needs two distinct pose states")
        if a in self._pending or b in self._pending:
            return Contrast(None, None, "pending")
        if a not in self.estimates or b not in self.estimates:
            return Contrast(None, None, "disconnected")
        i, j = self.nodes.index(a), self.nodes.index(b)
        c = self.covariance
        variance = fsum((c[i, i], c[j, j], -2 * c[i, j]))
        ddg = self.estimates[b] - self.estimates[a]
        if variance <= 0 or not isfinite(variance) or not isfinite(ddg):
            return Contrast(None, None, "pending")
        status = "checked" if self._bridges[a] == self._bridges[b] else "unchecked"
        return Contrast(ddg, sqrt(variance), status)


def _basis(seed: str, edges: list[Observation], threshold: float):
    """Build a spanning tree and close each non-tree edge, including parallel edges."""
    graph = defaultdict(list)
    for e in edges:
        graph[e.a].append((e.b, e, 1))
        graph[e.b].append((e.a, e, -1))
    paths = {seed: ()}
    tree = set()
    todo = [seed]
    while todo:
        node = todo.pop()
        for other, e, sign in graph[node]:
            if other not in paths:
                paths[other] = (*paths[node], (e, sign))
                tree.add(e.calculation_id)
                todo.append(other)

    cycles = []
    for e in edges:
        if e.a not in paths or e.calculation_id in tree:
            continue
        # Follow a -> b, then return along the tree, dropping the shared prefix.
        a, b = paths[e.a], paths[e.b]
        common = 0
        while common < min(len(a), len(b)) and a[common] == b[common]:
            common += 1
        steps = [(e, 1), *((edge, -s) for edge, s in reversed(b[common:])), *a[common:]]
        terms = tuple((edge.calculation_id, sign) for edge, sign in steps)
        residual = fsum(sign * edge.ddg for edge, sign in steps)
        se = hypot(*(edge.se for edge, _ in steps))
        z = abs(residual) / se
        cycles.append(Cycle(terms, residual, se, z, z > threshold))
    return paths, cycles


def _solve(nodes: tuple[str, ...], edges: list[Observation]):
    """Whiten the incidence rows by SE and solve without forming normal equations."""
    n = len(nodes)
    covariance = np.zeros((n, n))
    if n == 1:
        return {nodes[0]: 0.0}, covariance
    index = {node: i for i, node in enumerate(nodes)}
    design = np.zeros((len(edges), n))
    target = np.empty(len(edges))
    for row, e in enumerate(edges):
        design[row, index[e.a]] = -1 / e.se
        design[row, index[e.b]] = 1 / e.se
        target[row] = e.ddg / e.se
    # The seed column is fixed to zero. Covariance is R^-1 (R^-1)^T.
    q, r = np.linalg.qr(design[:, 1:])
    estimate = np.linalg.solve(r, q.T @ target)
    factor = np.linalg.solve(r, np.eye(n - 1))
    covariance[1:, 1:] = factor @ factor.T
    if not np.isfinite(estimate).all() or not np.isfinite(covariance).all():
        raise ValueError("Nonfinite RBFE network fit")
    return dict(zip(nodes, [0.0, *estimate.tolist()], strict=True)), covariance


def fit_network(
    seed: str,
    observations: Iterable[Observation],
    *,
    protocol: str,
    cycle_z_max: float = 3.0,
    quarantined: Iterable[Cycle] = (),
) -> NetworkFit:
    """Fit one protocol and quarantine inconsistent cycles before computing contrasts."""
    if not seed or not protocol or not isfinite(cycle_z_max) or cycle_z_max <= 0:
        raise ValueError("Expected seed, protocol and a positive finite cycle threshold")
    unique = {}
    excluded = {}
    for e in observations:
        key = e.calculation_id
        if not key or not e.a or not e.b or e.a == e.b:
            raise ValueError("Expected calculation ID and two distinct pose states")
        if not isfinite(e.ddg) or not isfinite(e.se) or e.se <= 0:
            raise ValueError(f"Invalid RBFE observation {key}")
        if key in unique:
            reverse = Observation(key, e.b, e.a, -e.ddg, e.se, e.protocol)
            if unique[key] not in (e, reverse):
                raise ValueError(f"Conflicting calculation ID {key}")
            continue
        unique[key] = e
        if e.protocol != protocol:
            excluded[key] = "protocol_mismatch"

    edges = [unique[key] for key in sorted(unique) if key not in excluded]
    paths, cycles = _basis(seed, edges, cycle_z_max)
    connected = set(paths)
    for e in edges:
        if e.a not in connected:
            excluded[e.calculation_id] = "disconnected"
    edges = [e for e in edges if e.a in connected]
    # Adding a noisy independent edge may change the spanning tree and hide
    # previously detected conflicts. Exclude those before testing new cycles.
    audit = list(quarantined)
    if audit:
        for cycle in audit:
            if not cycle.inconsistent or any(
                k not in unique or unique[k].protocol != protocol for k, _ in cycle.terms
            ):
                raise ValueError("Invalid historical cycle quarantine")
            for k, _ in cycle.terms:
                excluded[k] = "cycle_inconsistent"
        edges = [e for e in edges if e.calculation_id not in excluded]
        paths, cycles = _basis(seed, edges, cycle_z_max)
    while any(c.inconsistent for c in cycles):
        failed = [c for c in cycles if c.inconsistent]
        audit.extend(failed)
        for cycle in failed:
            for key, _ in cycle.terms:
                excluded[key] = "cycle_inconsistent"
        edges = [e for e in edges if e.calculation_id not in excluded]
        paths, cycles = _basis(seed, edges, cycle_z_max)

    for e in edges:
        if e.a not in paths:
            excluded[e.calculation_id] = "cycle_disconnected"
    nodes = (seed, *sorted(set(paths) - {seed}))
    estimates, covariance = _solve(nodes, [e for e in edges if e.a in paths])
    # A tree edge outside every cycle is a bridge. Only bridges on the
    # difference between the two seed paths make that contrast unchecked.
    covered = {key for cycle in cycles for key, _ in cycle.terms}
    bridges = {
        node: frozenset(e.calculation_id for e, _ in path if e.calculation_id not in covered)
        for node, path in paths.items()
    }
    return NetworkFit(
        nodes,
        estimates,
        covariance,
        tuple(audit + cycles),
        excluded,
        connected - set(paths),
        bridges,
    )
