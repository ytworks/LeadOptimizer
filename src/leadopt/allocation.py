"""Deterministic, configuration-driven work limits before calling any engine."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest

from leadopt.config import Config
from leadopt.docking_budget import DockingBudget


@dataclass(frozen=True)
class ParentQuota:
    initial: int
    resample: int


@dataclass(frozen=True)
class DockingBatch:
    batch_id: str
    parent_pose_id: str
    control_id: str
    proposal_ids: tuple[str, ...]


def parent_quotas(config: Config, parents: Sequence[str]) -> dict[str, ParentQuota]:
    """Divide one shared generation cap across parents, independent of completion order."""
    if not 1 <= len(parents) <= config.search.parents_per_generation:
        raise ValueError("Unexpected number of parent templates")
    if len(set(parents)) != len(parents) or not all(parents):
        raise ValueError("Expected distinct parent pose IDs")
    g = config.generation
    base, remainder = divmod(g.proposals_per_generation, len(parents))
    result = {}
    for index, parent in enumerate(sorted(parents)):
        n = min(base + (index < remainder), g.proposals_per_parent)
        # A small user-defined quota must leave at least half for the initial search.
        reserve = 0
        if config.search.max_resamples_without_promotion:
            reserve = min(g.resample_proposals_per_parent, n // 2)
        result[parent] = ParentQuota(n - reserve, reserve)
    return result


def reserve_generation(
    config: Config,
    ledger: DockingBudget,
    *,
    generation: int,
    parents: Sequence[str],
    resample: bool = False,
) -> list[DockingBatch]:
    """Reserve sequential parent batches in round-robin order before generating molecules.

    Replay the original parent set when resuming. Only call the resample pass
    after a generation with no promotions. A replay returns the same slot IDs,
    but ledger.start() will never charge or dispatch a started batch again.
    """
    if not 1 <= generation <= config.search.max_generations:
        raise ValueError("Generation outside configured limits")
    quotas = parent_quotas(config, parents)
    size = config.docking.max_candidates_per_parent
    starts = [range(0, q.resample if resample else q.initial, size) for q in quotas.values()]
    batches = []
    for offsets in zip_longest(*starts):
        for index, (parent, start) in enumerate(zip(quotas, offsets, strict=True)):
            if start is None:
                continue
            q = quotas[parent]
            count = min(size, (q.resample if resample else q.initial) - start)
            key = f"g{generation:04d}-p{index:03d}-r{int(resample)}-b{start // size:05d}"
            control = f"{key}-control-{parent}"
            ids = [f"{key}-{i:05d}" for i in range(count)]
            # Bind the parent ID into the persisted request, even for an unchanged slot count.
            admitted = ledger.reserve_batch(key, control_id=control, candidate_ids=ids)
            if admitted:
                batches.append(DockingBatch(key, parent, control, admitted))
    return batches


@dataclass(frozen=True)
class FepLimits:
    initial_endpoints: int
    initial_edges: int
    repair_priority: int
    held_endpoint: int
    held_edge: int

    @property
    def edges(self) -> int:
        return self.initial_edges + self.held_edge

    @property
    def endpoints(self) -> int:
        return self.initial_endpoints + self.held_endpoint


def _generation_capacity(config: Config, generation: int, parent_count: int) -> tuple[int, int]:
    """Unspent capacity before the run-wide balance and the optional resample hold."""
    rbfe = config.rbfe
    edges = config.budget.max_rbfe_edges_per_generation
    endpoints = rbfe.max_new_endpoints_per_generation
    if config.schema_version == 2:
        if generation == 1:
            size, count = rbfe.initial_edges, rbfe.initial_endpoints
        else:
            size = parent_count * rbfe.edges_per_parent
            count = parent_count * rbfe.endpoints_per_parent
        edges = size if edges == "auto" else min(edges, size)
        endpoints = count if endpoints == "auto" else min(endpoints, count)
    return min(endpoints, edges), edges


def total_edge_limit(config: Config) -> int:
    """Theoretical all-generations ceiling, independent of the actual parent history."""
    cap = config.budget.max_rbfe_edges_total
    if cap != "auto":
        return cap
    initial = _generation_capacity(config, 1, 1)[1]
    subsequent = _generation_capacity(config, 2, config.search.parents_per_generation)[1]
    return initial + (config.search.max_generations - 1) * subsequent


def fep_limits(
    config: Config, *, remaining_edges: int, generation: int = 1, parent_count: int = 1
) -> FepLimits:
    """Share a single hold across parents, only when it leaves each a first chance."""
    if not 0 <= remaining_edges <= total_edge_limit(config):
        raise ValueError("Invalid run-wide remaining edge count")
    if not 1 <= generation <= config.search.max_generations:
        raise ValueError("Generation outside configured limits")
    if not 1 <= parent_count <= config.search.parents_per_generation:
        raise ValueError("Unexpected number of parent templates")
    endpoints, edges = _generation_capacity(config, generation, parent_count)
    edges = min(remaining_edges, edges)
    endpoints = min(edges, endpoints)
    first_pass = parent_count if config.schema_version == 2 else 1
    hold = int(bool(config.search.max_resamples_without_promotion) and endpoints > first_pass)
    repair = config.rbfe.reserved_repair_edges_per_generation
    priority = edges - endpoints if repair == "auto" else min(repair, max(0, edges - hold - 1))
    return FepLimits(endpoints - hold, edges - hold, priority, hold, hold)


def planning_caps(config: Config) -> tuple[int, int, int]:
    """Absolute guard for offline planning. Search also passes each job's smaller share."""
    total = total_edge_limit(config)
    generations = [(1, 1)]
    if config.search.max_generations > 1:
        parents = config.search.parents_per_generation
        generations.append((2, parents))
        if config.rbfe.reserved_repair_edges_per_generation == "auto":
            # Once an edge cap binds, endpoint counts may still grow and the
            # repair allowance shrinks. Check both sides of that breakpoint.
            cap = min(total, _generation_capacity(config, 2, parents)[1])
            before = cap // config.rbfe.edges_per_parent
            generations.extend((2, p) for p in (before, before + 1) if 0 < p < parents)
    plans = [
        fep_limits(config, remaining_edges=total, generation=n, parent_count=p)
        for n, p in generations
    ]
    return (
        max(limits.endpoints for limits in plans),
        max(limits.edges for limits in plans),
        max(limits.repair_priority for limits in plans),
    )
