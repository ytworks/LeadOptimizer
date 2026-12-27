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


def fep_limits(config: Config, *, remaining_edges: int) -> FepLimits:
    """Hold at most one direct edge and endpoint, never reset the generation budget."""
    if not 0 <= remaining_edges <= config.budget.max_rbfe_edges_total:
        raise ValueError("Invalid run-wide remaining edge count")
    edges = min(remaining_edges, config.budget.max_rbfe_edges_per_generation)
    endpoints = min(edges, config.rbfe.max_new_endpoints_per_generation)
    hold = int(bool(config.search.max_resamples_without_promotion) and min(edges, endpoints) > 1)
    priority = min(config.rbfe.reserved_repair_edges_per_generation, max(0, edges - hold - 1))
    return FepLimits(endpoints - hold, edges - hold, priority, hold, hold)
