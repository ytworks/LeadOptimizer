"""Exercise production ledger limits for complete and underfilled five-generation runs."""

from pathlib import Path
from types import SimpleNamespace

from leadopt.allocation import total_edge_limit
from leadopt.config import load_config
from leadopt.state import State


def test_five_generation_budget(tmp_path):
    path = tmp_path / "search.yaml"
    path.write_text("schema_version: 2\nsearch:\n  max_generations: 5\n")
    config = load_config(path)
    assert config.search.parents_per_generation == 10
    assert total_edge_limit(config) == 128
    for scenario, counts, expected in (
        ("full", [1, 10, 10, 10, 10], [8, 30, 30, 30, 30]),
        ("variable", [1, 4, 10, 1, 6], [8, 12, 30, 3, 18]),
    ):
        database = tmp_path / f"{scenario}.sqlite"
        plans = {}
        for generation, (count, edges) in enumerate(zip(counts, expected, strict=True), 1):
            state = State(database, config)
            parents = [f"parent-{i}" for i in range(count)] if generation > 1 else ["seed"]
            plan = state.start_generation(generation, parents)
            assert (plan.endpoints, plan.edges) == (6 if generation == 1 else count * 2, edges)
            plans[generation] = (parents, plan)
            # Only ledger reservations. Every endpoint has a direct edge,
            # and all spare slots represent independent verification attempts.
            targets = tuple(f"g{generation}-t{i}" for i in range(plan.endpoints))
            job = SimpleNamespace(
                calculations={
                    f"g{generation}-edge{i}": (parents[i % count], targets[i % len(targets)])
                    for i in range(edges)
                },
                endpoints=targets,
                manifest_sha256=f"manifest-{generation}",
            )
            state.reserve(generation, job, "protocol")
            state.reserve(generation, job, "protocol")
            assert state.count() == sum(expected[:generation])
        replay = State(database, config)
        for generation, (parents, plan) in plans.items():
            assert replay.start_generation(generation, list(reversed(parents))) == plan
        assert replay.count() == sum(expected)


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as work:
        test_five_generation_budget(Path(work))
