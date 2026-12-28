"""Scale new MD work with the actual templates, never the BioHop seed count."""

import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from leadopt.allocation import FepLimits, fep_limits, planning_caps, total_edge_limit
from leadopt.config import Config, load_config
from leadopt.docking_budget import DockingBudget
from leadopt.state import State
from leadopt.telemetry import remaining_work


@pytest.mark.parametrize("parents", [1, 2, 3, 5, 7, 10, 20, 30])
def test_actual_parents_set_the_second_generation_budget(parents):
    config = Config(search={"parents_per_generation": 30}, biohop={"enabled": True})
    cap = total_edge_limit(config)
    assert cap == 8 + 5 * 3 * 30
    limits = fep_limits(config, generation=2, parent_count=parents, remaining_edges=cap - 8)
    assert limits.endpoints == 2 * parents
    assert limits.edges == 3 * parents
    assert limits.repair_priority == parents
    assert limits.held_edge == limits.held_endpoint == 1


def test_explicit_initial_and_per_parent_settings_and_total():
    assert total_edge_limit(Config()) == 158
    assert total_edge_limit(Config(search={"max_generations": 5})) == 128
    cfg = Config(
        search={"max_generations": 5},
        rbfe={
            "initial_endpoints": 2,
            "initial_edges": 3,
            "endpoints_per_parent": 1,
            "edges_per_parent": 2,
        },
    )
    assert total_edge_limit(cfg) == 83
    assert fep_limits(cfg, remaining_edges=83) == FepLimits(1, 2, 1, 1, 1)
    # Do not hold an endpoint if doing so would take one parent's only chance.
    assert fep_limits(cfg, generation=2, parent_count=5, remaining_edges=80) == FepLimits(
        5, 10, 5, 0, 0
    )


def test_manual_caps_and_small_remaining_balance():
    cfg = Config(
        rbfe={"max_new_endpoints_per_generation": 7, "reserved_repair_edges_per_generation": 2},
        budget={"max_rbfe_edges_per_generation": 13, "max_rbfe_edges_total": 32},
    )
    assert total_edge_limit(cfg) == 32
    limits = fep_limits(cfg, generation=2, parent_count=10, remaining_edges=24)
    assert (limits.endpoints, limits.edges, limits.repair_priority) == (7, 13, 2)
    assert fep_limits(cfg, generation=2, parent_count=10, remaining_edges=1) == FepLimits(
        1, 1, 0, 0, 0
    )
    assert total_edge_limit(Config(budget={"max_rbfe_edges_per_generation": 12})) == 68


def test_native_guard_allows_repairs_before_the_manual_cap_saturates():
    # At three parents, six endpoints leave three spare edges. At ten, a nine-edge
    # cap can only serve nine endpoints and leaves no spare edges.
    cfg = Config(budget={"max_rbfe_edges_per_generation": 9})
    assert planning_caps(cfg) == (9, 9, 3)
    cfg = Config(budget={"max_rbfe_edges_per_generation": 14})
    assert planning_caps(cfg) == (14, 14, 4)


def test_single_edge_at_every_generation_without_a_hold():
    cfg = Config(
        search={"max_generations": 5, "parents_per_generation": 1},
        rbfe={
            "initial_endpoints": 1,
            "initial_edges": 1,
            "endpoints_per_parent": 1,
            "edges_per_parent": 1,
        },
    )
    assert total_edge_limit(cfg) == 5
    for n in range(1, 6):
        assert fep_limits(cfg, generation=n, remaining_edges=6 - n) == FepLimits(1, 1, 0, 0, 0)


@pytest.mark.parametrize("version", ["schema_version: 1\n", ""])
def test_v1_or_unversioned_yaml_preserves_original_shared_limits(tmp_path, version):
    path = tmp_path / "limits.yaml"
    path.write_text(version + "seed: 42\n")
    cfg = load_config(path)
    assert cfg.schema_version == 1
    assert total_edge_limit(cfg) == 48
    assert cfg.search.parents_per_generation == 3
    assert fep_limits(cfg, generation=2, parent_count=3, remaining_edges=42) == FepLimits(
        5, 7, 2, 1, 1
    )


def _job(name, edges):
    return SimpleNamespace(
        endpoints=(name,),
        manifest_sha256="hash",
        calculations={f"{name}-{i}": (f"a{i}", f"b{i}") for i in range(edges)},
    )


def test_resume_generation_uses_saved_parent_ids_and_prior_balance(tmp_path):
    path = tmp_path / "state.sqlite"
    cfg = Config(budget={"max_rbfe_edges_total": 13})
    state = State(path, cfg)
    DockingBudget(path, cfg.budget.max_docking_evaluations)
    state.start_generation(1, ["seed"])
    state.reserve(1, _job("A", 8), "v")
    before = state.start_generation(2, ["Z", "A"])
    assert (before.endpoints, before.edges) == (4, 5)
    state.reserve(2, _job("B", 3), "v")
    after = State(path, cfg).start_generation(2, ["A", "Z"])
    assert before == after
    with pytest.raises(ValueError):
        state.start_generation(2, ["A", "B"])
    state.reserve(2, _job("B", 3), "v")
    balance = remaining_work(path, 2, cfg)
    assert balance["rbfe_edges_total"] == balance["rbfe_edges_generation"] == 2
    assert balance["endpoints_generation"] == 3
    with pytest.raises(ValueError, match="budget"):
        state.reserve(2, _job("C", 3), "v")
    assert state.count() == 11


def test_dynamic_generation_caps_are_enforced_atomically(tmp_path):
    path = tmp_path / "state.sqlite"
    cfg = Config()
    state = State(path, cfg)
    state.start_generation(2, ["A"])
    state.reserve(2, _job("a", 1), "v")
    state.reserve(2, _job("b", 1), "v")
    with pytest.raises(ValueError, match="budget"):
        state.reserve(2, _job("c", 1), "v")
    with pytest.raises(ValueError, match="budget"):
        state.reserve(2, _job("b", 3), "v")
    assert state.count() == 2
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT COUNT(*) FROM endpoints").fetchone() == (2,)
