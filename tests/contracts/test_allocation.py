"""Batch allocation uses explicit YAML settings including non-default limits."""

from collections import Counter
from pathlib import Path

import pytest

from leadopt.allocation import FepLimits, ParentQuota, fep_limits, parent_quotas, reserve_generation
from leadopt.config import Config, load_config
from leadopt.docking_budget import DockingBudget


def test_30000_slots_are_shared_including_the_single_resample(tmp_path):
    config = load_config(Path(__file__).parents[2] / "examples/leadopt.example.yaml")
    assert parent_quotas(config, ["P"]) == {"P": ParentQuota(29872, 128)}
    parents = ["C", "B", "A"]
    ledger = DockingBudget(tmp_path / "run.db", config.budget.max_docking_evaluations)
    first = reserve_generation(config, ledger, generation=2, parents=parents)
    again = reserve_generation(config, ledger, generation=2, parents=parents[::-1], resample=True)
    assert len(again) == 3
    totals = Counter()
    unique = set()
    for batch in first + again:
        assert 0 < len(batch.proposal_ids) <= 128
        totals[batch.parent_pose_id] += len(batch.proposal_ids)
        unique.update(batch.proposal_ids)
    assert totals == {"A": 10000, "B": 10000, "C": 10000}
    assert len(unique) == 30000
    assert ledger.counts().reserved == len(first + again) + 30000
    assert ledger.counts().remaining == 200000 - ledger.counts().reserved
    assert fep_limits(config, remaining_edges=48) == FepLimits(5, 7, 2, 1, 1)
    assert fep_limits(config, remaining_edges=1) == FepLimits(1, 1, 0, 0, 0)
    assert fep_limits(config, remaining_edges=0) == FepLimits(0, 0, 0, 0, 0)


def test_yaml_controls_allocation_and_resume(tmp_path):
    yaml = tmp_path / "config.yaml"
    yaml.write_text("""
search:
  max_generations: 2
  parents_per_generation: 2
  max_resamples_without_promotion: 0
generation:
  proposals_per_generation: 11
  proposals_per_parent: 6
  max_attempts_per_parent: 60
docking:
  max_candidates_per_parent: 3
  shortlist_per_parent: 2
rbfe:
  max_new_endpoints_per_generation: 2
  reserved_repair_edges_per_generation: 1
budget:
  max_docking_evaluations: 11
  max_rbfe_edges_per_generation: 3
  max_rbfe_edges_total: 5
""")
    cfg = load_config(yaml)
    assert parent_quotas(cfg, ["Z", "A"]) == {"A": ParentQuota(6, 0), "Z": ParentQuota(5, 0)}
    assert fep_limits(cfg, remaining_edges=5) == FepLimits(2, 3, 1, 0, 0)
    ledger = DockingBudget(tmp_path / "run.db", cfg.budget.max_docking_evaluations)
    batches = reserve_generation(cfg, ledger, generation=1, parents=["A", "Z"])
    assert [(x.parent_pose_id, len(x.proposal_ids)) for x in batches] == [
        ("A", 3),
        ("Z", 3),
        ("A", 2),
    ]
    for batch in batches:
        assert ledger.start(batch.batch_id) == (batch.control_id, *batch.proposal_ids)
    assert ledger.counts().remaining == 0
    assert reserve_generation(cfg, ledger, generation=1, parents=["Z", "A"]) == batches
    assert not any(ledger.start(batch.batch_id) for batch in batches)
    assert not reserve_generation(cfg, ledger, generation=2, parents=["A"])
    with pytest.raises(ValueError):
        reserve_generation(cfg, ledger, generation=3, parents=["A"])
    with pytest.raises(ValueError):
        parent_quotas(cfg, ["X", "Y", "Z"])


def test_per_parent_and_reserve_caps_apply_even_if_generation_is_larger():
    cfg = Config.model_validate(
        {
            "generation": {
                "proposals_per_generation": 50,
                "proposals_per_parent": 9,
                "resample_proposals_per_parent": 2,
            }
        }
    )
    assert parent_quotas(cfg, ["P"]) == {"P": ParentQuota(7, 2)}
