"""Deterministic synthetic RBFE observations, including shared paths and cache reuse."""

import math
from itertools import permutations

import numpy as np
import pytest

from leadopt.network import Contrast, Observation, fit_network


def edge(key, a, b, ddg, se, protocol="v1"):
    return Observation(key, a, b, ddg, se, protocol)


def fit(*edges, **kwargs):
    return fit_network("P", edges, protocol="v1", **kwargs)


def test_seed_anchor_and_shared_path_covariance_across_generations():
    first = edge("1", "P", "A", -0.80, 0.20)
    assert fit(first).contrast("P", "A") == Contrast(-0.80, 0.20, "unchecked")
    result = fit(first, edge("2", "A", "B", -0.50, 0.10))
    assert result.estimates["P"] == 0
    assert result.covariance[0].tolist() == [0, 0, 0]
    assert result.covariance[1, 2] == pytest.approx(0.04)
    seed = result.contrast("P", "B")
    assert seed.ddg == pytest.approx(-1.30)
    assert seed.se == pytest.approx(math.sqrt(0.05))
    parent = result.contrast("A", "B")
    assert parent.ddg == pytest.approx(-0.50)
    assert parent.se == pytest.approx(0.10)


@pytest.mark.parametrize("ddg,se", [(0.10, 0.05), (-0.05, 0.10), (-0.10, 0.10)])
def test_marginal_or_unfavorable_results_keep_sign_and_uncertainty(ddg, se):
    result = fit(edge("1", "P", "C", ddg, se)).contrast("P", "C")
    assert result.ddg == pytest.approx(ddg)
    assert result.se == pytest.approx(se)
    assert result.ddg + result.se >= 0


def test_intermediate_may_be_weaker_than_parent():
    first = edge("1", "P", "I", 0.4, 0.1)
    assert fit(first).contrast("P", "C") == Contrast(None, None, "disconnected")
    result = fit(first, edge("2", "I", "C", -1.2, 0.2)).contrast("P", "C")
    assert result.ddg == pytest.approx(-0.80)
    assert result.se == pytest.approx(math.sqrt(0.05))


def test_reuse_preserves_uncertainty_in_both_directions():
    forward = edge("1", "P", "C", -0.8, 0.2)
    reverse = edge("1", "C", "P", 0.8, 0.2)
    result = fit(forward, forward, reverse)
    assert not result.cycles
    assert result.contrast("P", "C") == Contrast(-0.8, 0.2, "unchecked")
    assert result.contrast("C", "P") == Contrast(0.8, 0.2, "unchecked")
    with pytest.raises(ValueError, match="Conflicting"):
        fit(forward, edge("1", "C", "P", -0.8, 0.2))


def test_independent_repeat_has_its_own_inverse_variance_weight_and_cycle():
    result = fit(edge("1", "P", "C", -1.0, 0.1), edge("2", "C", "P", 0.5, 0.2))
    contrast = result.contrast("P", "C")
    assert contrast.ddg == pytest.approx(-0.9)
    assert contrast.se == pytest.approx(math.sqrt(1 / 125))
    assert contrast.status == "checked"
    assert result.cycles[0].residual == pytest.approx(-0.5)


def test_signed_cycle_inside_a_branch_and_deterministic_fit():
    edges = [
        edge("1", "P", "A", -0.3, 0.2),
        edge("2", "A", "B", -0.5, 0.1),
        edge("3", "A", "C", -0.7, 0.1),
        edge("4", "B", "C", -0.3, 0.1),
    ]
    result = fit(*edges)
    other = fit(*reversed(edges))
    assert result.cycles == other.cycles
    np.testing.assert_array_equal(result.covariance, other.covariance)
    (cycle,) = result.cycles
    assert cycle.terms == (("4", 1), ("3", -1), ("2", 1))
    assert cycle.residual == pytest.approx(-0.10)
    assert cycle.se == pytest.approx(math.sqrt(0.03))
    assert not cycle.inconsistent
    assert result.contrast("B", "C").status == "checked"
    assert result.contrast("P", "C").status == "unchecked"
    assert result.contrast("A", "C").ddg == pytest.approx(-0.7 - 0.1 / 3)


def test_cycle_inconsistency_holds_affected_comparisons_only():
    result = fit(
        edge("1", "P", "A", -0.8, 0.1),
        edge("2", "A", "B", -0.5, 0.1),
        edge("3", "B", "P", -0.3, 0.1),
        edge("4", "B", "C", -0.1, 0.1),
        edge("5", "P", "D", 0.4, 0.1),
    )
    assert result.cycles[0].inconsistent
    assert result.excluded["4"] == "cycle_disconnected"
    assert result.contrast("P", "C") == Contrast(None, None, "pending")
    assert result.contrast("A", "B") == Contrast(None, None, "pending")
    assert result.contrast("P", "D") == Contrast(0.4, 0.1, "unchecked")


def test_cycle_threshold_is_strict():
    # The two standard errors combine to 5 exactly.
    edges = [edge("1", "P", "A", 0, 3), edge("2", "A", "P", 15, 4)]
    assert fit(*edges).contrast("P", "A").status == "checked"
    assert fit(*edges, cycle_z_max=2.99).contrast("P", "A").status == "pending"


def test_outer_cycle_fails_even_when_each_triangle_passes():
    edges = [
        edge("1", "P", "A", 0, 0.1),
        edge("2", "A", "B", 0, 0.1),
        edge("3", "A", "C", 0.45, 0.1),
        edge("4", "B", "C", 0, 0.1),
        edge("5", "A", "D", -0.45, 0.1),
        edge("6", "B", "D", 0, 0.1),
    ]
    for observations in permutations(edges):
        result = fit(*observations)
        assert result.excluded == dict.fromkeys("3456", "cycle_inconsistent")
        (cycle,) = result.cycles
        assert cycle.z == pytest.approx(4.5)
        assert result.contrast("P", "C").status == "pending"
        assert result.contrast("A", "B").status == "unchecked"


def test_long_outer_cycle_is_not_hidden_by_noisy_shortcuts():
    ring = "PABCDEFGHI"
    edges = [edge(f"e{a}", a, b, 0.2, 0.1) for a, b in zip(ring, ring[1:] + ring[0], strict=True)]
    shortcuts = [edge(f"p{b}", "P", b, 0, 5.0) for b in ring[2:-1]]
    result = fit(*edges, *shortcuts)
    assert result.excluded == {e.calculation_id: "cycle_inconsistent" for e in edges}
    assert result.contrast("P", "A").status == "pending"
    assert result.contrast("P", "D").se == pytest.approx(5)


def test_parallel_repeats_are_compared_to_each_other_as_well_as_the_tree_edge():
    result = fit(
        edge("1", "P", "A", 0, 5),
        edge("2", "P", "A", 0.4, 0.1),
        edge("3", "A", "P", 0.4, 0.1),
    )
    assert result.excluded == dict.fromkeys("23", "cycle_inconsistent")
    assert result.contrast("P", "A") == Contrast(0, 5, "unchecked")


def test_other_components_pose_states_and_protocols_are_not_joined():
    result = fit(
        edge("1", "P", "A:1", 0.4, 0.1),
        edge("2", "A:2", "B", -0.5, 0.2),
        edge("3", "A:1", "B", -1.0, 0.2, protocol="v2"),
    )
    assert result.nodes == ("P", "A:1")
    assert result.excluded == {"2": "disconnected", "3": "protocol_mismatch"}
    assert result.contrast("P", "B") == Contrast(None, None, "disconnected")
    assert fit().estimates == {"P": 0.0}


@pytest.mark.parametrize("ddg,se", [(1, 0), (1, -0.2), (math.nan, 1), (1, math.inf)])
def test_fit_rejects_invalid_prevalidated_observations(ddg, se):
    with pytest.raises(ValueError, match="Invalid RBFE"):
        fit(edge("1", "P", "A", ddg, se))
