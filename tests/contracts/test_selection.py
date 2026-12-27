"""Decisions from deterministic RBFE observations, independent of docking scores."""

import pytest
from rdkit import Chem

from leadopt.config import Config
from leadopt.network import Observation, fit_network
from leadopt.selection import Candidate, assess, final_candidates, next_templates


def candidate(name, smiles="CCO", parent="P", lineage=None, role="candidate"):
    first = parent == "P"
    return Candidate(
        name,
        name,
        parent,
        1 if first else 2,
        lineage or (name if first else parent),
        Chem.MolFromSmiles(smiles),
        role,
    )


def fit(*edges):
    return fit_network(
        "P", [Observation(a + b, a, b, y, se, "test") for a, b, y, se in edges], protocol="test"
    )


def test_noncompliant_parent_can_lead_to_qualifying_child():
    config = Config.model_validate({"properties": {"clogp": Config().properties["clogp"]}})
    first = candidate("A", "CCCCCCCCCCCC")
    second = candidate("B", "CCCCCCCCCC", parent="A")
    network = fit(("P", "A", -0.80, 0.20), ("A", "B", -0.50, 0.10))
    (parent,) = next_templates([first], network, config)
    assert parent.final_failures == ("property:clogp",)
    (child,) = final_candidates([first, second], network, config)
    assert child.candidate == second
    assert child.seed.ddg == pytest.approx(-1.30)
    assert child.seed.se == pytest.approx(0.2236068)
    assert not child.promotion_failures


@pytest.mark.parametrize("gain,se", [(0.1, 0.05), (-0.05, 0.1), (-0.1, 0.1)])
def test_strict_gate_never_fills_slots_with_failures(gain, se):
    network = fit(("P", "A", gain, se))
    config = Config(properties={})
    assert not next_templates([candidate("A")], network, config)
    assert not final_candidates([candidate("A")], network, config)


def test_parent_is_the_generator_not_the_virtual_neighbor():
    config = Config(properties={})
    helper = candidate("I", role="intermediate")
    child = candidate("C")
    control = candidate("P", role="control")
    network = fit(("P", "I", 0.4, 0.1), ("I", "C", -1.2, 0.2))
    for select in (next_templates, final_candidates):
        (row,) = select([helper, child, control], network, config)
        assert row.candidate == child
        assert row.parent.ddg == pytest.approx(-0.80)
        assert row.parent.se == pytest.approx(0.2236068)
    assert not next_templates([child], fit(("P", "I", 0.4, 0.1)), config)
    improving = fit(("P", "I", -1.0, 0.1))
    assert not next_templates([helper], improving, config)
    assert not final_candidates([helper], improving, config)


def test_seed_relative_final_is_independent_of_promotion_and_reassessed():
    config = Config(properties={})
    a, b = candidate("A"), candidate("B", parent="A")
    network = fit(("P", "A", -1.5, 0.1), ("A", "B", 0.5, 0.1))
    assert not next_templates([b], network, config)
    assert [r.candidate for r in final_candidates([b, a], network, config)] == [a, b]
    updated = fit(("P", "A", -1.5, 0.1), ("A", "B", 0.5, 0.1), ("P", "B", 1, 0.1))
    assert not final_candidates([b, a], updated, config)
    assert "seed:pending" in assess(a, updated, config).final_failures


def test_first_children_are_independent_and_later_siblings_share_slots():
    config = Config(properties={})
    initial = [candidate("A"), candidate("B", "CCC"), candidate("C", "CCF")]
    children = [
        candidate("D", "CCN", "A"),
        candidate("E", "CCCl", "A"),
        candidate("F", "CCBr", "A"),
        candidate("G", "C1CC1", "B"),
    ]
    network = fit(
        *[
            (c.parent_pose_id, c.pose_id, -1.0 + i * 0.1, 0.03)
            for i, c in enumerate(initial + children)
        ]
    )
    assert len(next_templates(initial, network, config)) == 3
    assert len(next_templates(children[:3], network, config)) == 2
    rows = next_templates(reversed(children), network, config)
    assert [r.candidate.structure_id for r in rows] == ["D", "G", "E"]
    assert len(final_candidates(initial + children, network, config)) == 7


def test_forbidden_and_final_only_filters_are_distinct():
    network = fit(("P", "C", -0.8, 0.2))
    child = candidate("C", "Oc1ccccc1O")

    def decision(**filters):
        config = Config.model_validate({"properties": {}, "structural_filters": filters})
        return assess(child, network, config)

    assert decision().pains and not decision().final_failures
    assert not decision(pains="off").pains
    row = decision(pains="exclude_final", required_final_smarts=["N", "O"])
    assert row.final_failures == ("required:N", "pains")
    assert not row.promotion_failures
    row = decision(forbidden_smarts=["O"])
    assert row.promotion_failures == row.final_failures == ("forbidden:O",)


def test_ambiguous_comparison_parent_rejected_even_when_only_one_can_promote():
    # A -> C improves, B -> C does not. No choosing a parent after seeing RBFE.
    network = fit(("P", "A", -0.5, 0.1), ("P", "B", -2, 0.1), ("A", "C", -0.5, 0.1))
    ambiguous = [candidate("C", parent="A"), candidate("C", parent="B")]
    with pytest.raises(ValueError, match="Ambiguous"):
        next_templates(ambiguous, network, Config(properties={}))


def test_later_slots_balance_gain_penalty_and_diversity_without_relaxing_gate():
    config = Config(
        properties={"heavy_atoms": {"final": [1, 6], "target": [1, 5], "scale": 1, "weight": 1}},
        search={"parents_per_generation": 2},
        generation={"max_tanimoto_between_templates": 1.0},
    )
    rows = [
        candidate("A", "CCCCCCCCCCCC"),
        candidate("B", "CCCCCCCCCC"),
        candidate("C", "c1ccccc1"),
        candidate("D", "CCO"),
    ]
    network = fit(
        ("P", "A", -2, 0.1),
        ("P", "B", -1, 0.1),
        ("P", "C", -0.99, 0.1),
        ("P", "D", 0.1, 0.1),
    )
    for batch in (rows, reversed(rows)):
        picks = next_templates(batch, network, config)
        assert [item.candidate.structure_id for item in picks] == ["A", "C"]
