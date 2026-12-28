"""Parent-local docking priorities, bounded diversity search and property exploration."""

from dataclasses import replace

import pytest
from rdkit import Chem, DataStructs

from leadopt.config import Config
from leadopt.generation_csv import GenerationRecord
from leadopt.selection import Candidate
from leadopt.shortlist import shortlist


def row(name, smiles, score, *, batch="batch", parent="P", role="candidate"):
    candidate = Candidate(name, name, parent, 1, name, Chem.MolFromSmiles(smiles), role)
    return GenerationRecord(candidate, name, batch, score)


def pick(records, *, limit=2, controls=None, sites=None, properties=None, threshold=0.85):
    config = Config(
        properties=properties or {},
        docking={"shortlist_per_parent": limit},
        generation={"max_tanimoto_between_templates": threshold},
    )
    return shortlist(
        records,
        parent=Chem.MolFromSmiles("CCC"),
        controls=controls if controls is not None else {"batch": -5.0},
        sites=sites or {},
        config=config,
    )


def test_rank_uses_only_matching_control_and_one_pose_per_structure():
    a = row("A", "CCO", -10.0, batch="first")
    b = row("B", "CCN", -7.0, batch="second")
    other = replace(a, candidate=replace(a.candidate, pose_id="A2"), docking_score=-9.8)
    controls = {"first": -9.0, "second": -4.0}
    assert pick([other, a, b], controls=controls, limit=3) == ["B", "A"]
    assert pick([b, a, other], controls=controls, limit=3) == ["B", "A"]


def test_docking_failure_bad_control_or_non_candidate_cannot_compete():
    a = row("A", "CCO", -8.0)
    rows = [
        a,
        row("control", "CCC", -100, role="control"),
        row("I", "CCCC", -99, role="intermediate"),
        row("missing", "CCCC", -98, batch="unknown"),
        row("bad", "CCCC", -97, batch="invalid"),
        row("failed", "CCCC", None),
        row("nan", "CCCC", float("nan")),
        row("charged", "C[NH3+]", -96),
        replace(row("clash", "CCF", -95), docking_reason="receptor_clash"),
    ]
    assert pick(rows, controls={"batch": -5, "invalid": float("inf")}) == ["A"]
    assert pick([a], controls={}) == []
    assert pick([]) == []


def test_comparison_scope_or_pose_collisions_fail():
    a = row("A", "CCO", -8.0)
    with pytest.raises(ValueError, match="single parent"):
        pick([a, row("B", "CCN", -7.0, parent="Q")])
    with pytest.raises(ValueError, match="Ambiguous pose"):
        pick([a, a])


RULES = {"heavy_atoms": {"final": [1, 4], "target": [2, 3], "scale": 1, "weight": 1.0}}


@pytest.mark.parametrize("score,expected", [(-5.1, ["A", "C"]), (-5.0, ["A", "B"])])
def test_reserves_a_slot_only_for_a_promising_property_violation(score, expected):
    rows = [row("A", "CCO", -9), row("B", "CCN", -8), row("C", "CCCCCC", score)]
    assert pick(rows, properties=RULES) == expected


def test_target_penalty_breaks_a_tie_among_final_passes():
    rows = [row("A", "CCCC", -8), row("B", "CCN", -8)]
    assert pick(rows, properties=RULES) == ["B", "A"]


def test_unrepresented_site_precedes_a_second_edit_at_the_same_site():
    rows = [row("A", "CCO", -8), row("B", "CCN", -8), row("C", "CCF", -8)]
    assert pick(rows, sites={"A": "x", "B": "x", "C": "y"}) == ["A", "C"]
    assert pick(rows[::-1], sites={"A": "x", "B": "x", "C": "y"}) == ["A", "C"]


def test_similar_analogs_yield_a_slot_to_a_distinct_cluster():
    rows = [row("A", "CCCO", -8), row("B", "CCCCO", -8), row("C", "c1ccccc1", -8)]
    result = pick(rows, sites={"A": "x", "B": "y", "C": "z"}, threshold=0.4)
    assert "C" in result and len(result) == 2


def test_large_generation_never_builds_an_all_pairs_similarity_table(monkeypatch):
    original = DataStructs.BulkTanimotoSimilarity
    comparisons = 0

    def count(fp, leaders):
        nonlocal comparisons
        comparisons += len(leaders)
        return original(fp, leaders)

    monkeypatch.setattr(DataStructs, "BulkTanimotoSimilarity", count)
    base = row("A", "CCO", -8.0)
    # Repeated fingerprints are deliberately tied, with unique ledger identities.
    rows = [
        replace(base, candidate=replace(base.candidate, structure_id=str(i), pose_id=str(i)))
        for i in range(30_000)
    ]
    result = pick(rows, limit=12, threshold=1.0)
    assert len(result) == len(set(result)) == 12
    assert comparisons <= 30_000 * 12


def test_single_slot_is_never_overwritten_by_off_range_reservation():
    rows = [row("A", "CCO", -7), row("B", "CCCCCCCC", -5.1)]
    assert pick(rows, properties=RULES, limit=1) == ["A"]
    assert pick(rows[1:], properties=RULES, limit=1) == ["B"]


def test_boltz2_expands_the_first_pass_without_changing_the_diversity_rules():
    records = [row(str(i), "CCO", -i) for i in range(30)]
    records += [row("off-range", "CCCCCCCC", -5.5)]
    options = {"parent": Chem.MolFromSmiles("CCC"), "controls": {"batch": -5.0}, "sites": {}}
    first = shortlist(records, config=Config(boltz2={"enabled": True}, properties=RULES), **options)
    assert len(first) == 24 and first[-1] == "off-range"
    assert first == pick(records[::-1], properties=RULES, limit=24)
    legacy = shortlist(records, config=Config(properties=RULES), **options)
    assert len(legacy) == 12 and legacy[-1] == "off-range"
