"""Exploratory picks may advance without evidence of improved binding."""

from dataclasses import replace

import pytest
from rdkit import Chem
from test_generation_csv import network, record

from leadopt.config import Config
from leadopt.generation import finish_generation
from leadopt.search import Search


def posed(name, smiles, *, control=-6, **kwargs):
    row = record(name, smiles=smiles, control_score=control, **kwargs)
    mol = row.candidate.mol
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(i), 1.0, 2.0))
    mol.AddConformer(conf)
    return row


def select(tmp_path, records, *, fit=None, previous=None, config=None):
    return finish_generation(
        tmp_path,
        len(previous or {}) + 1,
        records,
        previous=previous or {},
        fit=fit or network(),
        config=config or Config(schema_version=2, properties={}),
        write_csv=False,
    )


def names(picks):
    return [r.candidate.pose_id for r in picks]


@pytest.mark.parametrize("count", [1, 3, 5, 10, 20, 30])
def test_template_count_independent_of_fep_shortlist_and_recommendation_count(tmp_path, count):
    config = Config(
        schema_version=2,
        search={"parents_per_generation": count, "recommended_count": 4},
        docking={"shortlist_per_parent": 1},
        generation={"max_tanimoto_between_templates": 1.0},
        properties={},
    )
    batch = [
        posed(str(i), "C" * i + "O", score=-10 + 0.1 * i, fep_reason="not_shortlisted")
        for i in range(1, 32)
    ]
    first = select(tmp_path, batch, config=config)
    assert len(first.templates) == count
    assert names(first.templates) == names(
        select(tmp_path, reversed(batch), config=config).templates
    )
    assert len(first.recommended) == 4
    assert not first.finals
    picked = sorted((r for r in first.records if r.is_template), key=lambda r: r.selection_rank)
    assert [r.selection_rank for r in picked] == list(range(1, count + 1))
    assert all(r.selection_reason == "docking_rank" for r in picked)
    assert all(r.promotion_ddg is None and not r.rbfe_improvement_confirmed for r in picked)


def test_fep_direction_ranks_even_if_gain_is_uncertain_and_missing_is_not_failure(tmp_path):
    batch = [
        posed("A", "CCO", score=-4, fep_attempt_ids=("PA",)),
        posed("B", "CCN", score=-11, fep_attempt_ids=("PB",)),
        posed("C", "CCF", score=-8, fep_attempt_ids=("PC",), fep_reason="few_samples:complex"),
        posed("D", "CCC", score=-6, fep_attempt_ids=("PD",)),
    ]
    result = select(
        tmp_path,
        batch,
        fit=network(("P", "A", -0.05, 0.1), ("P", "B", 0.2, 0.1), ("P", "D", -2, 0.1)),
    )
    assert names(result.templates) == ["D", "A", "C", "B"]
    assert names(result.finals) == ["D"]
    a, b, c, d = result.records
    assert a.selection_reason == "rbfe_favorable" and not a.rbfe_improvement_confirmed
    assert d.rbfe_improvement_confirmed
    assert c.selection_reason == "docking_rank" and c.promotion_ddg is None
    assert b.selection_reason == "rbfe_unfavorable" and not b.rbfe_improvement_confirmed


def test_control_corrected_ranks_within_each_parent_and_lineage_limit(tmp_path):
    batch = [
        posed("A", "CCO", score=-15, control=-14, parent="left"),
        posed("B", "CCCl", score=-11, control=-7, parent="left"),
        posed("C", "CCN", score=-8, control=-7, parent="right"),
        posed("D", "CCF", score=-9, control=-6, parent="right"),
    ]
    cfg = Config(
        schema_version=2,
        search={"max_children_per_lineage": 1},
        properties={},
        generation={"max_tanimoto_between_templates": 1.0},
    )
    # B and D both have rank zero. Their raw scores do not break the tie.
    batch[3] = replace(batch[3], candidate=replace(batch[3].candidate, structure_id="AAA"))
    result = select(tmp_path, batch, previous={1: ()}, config=cfg)
    assert names(result.templates) == ["D", "B"]
    assert len(result.recommended) == 4


def test_parent_local_docking_rank_includes_evaluated_poses(tmp_path):
    rows = [
        posed("A", "CCO", score=-10, parent="left", fep_attempt_ids=("left-A",)),
        posed("B", "CCN", score=-9, parent="left"),
        posed("C", "CCF", score=-8, parent="right"),
    ]
    fit = network(("P", "left", -1, 0.1), ("left", "A", 1, 0.1))
    result = select(tmp_path, rows, previous={1: ()}, fit=fit)
    # A ranks ahead of B in docking, although it was later measured as worse.
    assert names(result.templates) == ["C", "B", "A"]


def test_no_revival_of_invalid_controls_helpers_or_missing_coordinates(tmp_path):
    nonfinite = posed("bad_xyz", "CCl")
    nonfinite.candidate.mol.GetConformer().SetAtomPosition(0, (float("nan"), 1, 2))
    batch = [
        nonfinite,
        posed("bridge", "CCN", helper_attempt_ids=("bridge",)),
        posed("invalid", "CCCl", control=None),
        posed("failed", "NN", control=-6, docking_reason="receptor_clash"),
        posed("charge", "C[NH3+]"),
        posed("filtered", "CCF", filter_reasons=("bad",)),
        posed("forbidden", "CS"),
        record("missing", control_score=-8),
        posed("valid", "CCO"),
    ]
    config = Config(schema_version=2, structural_filters={"forbidden_smarts": ["S"]})
    result = select(tmp_path, batch, config=config)
    assert names(result.templates) == names(result.recommended) == ["valid"]
    assert not result.finals
    assert result.templates[0].properties.final.total > 0


def test_similarity_and_identity_limits_apply_to_unevaluated_candidates(tmp_path):
    a = posed("A", "CCCO", score=-10)
    batch = [
        a,
        replace(a, candidate=replace(a.candidate, pose_id="other_pose"), docking_score=-9),
        posed("B", "CCCCO", score=-8),
        posed("C", "c1ccccc1", score=-7),
    ]
    result = select(
        tmp_path,
        batch,
        config=Config(
            schema_version=2,
            properties={},
            generation={"max_tanimoto_between_templates": 0.4},
        ),
    )
    assert names(result.templates) == ["A", "C"]
    assert len({row.candidate.structure_id for row in result.recommended}) == len(
        result.recommended
    )


def test_seed_connected_child_with_unconnected_parent_can_be_recommended(tmp_path):
    first = select(tmp_path, [posed("A", "CCO")])
    result = select(
        tmp_path,
        [posed("B", "CCN", parent="A", fep_attempt_ids=("PB",), fep_origin="P")],
        previous={1: first.records},
        fit=network(("P", "B", -2, 0.1)),
    )
    assert names(result.recommended) == ["B", "A"]
    assert names(result.finals) == ["B"]
    assert result.templates[0].parent.ddg is None
    assert result.records[0].selection_reason == "rbfe_favorable"
    assert result.records[0].selection_evidence_origin == "seed"
    assert not result.records[0].rbfe_improvement_confirmed


def test_invalidated_network_revises_recommendations_but_keeps_historical_ranks(tmp_path):
    rows = [posed("A", "CCO", fep_attempt_ids=("PA",)), posed("B", "CCN", score=-9)]
    first = select(tmp_path, rows, fit=network(("P", "A", -1, 0.1)))
    assert names(first.recommended) == ["A", "B"]
    updated = select(tmp_path, [], previous={1: first.records}, fit=network(("P", "A", 1, 0.1)))
    assert names(updated.recommended) == ["B", "A"]
    assert first.records[0].selection_rank == 1 and first.records[0].rbfe_improvement_confirmed
    assert not updated.finals


def test_reranking_a_current_batch_replaces_obsolete_selection_evidence(tmp_path):
    config = Config(schema_version=2, properties={}, search={"parents_per_generation": 1})
    rows = [posed("A", "CCO", fep_attempt_ids=("PA",)), posed("B", "CCN", score=-9)]
    first = select(tmp_path, rows, fit=network(("P", "A", -1, 0.1)), config=config)
    updated = select(tmp_path, first.records, fit=network(("P", "A", 1, 0.1)), config=config)
    assert names(updated.templates) == ["B"]
    assert updated.records[0] == rows[0]
    assert updated.records[1].is_template and updated.records[1].selection_rank == 1


def test_unconnected_parent_orders_both_measured_directions_around_unmeasured(tmp_path):
    rows = [
        posed("bad", "CCO", parent="X", score=-10.5, fep_attempt_ids=("Pbad",)),
        posed("good", "CCN", parent="X", score=-9, fep_attempt_ids=("Pgood",)),
        posed("unmeasured", "CCF", parent="X", score=-10),
    ]
    fit = network(("P", "bad", 7.56, 0.17), ("P", "good", -3.0, 0.1))
    cfg = Config(search={"max_children_per_lineage": 3}, properties={})
    result = select(tmp_path, rows, fit=fit, previous={1: ()}, config=cfg)
    assert names(result.templates) == ["good", "unmeasured", "bad"]
    assert names(result.finals) == ["good"]
    assert names(result.recommended) == ["good", "unmeasured", "bad"]
    bad, good, unmeasured = result.records
    assert bad.selection_reason == "rbfe_unfavorable"
    assert good.selection_reason == "rbfe_favorable"
    assert unmeasured.selection_reason == "docking_rank"
    assert not any(r.rbfe_improvement_confirmed for r in result.records)
    assert all(r.promotion_ddg is None for r in result.records)


def test_mixed_origins_determine_direction_but_rank_by_seed(tmp_path):
    # A improves on X but is worse than seed. B has no measured parent.
    # C improves on seed but is worse than its own parent Y.
    fit = network(
        ("P", "X", 4, 0.1),
        ("X", "A", -2, 0.1),
        ("P", "B", -1, 0.1),
        ("P", "Y", -3, 0.1),
        ("Y", "C", 1, 0.1),
    )
    rows = [
        posed("A", "CCO", parent="X", fep_attempt_ids=("XA",)),
        posed("B", "CCN", parent="Z", fep_attempt_ids=("PB",)),
        posed("C", "CCF", parent="Y", fep_attempt_ids=("YC",)),
        posed("D", "CCC", parent="Z"),
    ]
    result = select(tmp_path, rows, fit=fit, previous={1: ()})
    assert names(result.templates) == ["B", "A", "D", "C"]
    assert names(result.recommended) == ["C", "B", "D", "A"]
    assert names(result.finals) == ["C", "B"]
    assert [r.selection_evidence_origin for r in result.records] == [
        "parent",
        "seed",
        "parent",
        "docking",
    ]


@pytest.mark.parametrize("limit", [1, 3])
def test_favorable_children_compete_on_cumulative_gain_across_parents(tmp_path, limit):
    fit = network(
        ("P", "strong", -2.5, 0.1),
        ("strong", "best", -0.3, 0.1),
        ("P", "mid", -1.0, 0.1),
        ("P", "weak", 2.0, 0.1),
        ("weak", "behind", -0.8, 0.1),
    )
    rows = [
        posed("behind", "CCO", parent="weak", fep_attempt_ids=("weakbehind",)),
        posed("mid", "CCN", parent="open", fep_attempt_ids=("Pmid",)),
        posed("best", "CCF", parent="strong", fep_attempt_ids=("strongbest",)),
    ]
    config = Config(search={"parents_per_generation": limit}, properties={})
    for batch in (rows, reversed(rows)):
        result = select(tmp_path, batch, fit=fit, previous={1: ()}, config=config)
        assert names(result.templates) == ["best", "mid", "behind"][:limit]
        assert result.templates[0].seed.ddg == pytest.approx(-2.8)
        assert result.templates[0].parent.ddg == pytest.approx(-0.3)
        assert names(result.finals) == ["best", "mid"]


@pytest.mark.parametrize("k,winner", [(0.0, "A"), (1.0, "B")])
def test_seed_uncertainty_includes_the_entire_path(tmp_path, k, winner):
    fit = network(
        ("P", "X", -1.5, 0.9),
        ("X", "A", -0.9, 0.1),
        ("P", "Y", -1.2, 0.1),
        ("Y", "B", -0.7, 0.1),
    )
    rows = [
        posed("A", "CCO", parent="X", fep_attempt_ids=("XA",)),
        posed("B", "CCN", parent="Y", fep_attempt_ids=("YB",)),
    ]
    config = Config(rbfe={"uncertainty_multiplier": k}, properties={})
    result = select(tmp_path, rows, fit=fit, previous={1: ()}, config=config)
    assert names(result.templates)[0] == winner
    assert result.templates[0].seed_bound == pytest.approx(result.finals[0].seed_bound)


def test_default_ten_slots_fill_in_order_across_all_three_tiers(tmp_path):
    rows = []
    edges = []
    for i in range(12):
        name, parent = f"C{i}", f"X{i}"
        ids = ()
        if i < 4 or i >= 8:
            ids = (parent + name,)
            edges.append(("P", parent, -i / 10, 0.1))
            edges.append((parent, name, -0.5 if i < 4 else 0.5, 0.1))
        rows.append(posed(name, "C" * (i + 1) + "O", parent=parent, fep_attempt_ids=ids))
    cfg = Config(properties={}, generation={"max_tanimoto_between_templates": 1.0})
    fit = network(*edges)
    result = select(tmp_path, rows, fit=fit, previous={1: ()}, config=cfg)
    assert len(result.templates) == 10
    assert names(result.templates)[0] == "C3"
    picked = sorted((r for r in result.records if r.is_template), key=lambda r: r.selection_rank)
    assert [r.selection_reason for r in picked] == (
        ["rbfe_favorable"] * 4 + ["docking_rank"] * 4 + ["rbfe_unfavorable"] * 2
    )
    replay = select(tmp_path, reversed(rows), fit=fit, previous={1: ()}, config=cfg)
    assert names(replay.templates) == names(result.templates)


def test_parent_loss_competes_on_seed_within_its_tier_and_can_still_be_final(tmp_path):
    fit = network(
        ("P", "strong", -2.5, 0.1),
        ("strong", "hit", 0.15, 0.1),
        ("P", "weak", 1.8, 0.1),
        ("weak", "miss", 0.02, 0.1),
    )
    rows = [
        posed("miss", "CCO", parent="weak", fep_attempt_ids=("weakmiss",)),
        posed("hit", "CCF", parent="strong", fep_attempt_ids=("stronghit",)),
        posed("pending", "CCN", parent="other"),
    ]
    result = select(tmp_path, rows, fit=fit, previous={1: ()})
    assert names(result.templates) == ["pending", "hit", "miss"]
    assert result.records[1].selection_reason == "rbfe_unfavorable"
    assert names(result.recommended)[0] == "hit"
    assert names(result.finals) == ["hit"]
    assert result.finals[0].seed.ddg == pytest.approx(-2.35)


@pytest.mark.parametrize(
    "parent,delta,expected",
    [
        ("X", -0.9, True),  # only seed is connected
        ("X", -0.6, False),  # -0.6 + 0.1 equals the seed threshold
        ("X", 0, False),
        ("X", 0.9, False),
        ("Y", -0.9, False),  # favorable vs seed but below the parent threshold
        ("P", -0.9, False),  # seed as generator still uses the parent threshold
    ],
)
def test_resampling_uses_origin_threshold_even_for_off_range_endpoints(parent, delta, expected):
    config = Config(rbfe={"min_gain_vs_parent_kcal_mol": 1.0, "min_gain_vs_seed_kcal_mol": 0.5})
    fit = network(("P", "Y", -0.1, 0.1), ("P", "A", delta, 0.1))
    row = posed("A", "CCO", parent=parent, fep_attempt_ids=("PA",))
    search = object.__new__(Search)
    search.config = config
    search._fit = lambda: fit
    assert bool(search._admissible({"A": row})) == expected
    reused = replace(row, fep_attempt_ids=(), fep_reused=True, reused_ids=("PA",))
    assert bool(search._admissible({"A": reused})) == expected
    assert not search._admissible({"A": replace(row, control_score=None)})
    search.config = Config(schema_version=1)
    if parent == "X":
        assert not search._admissible({"A": row})
