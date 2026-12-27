"""TYK2 reference descriptors and leadopt's two independent constraint sets."""

from pathlib import Path

import pytest
from rdkit import Chem

from leadopt.chemistry.properties import calculate_properties, evaluate_properties

SDF = Path(__file__).parents[1] / "fixtures" / "tyk2" / "ligands.sdf"

# Reference settings for this fixture. These bounds never enter the calculator.
RULES = {
    name: {"final": final, "target": target, "scale": scale, "weight": weight}
    for name, final, target, scale, weight in (
        ("mw", (180, 450), (250, 400), 50, 1),
        ("clogp", (0, 4.5), (1, 3.5), 1, 1.5),
        ("tpsa", (30, 120), (45, 95), 20, 1),
        ("hbd", (0, 3), (0, 2), 1, 0.5),
        ("hba", (0, 9), (0, 7), 2, 0.5),
        ("rotatable_bonds", (0, 8), (0, 6), 2, 1),
        ("rings", (1, 5), (2, 4), 1, 0.5),
        ("aromatic_rings", (0, 3), (0, 2), 1, 0.5),
        ("fraction_csp3", (0.15, 1), (0.25, 1), 0.15, 0.5),
        ("qed", (0.45, 1), (0.65, 1), 0.15, 0.5),
        ("formal_charge", (0, 0), (0, 0), 1, 1),
        ("heavy_atoms", (12, 34), (17, 30), 5, 0.5),
        ("stereocenters", (0, 4), (0, 2), 1, 0.5),
    )
}


def _records():
    for raw in Chem.SDMolSupplier(str(SDF), removeHs=False):
        assert raw is not None and raw.GetConformer().Is3D()
        name = raw.GetProp("_Name")
        # Use only the molecule block. cuFEP otherwise reads the experimental r_exp_dg.
        mol = Chem.MolFromMolBlock(Chem.MolToMolBlock(raw), removeHs=False)
        assert not mol.HasProp("r_exp_dg")
        yield name, mol


def test_all_thirteen_properties_for_seed_and_injected_proposals():
    seed, *proposals = _records()
    assert seed[0] == "ejm_31"
    assert [name for name, _ in proposals] == ["ejm_46", "ejm_49"]
    expected = {
        "ejm_31": (324.167, 3.5991, 71.09, 2, 3, 3, 2, 2, 1 / 14, 0.9060581021, 0, 21, 0),
        "ejm_46": (350.205, 3.9892, 71.09, 2, 3, 4, 3, 2, 0.1875, 0.8759291832, 0, 23, 0),
        "ejm_49": (386.238, 4.8930, 71.09, 2, 3, 4, 3, 3, 0, 0.6706041916, 0, 26, 0),
    }
    violations = {
        "ejm_31": ("fraction_csp3",),
        "ejm_46": (),
        "ejm_49": ("clogp", "fraction_csp3"),
    }
    for name, mol in [seed, *proposals]:
        original = Chem.MolToMolBlock(mol)
        values = calculate_properties(mol)
        assert values == pytest.approx(dict(zip(RULES, expected[name], strict=True)), abs=1e-8)
        assert Chem.MolToMolBlock(mol) == original
        result = evaluate_properties(values, RULES)
        assert result.final.violations == violations[name]
        assert result.final.passed == (name == "ejm_46")
        assert not result.target.passed


def test_scoring_preserves_a_charged_state():
    assert calculate_properties(Chem.MolFromSmiles("C[NH3+]"))["formal_charge"] == 1


def test_raw_values_and_inclusive_bounds():
    _, seed = next(_records())
    values = calculate_properties(seed)
    bound = values["clogp"]
    rule = {"final": (None, bound), "target": (bound, None), "scale": 1, "weight": 1}
    result = evaluate_properties(values, {"clogp": rule})
    assert result.final.passed and result.target.passed
    rule["final"] = (None, 3.599)
    result = evaluate_properties(values, {"clogp": rule})
    assert not result.final.passed
    assert result.final.total == pytest.approx(0.0001)


def test_weighted_scores_do_not_cancel_violations():
    result = evaluate_properties(
        {"mw": 400, "clogp": 5}, {"mw": RULES["mw"], "clogp": RULES["clogp"]}
    )
    assert result.final.penalties == {"mw": 0, "clogp": 0.5}
    assert result.final.total == pytest.approx(0.3)
    assert result.target.total == pytest.approx(0.9)
    assert result.final.violations == ("clogp",)


@pytest.mark.parametrize("values", [{}, {"mw": None}, {"mw": float("nan")}, {"mw": float("inf")}])
def test_missing_and_nonfinite_values_are_failures(values):
    result = evaluate_properties(values, {"mw": RULES["mw"]})
    for score in (result.final, result.target):
        assert score.total is None
        assert not score.passed


def test_no_enabled_rules_has_zero_penalty():
    result = evaluate_properties({}, {})
    assert result.final.passed and result.target.passed
    assert result.final.total == result.target.total == 0
