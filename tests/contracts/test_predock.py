"""Hard pre-docking decisions should not depend on a batch's other proposals."""

import pytest
from rdkit import Chem

from leadopt.chemistry.properties import calculate_properties
from leadopt.chemistry.screening import screen
from leadopt.config import Config, PredockFilter


@pytest.mark.parametrize(
    "smiles,rule",
    [
        ("C1CCCCCCC1", "max_ring_size"),
        ("[NH3+]CC(=O)[O-]", "charged"),
        ("C1=CC1", "unstable_rings"),
        ("C1=CCC1", "unstable_rings"),
        ("CC(C)(C)O", "quaternary"),
        ("CC=NC", "imine"),
        ("C1C2=CCC1CC2", "bredt_rule"),
        ("C[S+](C)C", "sulfur_cation"),
        ("C1C2CC3CC1CC(C2)C3", "max_bridgeheads"),
        ("FS(F)(F)F", "unstable_sulfur"),
    ],
)
def test_individual_checks_and_disable_switch(smiles, rule):
    mol = Chem.MolFromSmiles(smiles)
    found = screen(mol, PredockFilter())
    assert rule in found
    assert not screen(mol, PredockFilter(enabled=False))
    override = None if rule.startswith("max_") else False
    assert screen(mol, PredockFilter(**{rule: override})) == tuple(r for r in found if r != rule)


@pytest.mark.parametrize(
    "smiles",
    [
        "C1CCCCCC1",
        "C1C2CCC1CC2",
        "c1ccc2ccccc2c1",
        "C1CC1",
        "C1CCC1",
        "CC(=O)N",
        "Cc1cccnc1",
        "C(F)(F)F",
        "CS",
        "CSC",
        "C[S+]([O-])C",
        "CS(=O)C",
        "CS(=O)(=O)C",
        "CC(=S)C",
        "CS(F)(F)(F)(F)F",
        "c1ccsc1",
    ],
)
def test_accepted_examples_preserve_hydrogens_and_structure(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    before = mol.ToBinary()
    assert screen(mol, PredockFilter()) == ()
    assert mol.ToBinary() == before


@pytest.mark.parametrize(
    "smiles",
    [
        "CCBr",
        "CCCl",
        "CC=N",
        "C1NCO1",
        "C1CS1",
        "C=CC=C",
        "NN",
        "CCC#S",
        "C=C=C",
        "c1ccccc1C=C",
        "O=C1CC1",
        "NC1CC1",
        "C1C2CC12",
        "COOC",
        "NCO",
        "c1nnncc1",
        "c1nncnc1",
        "c1cc[nH]c1OC",
        "CC[O]N",
        "O=N(=O)C",
    ],
)
def test_structural_alert_families(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    assert "unstable_structure" in screen(mol, PredockFilter())
    assert "unstable_structure" not in screen(mol, PredockFilter(unstable_structure=False))


def test_alerts_overlap_and_charges_are_local():
    assert screen(Chem.MolFromSmiles("CC=N"), PredockFilter()) == ("imine", "unstable_structure")
    assert not screen(
        Chem.MolFromSmiles("CC=N"), PredockFilter(imine=False, unstable_structure=False)
    )
    assert "charged" not in screen(Chem.MolFromSmiles("C[N+](=O)[O-]"), PredockFilter())


def test_optional_pains_and_unrounded_minima():
    m = Chem.MolFromSmiles("Oc1ccccc1O")
    mw = calculate_properties(m)["mw"]
    assert not screen(m, PredockFilter(minimums={"mw": mw}))
    assert screen(m, PredockFilter(exclude_pains=True, minimums={"mw": mw + 1e-7})) == (
        "pains",
        "min_mw",
    )


@pytest.mark.parametrize(
    "data",
    [
        {"charged": 1},
        {"max_ring_size": 2},
        {"max_bridgeheads": -1},
        {"minimums": {"qed": float("nan")}},
        {"minimums": {"unknown": 0}},
        {"implicit": True},
    ],
)
def test_strict_config(data):
    with pytest.raises(ValueError):
        Config(predock_filter=data)


def test_sulfur_balance_is_checked_at_every_site_independent_of_numbering():
    mol = Chem.MolFromSmiles("C[S+](C)CC[S+]([O-])C")
    for sample in (mol, Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))):
        assert screen(sample, PredockFilter()) == ("sulfur_cation",)
        assert screen(sample, PredockFilter(sulfur_cation=False)) == ()
    assert screen(Chem.MolFromSmiles("C[S+]([O-])CC[S+]([O-])C"), PredockFilter()) == ()


@pytest.mark.parametrize("smiles", ["CNC(=O)NC", "COC(=O)NC", "c1cccnc1NC(=O)NC", "CS(=O)(=O)N"])
def test_carbonyl_linkers_and_sulfonamides_are_not_saturated_alerts(smiles):
    assert screen(Chem.MolFromSmiles(smiles), PredockFilter()) == ()


@pytest.mark.parametrize("smiles", ["CNCNC", "COCNC"])
def test_saturated_aminal_alerts_are_preserved(smiles):
    assert "unstable_structure" in screen(Chem.MolFromSmiles(smiles), PredockFilter())
