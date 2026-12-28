from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from leadopt.chemistry.poses import core_rmsd, fixed_core, read_seed, seed_box

TYK2 = Path(__file__).parents[1] / "fixtures" / "tyk2" / "ligands.sdf"


def write(path, mol):
    with Chem.SDWriter(str(path)) as writer:
        writer.write(mol)
    return path


@pytest.fixture
def seed(tmp_path):
    first = Chem.SDMolSupplier(str(TYK2), removeHs=False)[0]
    first.SetProp("exp_dg", "-1")
    first.SetProp("dG_exp", "-2")
    return read_seed(write(tmp_path / "seed.sdf", first))


def test_single_seed_retains_coordinates_and_title_without_experimental_tags(seed):
    original = Chem.SDMolSupplier(str(TYK2), removeHs=False)[0]
    assert original.HasProp("r_exp_dg")
    assert seed.GetProp("_Name") == "ejm_31"
    assert not list(seed.GetPropNames())
    np.testing.assert_array_equal(
        seed.GetConformer().GetPositions(), original.GetConformer().GetPositions()
    )


def test_multi_record_file_is_not_a_seed():
    with pytest.raises(ValueError, match="exactly one"):
        read_seed(TYK2)


@pytest.mark.parametrize(
    ("smiles", "reason"),
    [
        ("CC[NH3+]", "neutral"),
        ("CCO.C", "single ligand"),
        ("CCI", "element"),
        ("[2H]CCO", "hydrogen"),
    ],
)
def test_unsupported_seeds_fail_before_docking(tmp_path, smiles, reason):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    with pytest.raises(ValueError, match=reason):
        read_seed(write(tmp_path / "bad.sdf", mol))


def test_2d_seed_is_rejected(tmp_path):
    mol = Chem.MolFromSmiles("CCO")
    AllChem.Compute2DCoords(mol)
    with pytest.raises(ValueError, match="3D"):
        read_seed(write(tmp_path / "flat.sdf", mol))


def test_box_is_fixed_from_seed_heavy_atoms_and_rejects_one_outlier(seed):
    box = seed_box(seed, padding=5, min_edge=20)
    assert box.center == pytest.approx((-4.01705, 25.99030, -30.42795))
    assert box.size == (20, 20, 20)
    seed.GetConformer().SetAtomPosition(21, (100, 100, 100))  # H
    assert seed_box(seed, padding=5, min_edge=20) == box
    assert box.contains(seed)
    seed.GetConformer().SetAtomPosition(0, (100, 100, 100))
    assert not box.contains(seed)


def test_box_padding_applies_per_side_and_axis(seed):
    assert seed_box(seed, padding=1, min_edge=9).size == pytest.approx((9, 11.68, 9))
    assert seed_box(seed, padding=0, min_edge=1).contains(seed)


def test_fixed_core_uses_heavy_order_even_with_interspersed_hydrogen(seed):
    indices = list(range(seed.GetNumAtoms()))
    indices.insert(0, indices.pop(21))
    mol = Chem.RenumberAtoms(seed, indices)
    assert fixed_core(mol, smarts=None, indices=[]) == ()
    assert fixed_core(mol, smarts=None, indices=[0, 1]) == (0, 1)
    assert fixed_core(mol, smarts="[CH3]C=O", indices=[]) == (19, 17, 18)


@pytest.mark.parametrize(
    ("smarts", "indices", "reason"),
    [
        ("Cl", [1], "either"),
        ("[", [], "valid"),
        ("Cl.Cl", [], "connected"),
        ("Cl", [], "exactly one"),
        ("Br", [], "exactly one"),
        (None, [-1], "Invalid"),
        (None, [21], "Invalid"),
        (None, [0, 0], "Duplicate"),
        (None, [0, 2], "connected"),
    ],
)
def test_bad_fixed_core_rejected(seed, smarts, indices, reason):
    with pytest.raises(ValueError, match=reason):
        fixed_core(seed, smarts=smarts, indices=indices)


def test_symmetry_minimum_does_not_fit_away_translation():
    mol = Chem.AddHs(Chem.MolFromSmiles("CCC"))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    other = Chem.RenumberAtoms(Chem.RemoveHs(mol), [2, 1, 0])
    conf = other.GetConformer()
    conf.SetPositions(conf.GetPositions() + [0.3, 0.4, 0])
    identity = [(0, 0), (1, 1), (2, 2)]
    reverse = [(0, 2), (1, 1), (2, 0)]
    assert core_rmsd(mol, other, [identity]) > 0.5
    assert core_rmsd(mol, other, [identity, reverse]) == pytest.approx(0.5)


@pytest.mark.parametrize("mappings", [[], [[]], [[(0, 0), (1, 0)]], [[(0, 0)], [(0, 1)]]])
def test_empty_or_inconsistent_mappings_cannot_pass(seed, mappings):
    with pytest.raises(ValueError):
        core_rmsd(seed, seed, mappings)
