"""CPU replay of one-molecule ankyra inputs and shared Uni-Dock2 output."""

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from leadopt.adapters.ankyra import select_poses


def molecule(name, smiles="CCO"):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    mol.SetProp("_Name", name)
    return mol


def write(path, *mols):
    with Chem.SDWriter(str(path)) as writer:
        for mol in mols:
            writer.write(mol)
    return path


def record(mol, path, number=0, score=-6.0):
    mol = Chem.Mol(mol)
    mol.SetProp("source_sdf_file_name", str(path))
    mol.SetProp("source_mol_idx", "0")
    mol.SetProp("ud2_molecule_name", f"MOL_0_unidock2_pose_{number}")
    mol.SetProp("vina_binding_free_energy", str(score))
    return mol


def replay(tmp_path, prepared, *mols):
    dump = write(tmp_path / "dump.sdf", *mols)
    return select_poses(prepared, [dump], parent_id="P", validate=lambda key, mol: None)


def test_shared_dump_keeps_score_and_coordinates_of_the_same_passing_record(tmp_path):
    a, b, c = (molecule(name) for name in ("A", "B", "C"))
    inputs = {
        mol.GetProp("_Name"): write(tmp_path / f"prepared-{i}.sdf", mol)
        for i, mol in enumerate([a, b, c])
    }
    clash = record(a, inputs["A"], 0, -10)
    clash.GetConformer().SetAtomPosition(0, (12, 9, 1))
    other = record(b, inputs["B"], 0, -8)
    other.SetProp("ud2_molecule_name", "MOL_1_unidock2_pose_0")
    good = record(a, inputs["A"], 1, -7)
    dump = write(tmp_path / "batch.sdf", clash, other, good, record(a, inputs["A"], 2, -4))

    def validate(key, mol):
        if mol.GetConformer().GetAtomPosition(0).x > 10:
            return "clash"
        mol.GetConformer().SetAtomPosition(0, (99, 0, 0))

    results = select_poses(inputs, [dump, dump], parent_id="P", validate=validate)
    assert set(results) == {"A", "B", "C"}
    pose = results["A"].pose
    assert (pose.input_id, pose.parent_id, pose.score, pose.pose_number) == (
        "A",
        "P",
        -7,
        1,
    )
    assert (pose.dump_path, pose.record_index) == (dump, 2)
    assert (pose.source_path, pose.source_mol_idx) == (inputs["A"], 0)
    assert pose.mol.GetConformer().GetPositions() == pytest.approx(
        a.GetConformer().GetPositions(), abs=1e-4
    )
    assert results["A"].reasons == ("clash",)
    assert results["B"].pose.score == -8
    assert results["C"].pose is None
    assert results["C"].reasons == ("missing_pose",)


@pytest.mark.parametrize(
    ("tag", "value", "reason"),
    [
        ("source_mol_idx", None, "invalid_source_index"),
        ("source_mol_idx", "1", "invalid_source_index"),
        ("source_sdf_file_name", "a.sdf", "unknown_source"),
        ("ud2_molecule_name", "MOL_0", "invalid_pose_name"),
        ("_Name", "collision", "id_mismatch"),
        ("vina_binding_free_energy", "nan", "invalid_score"),
        ("vina_binding_free_energy", "-inf", "invalid_score"),
        ("vina_binding_free_energy", None, "invalid_score"),
    ],
)
def test_invalid_join_or_score_is_never_selected(tmp_path, tag, value, reason):
    mol = molecule("A")
    path = write(tmp_path / "a.sdf", mol)
    pose = record(mol, path)
    if value is None:
        pose.ClearProp(tag)
    else:
        pose.SetProp(tag, value)
    result = replay(tmp_path, {"A": path}, pose)["A"]
    assert result.pose is None
    assert result.reasons == (reason,)


@pytest.mark.parametrize(
    ("before", "after"),
    [("CN", "C[NH3+]"), ("C[C@](F)(Cl)Br", "C[C@@](F)(Cl)Br"), ("CCO", "COC")],
)
def test_changed_identity_rejected(tmp_path, before, after):
    path = write(tmp_path / "a.sdf", molecule("A", before))
    result = replay(tmp_path, {"A": path}, record(molecule("A", after), path))["A"]
    assert result.pose is None
    assert result.reasons == ("structure_mismatch",)


def test_symmetric_reordered_atoms_and_ordinary_hydrogen_removal(tmp_path):
    mol = molecule("A", "Cc1ccc(C)cc1")
    path = write(tmp_path / "a.sdf", mol)
    heavy = Chem.RemoveHs(mol)
    reversed_mol = Chem.RenumberAtoms(heavy, list(reversed(range(heavy.GetNumAtoms()))))
    reversed_mol.SetProp("_Name", "A")
    result = replay(tmp_path, {"A": path}, record(reversed_mol, path))["A"]
    assert result.pose.mol.GetNumAtoms() == heavy.GetNumAtoms()


def test_duplicate_pose_key_invalidates_both_records(tmp_path):
    mol = molecule("A")
    path = write(tmp_path / "a.sdf", mol)
    result = replay(tmp_path, {"A": path}, record(mol, path), record(mol, path, 0, -9))["A"]
    assert result.pose is None
    assert result.reasons == ("duplicate_pose",)


def test_prepared_input_collision_fails_before_selection(tmp_path):
    path = write(tmp_path / "a.sdf", molecule("A"))
    with pytest.raises(ValueError, match="collide"):
        select_poses({"A": path, "B": path}, [], parent_id="P", validate=lambda key, mol: None)
