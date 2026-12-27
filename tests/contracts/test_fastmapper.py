"""Real CPU contract with the pinned FastMapper, including its FEP loader."""

import json
from pathlib import Path

import numpy as np
import pytest
from fastmapper import atoms
from fastmapper.fep import load_bundle
from rdkit import Chem
from rdkit.Chem import AllChem

from leadopt.adapters.fastmapper import export_direct_bundle


@pytest.fixture
def inputs(tmp_path):
    receptor = tmp_path / "protein.pdb"
    receptor.write_text(
        "ATOM      1  CA  ALA A   1      11.000  23.000  -2.000  1.00  0.00           C  \nEND\n"
    )
    parent = Chem.AddHs(Chem.MolFromSmiles("Fc1ccccc1"))
    assert AllChem.EmbedMolecule(parent, randomSeed=12) == 0
    conf = parent.GetConformer()
    conf.SetPositions(conf.GetPositions() + [11, 23, -8])
    parent.SetProp("r_exp_dg", "-9.54")
    child = Chem.Mol(parent)
    child.GetAtomWithIdx(0).SetAtomicNum(17)
    # Hydrogens first, unrelated atom order and a detectable pose offset.
    child = Chem.RenumberAtoms(child, list(reversed(range(child.GetNumAtoms()))))
    conf = child.GetConformer()
    conf.SetPositions(conf.GetPositions() + [0.1, 0, 0])
    return {"C": child, "P": parent}, {
        "parent_id": "P",
        "receptor": receptor,
        "destination": tmp_path / "map",
    }


def test_native_bundle_keeps_selected_coordinates_and_requested_pairs(inputs):
    poses, kwargs = inputs
    second = Chem.Mol(poses["P"])
    second.GetAtomWithIdx(0).SetAtomicNum(35)
    poses["B"] = second
    manifest = export_direct_bundle(poses, **kwargs)
    data, restored = load_bundle(kwargs["destination"])
    assert data == manifest
    assert data["budget"] == 2 and data["alternatives"] == []
    ids = {label: lig["id"] for label, lig in data["ligands"].items()}
    assert [(ids[e["a"]], ids[e["b"]]) for e in data["edges"]] == [
        ("P", "B"),
        ("P", "C"),
    ]
    report = json.loads((kwargs["destination"] / "report.json").read_text())
    indices = {m["id"]: m["input_atom_indices"] for m in report["ligands"]}
    for label, mol in restored.items():
        source = poses[ids[label]]
        assert atoms.indexed_identity(mol) == atoms.indexed_identity(atoms.explicit(source))
        np.testing.assert_allclose(
            mol.GetConformer().GetPositions(),
            source.GetConformer().GetPositions()[indices[ids[label]]],
            atol=0.000051,
            rtol=0,
        )
        assert not mol.HasProp("r_exp_dg")
    assert poses["P"].HasProp("r_exp_dg")
    with pytest.raises(FileExistsError):
        export_direct_bundle(poses, **kwargs)


def test_tyk2_all_atom_input_ids_survive_atom_reordering(tmp_path):
    path = Path(__file__).parents[1] / "fixtures" / "tyk2" / "ligands.sdf"
    poses = {mol.GetProp("_Name"): mol for mol in Chem.SDMolSupplier(str(path), removeHs=False)}
    # Synthetic contact in the TYK2 frame for the CPU mapping contract only.
    pdb = tmp_path / "pocket.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1      -4.000  26.000 -22.000  1.00  0.00           C  \nEND\n"
    )
    export_direct_bundle(poses, parent_id="ejm_31", receptor=pdb, destination=tmp_path / "map")
    data, mols = load_bundle(tmp_path / "map")
    assert {m["id"] for m in data["ligands"].values()} == {"ejm_31", "ejm_46", "ejm_49"}
    for key, mol in mols.items():
        original = poses[data["ligands"][key]["id"]]
        assert not mol.HasProp("r_exp_dg")
        np.testing.assert_array_equal(
            mol.GetConformer().GetPositions(),
            atoms.explicit(original).GetConformer().GetPositions(),
        )


def test_receptor_changes_are_rejected_before_publication(inputs):
    poses, kwargs = inputs
    pdb = kwargs["receptor"]
    pdb.write_text(
        pdb.read_text().replace(
            "END\n",
            "HETATM    2  O   HOH A   2      16.000  23.000  -2.000  1.00  0.00           O  \nEND\n",
        )
    )
    with pytest.raises(ValueError, match="prepared receptor"):
        export_direct_bundle(poses, **kwargs)
    assert not kwargs["destination"].exists()


def test_poor_pose_cannot_be_rescued_by_embedded_conformer(inputs):
    poses, kwargs = inputs
    conf = poses["C"].GetConformer()
    conf.SetPositions(conf.GetPositions() + [10, 0, 0])
    with pytest.raises(ValueError, match="poor_3d_overlap"):
        export_direct_bundle(poses, **kwargs)
    assert not kwargs["destination"].exists()


def test_identical_graphs_cannot_be_two_endpoints(inputs):
    poses, kwargs = inputs
    poses["C"] = Chem.RemoveHs(poses["P"])
    with pytest.raises(ValueError, match="Duplicate"):
        export_direct_bundle(poses, **kwargs)


def test_nonzero_charge_even_if_both_endpoints_share_it(inputs):
    poses, kwargs = inputs
    for name, smiles in [("C", "C[NH2+]c1ccccc1"), ("P", "[NH3+]c1ccccc1")]:
        poses[name] = Chem.AddHs(Chem.MolFromSmiles(smiles))
        assert AllChem.EmbedMolecule(poses[name], randomSeed=12) == 0
    with pytest.raises(ValueError, match="neutral"):
        export_direct_bundle(poses, **kwargs)


def test_reject_invalid_coordinates_before_mapping(inputs):
    poses, kwargs = inputs
    conf = poses["C"].GetConformer()
    conf.SetAtomPosition(0, (np.nan, 0, 0))
    with pytest.raises(ValueError, match="invalid coordinates"):
        export_direct_bundle(poses, **kwargs)
