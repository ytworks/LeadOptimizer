"""Replay a shared ankyra dump through the real FastMapper CPU exporter."""

from pathlib import Path

import numpy as np
from fastmapper.fep import load_bundle
from rdkit import Chem

from leadopt.adapters.ankyra import select_poses
from leadopt.adapters.fastmapper import export_direct_bundle
from leadopt.chemistry.poses import core_rmsd, fixed_core, read_seed


def test_tyk2_export_preserves_the_passing_pose_and_its_score(tmp_path):
    sdf = Path(__file__).parents[1] / "fixtures" / "tyk2" / "ligands.sdf"
    records = Chem.SDMolSupplier(str(sdf), removeHs=False)
    prepared = {}
    for mol in (records[0], records[1]):
        key = mol.GetProp("_Name")
        prepared[key] = tmp_path / f"prepared-{key}.sdf"
        with Chem.SDWriter(str(prepared[key])) as writer:
            writer.write(mol)
    seed = read_seed(prepared["ejm_31"])

    dump = tmp_path / "shared.sdf"
    with Chem.SDWriter(str(dump)) as writer:
        # Both child poses differ from the prepared coordinates.
        for index, number, dx, score in [(1, 0, 3, -12), (0, 0, 0, -7), (1, 1, 0.1, -8.5)]:
            mol = records[index]
            conf = mol.GetConformer()
            conf.SetPositions(conf.GetPositions() + [dx, 0, 0])
            mol.SetProp("source_sdf_file_name", str(prepared[mol.GetProp("_Name")]))
            mol.SetProp("source_mol_idx", "0")
            mol.SetProp("ud2_molecule_name", f"MOL_{index}_unidock2_pose_{number}")
            mol.SetProp("vina_binding_free_energy", str(score))
            writer.write(mol)

    core = "Nc1cc(NC(=O)c2c(Cl)cccc2Cl)ccn1"
    reference = fixed_core(seed, smarts=core, indices=[])

    def validate(key, mol):
        indices = fixed_core(mol, smarts=core, indices=[])
        if core_rmsd(seed, mol, [list(zip(reference, indices, strict=True))]) > 0.5:
            return "fixed_core_rmsd"

    results = select_poses(prepared, [dump], parent_id="ejm_31", validate=validate)
    assert results["ejm_31"].pose.score == -7
    assert results["ejm_46"].reasons == ("fixed_core_rmsd",)
    child = results["ejm_46"].pose
    assert (child.parent_id, child.input_id) == ("ejm_31", "ejm_46")
    assert (child.record_index, child.pose_number, child.score) == (2, 1, -8.5)

    receptor = tmp_path / "pocket.pdb"
    receptor.write_text(
        "ATOM      1  CA  ALA A   1      -4.000  26.000 -22.000  1.00  0.00           C  \nEND\n"
    )
    destination = tmp_path / "map"
    export_direct_bundle(
        {child.parent_id: seed, child.input_id: child.mol},
        parent_id=child.parent_id,
        receptor=receptor,
        destination=destination,
    )
    manifest, mols = load_bundle(destination)
    (edge,) = manifest["edges"]
    assert [manifest["ligands"][edge[k]]["id"] for k in ("a", "b")] == ["ejm_31", "ejm_46"]
    for mol in mols.values():
        assert not any(mol.HasProp(tag) for tag in ("r_exp_dg", "exp_dg", "dG_exp"))
    np.testing.assert_array_equal(
        mols[edge["a"]].GetConformer().GetPositions(), seed.GetConformer().GetPositions()
    )
    np.testing.assert_allclose(
        mols[edge["b"]].GetConformer().GetPositions(),
        records[1].GetConformer().GetPositions() + [0.1, 0, 0],
        atol=1e-10,
        rtol=0,
    )
