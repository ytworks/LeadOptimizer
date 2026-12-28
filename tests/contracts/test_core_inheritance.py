"""An explicit seed ring must survive two successive heavy-atom renumberings."""

import pytest
from fastmapper.fep import load_bundle
from rdkit import Chem
from test_docking import inputs as inputs  # noqa: PLC0414
from test_docking import replay

from leadopt.adapters import docking
from leadopt.adapters.fastmapper import export_direct_bundle
from leadopt.chemistry.generate import generate
from leadopt.chemistry.poses import core_rmsd, fixed_core
from leadopt.config import Config


@pytest.mark.parametrize("smarts,indices", [("c1cccnc1", []), (None, [7, 6, 5, 4, 3, 2])])
def test_two_sidechain_cuts_keep_seed_ring_through_docking_and_fastmapper(inputs, smarts, indices):
    seed = inputs["parent"]  # COc1cccnc1F, with the first H before the heavy atoms.
    seed_core = fixed = fixed_core(seed, smarts=smarts, indices=indices)
    config = Config(
        generation={
            "fixed_core_smarts": smarts,
            "fixed_seed_heavy_atom_indices": indices,
            "min_parent_tanimoto": 0.0,
        }
    )
    root = inputs["work"]
    for generation, child_smiles in enumerate(("Oc1cccnc1F", "Fc1ccccn1"), 1):
        parent = inputs["parent"]
        proposals = generate(
            parent, config=config, fixed=fixed, seed=42, seen=set(), limit=8, max_attempts=30
        )
        child = next(item for item in proposals if item.smiles == child_smiles)
        assert child.fixed == tuple(i - generation for i in seed_core)
        # Remove atom 0 from the reference pose, then replay the prepared SDF
        # in reverse order with 0.1 Å additional drift for the accepted pose.
        conf = Chem.Conformer(child.mol.GetNumAtoms())
        conf.SetPositions(Chem.RemoveHs(parent).GetConformer().GetPositions()[1:].copy())
        child.mol.AddConformer(conf)
        proposed = Chem.AddHs(child.mol, addCoords=True)
        folder = root / str(generation)
        inputs.update(
            work=folder,
            config=config,
            candidates={"C": proposed},
            seed_pose=seed,
            seed_core=seed_core,
            cores={"P": fixed, "C": child.fixed},
        )
        results = docking.dock_batch(**inputs, run=replay(inputs, []))
        assert results["C"].pose is not None
        export_direct_bundle(
            {"P": parent, "C": results["C"].pose.mol},
            parent_id="P",
            receptor=inputs["receptor"],
            destination=folder / "map",
        )
        manifest, mols = load_bundle(folder / "map")
        inputs["parent"] = mols[manifest["edges"][0]["b"]]
        fixed = child.fixed
        mapping = list(zip(seed_core, fixed, strict=True))
        assert core_rmsd(seed, inputs["parent"], [mapping]) == pytest.approx(
            0.1 * generation, abs=1e-4
        )


def test_equivalent_ring_order_keeps_coordinates_in_the_seed_frame(inputs):
    from rdkit.Chem import AllChem

    parent = Chem.AddHs(Chem.MolFromSmiles("COc1ccccc1"))
    assert AllChem.EmbedMolecule(parent, randomSeed=12) == 0
    child = Chem.Mol(parent)
    child.GetAtomWithIdx(1).SetAtomicNum(16)
    # A phenyl ring traversed in the other direction has the same graph.
    # The other order swaps the two equivalent ortho and meta carbon pairs.
    conf = child.GetConformer()
    xyz = conf.GetPositions()
    symmetry = next(
        match for match in child.GetSubstructMatches(child, uniquify=False) if match[3] == 7
    )
    conf.SetPositions(xyz[list(symmetry)])
    core = tuple(range(2, 8))
    inputs.update(
        parent=parent,
        candidates={"C": child},
        cores={"P": core, "C": core},
        seed_pose=parent,
        seed_core=core,
    )
    inputs["receptor"].write_text(
        "ATOM      1  CA  ALA A   1      -9.000   0.000   0.000  1.00  0.00           C  \nEND\n"
    )
    results = docking.dock_batch(**inputs, run=replay(inputs, []))
    assert results["P"].pose is not None
    assert results["C"].pose is not None
    assert core_rmsd(
        parent, results["C"].pose.mol, [list(zip(core, core, strict=True))]
    ) == pytest.approx(0.1, abs=1e-4)
