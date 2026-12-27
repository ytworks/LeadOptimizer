"""Fixed core stereochemistry, docking symmetry and Uni-Dock2 preflight."""

import json
from types import SimpleNamespace

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from test_docking import inputs as inputs  # noqa: PLC0414
from test_run import _invoke
from test_run import example as example  # noqa: PLC0414

from leadopt import search
from leadopt.adapters import docking, flowr
from leadopt.chemistry.generate import generate
from leadopt.chemistry.poses import core_rmsd, fixed_core
from leadopt.config import Config


@pytest.mark.parametrize("invert", [False, True])
def test_inpainting_replaces_first_neighbor_without_inverting_retained_center(invert):
    parent = Chem.AddHs(Chem.MolFromSmiles("Cl[C@](N)(O)C"))
    assert AllChem.EmbedMolecule(parent, randomSeed=42) == 0
    parent = Chem.RemoveHs(parent)
    child = Chem.Mol(parent)
    child.GetAtomWithIdx(0).SetAtomicNum(9)
    if invert:
        child.GetAtomWithIdx(1).InvertChirality()
    child = Chem.RenumberAtoms(child, [4, 3, 2, 1, 0])
    cfg = Config(generation={"provider": "flowr_root", "min_parent_tanimoto": 0.0})
    job = {"mode": "substructure_inpainting", "change_atoms": [0]}
    rejected = []
    proposal = flowr.accept(parent, child, (), job, cfg, 1, lambda *row: rejected.append(row[3]))
    assert (proposal is None) == invert
    assert rejected == (["retained_core"] if invert else [])


def test_growing_methyl_past_ethyl_keeps_partial_tetrahedral_core():
    parent = Chem.MolFromSmiles("N[C@](O)(C)CC")
    cfg = Config(generation={"min_parent_tanimoto": 0.0})
    products = generate(
        parent, config=cfg, fixed=(0, 1, 2), seed=3, seen=set(), limit=200, max_attempts=500
    )
    expected = Chem.MolToSmiles(Chem.MolFromSmiles("N[C@](O)(CCC)CC"))
    assert any(item.smiles == expected for item in products)


@pytest.mark.parametrize(
    "parent,core,child,indices,inverted",
    [
        ("N[C@](O)(C)CC", (0, 1, 2), "N[C@](O)(CCC)CC", (0, 1, 2), "N[C@@](O)(CCC)CC"),
        ("C/C=C/O", (0, 1, 2, 3), "C/C(F)=C/O", (0, 1, 3, 4), "C/C(F)=C\\O"),
        ("C/C=C/O", (0, 1, 2, 3), "O/C=C(/C)F", (3, 2, 1, 0), "O/C=C(\\C)F"),
    ],
)
def test_changed_priority_compares_corresponding_stereo_ligands(
    parent, core, child, indices, inverted
):
    expected = docking._signature(Chem.MolFromSmiles(parent), core)
    for smiles, retained in [(child, True), (inverted, False)]:
        mol = Chem.MolFromSmiles(smiles)
        order = list(reversed(range(mol.GetNumAtoms())))
        actual = docking._signature(
            Chem.RenumberAtoms(mol, order), tuple(order.index(i) for i in indices)
        )
        assert (expected == actual) == retained


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "smiles,attachment,opposite", [("O=C(Nc1ccccn1)C1CC1", 3, 7), ("Cc1ccccn1", 1, 5)]
)
def test_bridge_preserves_pyridine_attachment_site(example, reverse, smiles, attachment, opposite):
    seed = Chem.SDMolSupplier(str(example.sdf), removeHs=False)[0]
    fixed = fixed_core(seed, smarts="c1cccnc1", indices=[])
    parent = search.Parent("seed", seed, fixed, "")
    intermediate = Chem.MolFromSmiles(smiles)
    order = list(range(intermediate.GetNumAtoms()))
    if reverse:
        order.reverse()
    chosen = {}

    def dock(parent, name, control, mols, cores):
        chosen.update(zip(parent.core, cores[name], strict=True))
        return {control: {}}

    controller = object.__new__(search.Search)
    controller.config = Config()
    controller.db = search.State(example.out.parent / "bridge.sqlite", controller.config)
    controller.budget = SimpleNamespace(reserve_extra=lambda *a, **k: True)
    controller._dock = dock
    controller._bridge(parent, "I", Chem.RenumberAtoms(intermediate, order))
    assert chosen[14] == order.index(attachment)
    assert chosen[6] == order.index(opposite)


def test_ambiguous_bridge_does_not_reserve_docking(example):
    seed = Chem.SDMolSupplier(str(example.sdf), removeHs=False)[0]
    fixed = fixed_core(seed, smarts="c1cccnc1", indices=[])
    parent = search.Parent("seed", seed, fixed, "")
    controller = object.__new__(search.Search)
    controller.config = Config()
    controller.budget = SimpleNamespace(reserve_extra=pytest.fail)
    # Both carbons meta to N originally bore hydrogen. There is no evidence
    # for choosing which one now bears methyl and the orders are inequivalent.
    assert controller._bridge(parent, "I", Chem.MolFromSmiles("Cc1cccnc1")) is None


@pytest.mark.parametrize("mode", ["ring", "full", "auto"])
@pytest.mark.parametrize("intact", [True, False])
def test_distant_cf3_permutations_do_not_hide_ring_reversal(inputs, mode, intact):
    # 864 full-graph permutations, only two distinct orders of the phenol ring.
    parent = Chem.AddHs(Chem.MolFromSmiles("Oc1ccc(Cc2cc(C(F)(F)F)c(C(F)(F)F)c(C(F)(F)F)c2)cc1"))
    assert AllChem.EmbedMolecule(parent, randomSeed=42) == 0
    core = tuple(range(parent.GetNumHeavyAtoms())) if mode == "full" else (1, 2, 3, 4, 24, 25)
    inputs.update(
        parent=parent,
        candidates={},
        cores={"P": core} if mode != "auto" else {},
        config=Config(
            docking={"max_parent_core_rmsd_A": 0.05}, generation={"max_fixed_core_rmsd_A": 0.05}
        ),
    )
    inputs["receptor"].write_text(
        "ATOM      1  CA  ALA A   1      -9.000   0.000   0.000  1.00  0.00           C  \nEND\n"
    )

    def run(argv, *, cwd, stage, gpus):
        if stage == "docking_prepare":
            report = {
                "threshold": 6,
                "paths": {"P": str(cwd / "parent.sdf")},
                "failed": [],
                "receptor": "protein.dms",
            }
            (cwd / "prepared.json").write_text(json.dumps(report))
            return
        path = json.loads((cwd / "job.json").read_text())["paths"]["P"]
        pose = Chem.SDMolSupplier(path, removeHs=False)[0]
        conf = pose.GetConformer()
        xyz = conf.GetPositions()
        xyz[[2, 25]] = xyz[[25, 2]]
        if intact:
            xyz[[3, 24]] = xyz[[24, 3]]
        conf.SetPositions(xyz)
        pose.SetProp("source_sdf_file_name", path)
        pose.SetProp("source_mol_idx", "0")
        pose.SetProp("ud2_molecule_name", "MOL_0_unidock2_pose_0")
        pose.SetProp("vina_binding_free_energy", "-7.0")
        with Chem.SDWriter(str(cwd / "poses.sdf")) as writer:
            writer.write(pose)

    result = docking.dock_batch(**inputs, run=run)["P"]
    if not intact:
        assert result.pose is None
        assert result.reasons == (("parent_core_rmsd",) if mode == "auto" else ("fixed_core_rmsd",))
        return
    assert result.pose is not None, result.reasons
    if mode != "auto":
        assert core_rmsd(parent, result.pose.mol, [list(zip(core, core, strict=True))]) < 1e-4


@pytest.mark.parametrize(
    "setting", ["fixed_core_smarts: cnc", "fixed_seed_heavy_atom_indices: [6, 13, 14]"]
)
@pytest.mark.parametrize("dry", [True, False])
def test_partial_aromatic_core_is_rejected_before_execution(example, capsys, setting, dry):
    example.config.write_text("generation:\n  " + setting + "\n")
    result = _invoke([*example.argv, "--dry-run"] if dry else example.argv, capsys, expected=2)
    assert result["status"] == "invalid_input"
    assert "Uni-Dock2" in result["error"]
    assert not (example.out / "preview.csv").exists()
    assert not example.calls


@pytest.mark.parametrize(
    "setting,indices",
    [
        ("fixed_core_smarts: c1cccnc1", [5, 3, 15, 14, 13, 6]),
        ("fixed_seed_heavy_atom_indices: [0, 4]", [0, 4]),
    ],
)
def test_sanitizable_aromatic_core_still_previews(example, capsys, setting, indices):
    example.config.write_text("generation:\n  proposals_per_parent: 1\n  " + setting + "\n")
    result = _invoke([*example.argv, "--dry-run"], capsys)
    assert result["input_check"]["fixed_core"] == indices
