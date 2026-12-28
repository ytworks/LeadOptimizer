"""CPU replay of both sides of the isolated ankyra template-docking bridge."""

import csv
import json
import os
from pathlib import Path
from subprocess import CompletedProcess

import numpy as np
import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

from leadopt.adapters import docking
from leadopt.chemistry.poses import seed_box
from leadopt.config import Config


@pytest.fixture
def inputs(tmp_path):
    parent = Chem.AddHs(Chem.MolFromSmiles("COc1cccnc1F"))
    assert AllChem.EmbedMolecule(parent, randomSeed=12) == 0
    child = Chem.Mol(parent)
    child.GetAtomWithIdx(8).SetAtomicNum(17)
    xyz = Chem.RemoveHs(parent).GetConformer().GetPositions()
    x, y, z = xyz[xyz[:, 0].argmin()] - [6, 0, 0]
    receptor = tmp_path / "receptor.pdb"
    receptor.write_text(
        f"ATOM      1  CA  ALA A   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C  \nEND\n"
    )
    # The reference SDF starts with H. Input cores are always in heavy order.
    parent = Chem.RenumberAtoms(
        parent, [parent.GetNumAtoms() - 1, *range(parent.GetNumAtoms() - 1)]
    )
    return {
        "work": tmp_path,
        "receptor": receptor,
        "parent_id": "P",
        "parent": parent,
        "candidates": {"C": child},
        "box": seed_box(parent, padding=6, min_edge=24),
        "config": Config(),
        "seed": 42,
        "cores": {},
    }


def replay(inputs, jobs):
    def run(argv, *, cwd, stage, gpus):
        assert argv[:2] == ["ankyra-python", "-I"]
        if stage == "docking_prepare":
            assert gpus == 0 and argv[-1] == "prepare"
            paths = {}
            with (cwd / "candidates.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            assert [row["ID"] for row in rows] == ["P", *inputs["candidates"]]
            for key, mol in {"P": inputs["parent"], **inputs["candidates"]}.items():
                if key == "D":
                    continue
                path = cwd / f"actual-{key}.sdf"
                paths[key] = str(path)
                reverse = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
                reverse.SetProp("_Name", key)
                with Chem.SDWriter(str(path)) as writer:
                    writer.write(reverse)
            dropped = (
                [{"id": "D", "reason": "small_common_core"}] if "D" in inputs["candidates"] else []
            )
            report = {"threshold": 6, "paths": paths, "failed": dropped, "receptor": "protein.dms"}
            (cwd / "prepared.json").write_text(json.dumps(report))
        else:
            assert (stage, gpus, argv[-1]) == ("docking", 1, "dock")
            job = json.loads((cwd / "job.json").read_text())
            jobs.append(job)
            with Chem.SDWriter(str(cwd / "poses.sdf")) as writer:
                for number, (key, path) in enumerate(job["paths"].items()):
                    prepared = Chem.SDMolSupplier(path, removeHs=False)[0]
                    shifts = [0] if key == "P" else [20, -6, 1.5, 0.1]
                    for idx, dx in enumerate(shifts):
                        pose = Chem.Mol(prepared)
                        conf = pose.GetConformer()
                        conf.SetPositions(conf.GetPositions() + [dx, 0, 0])
                        pose.SetProp("source_sdf_file_name", path)
                        pose.SetProp("source_mol_idx", "0")
                        pose.SetProp("ud2_molecule_name", f"MOL_{number}_unidock2_pose_{idx}")
                        pose.SetProp("vina_binding_free_energy", str(-11 + idx))
                        writer.write(pose)
        return CompletedProcess(argv, 0, "", "")

    return run


def test_auto_keeps_displaced_score_out_and_reports_every_id(inputs):
    inputs["candidates"]["D"] = Chem.MolFromSmiles("CCN")
    jobs = []
    results = docking.dock_batch(**inputs, run=replay(inputs, jobs))
    assert [list(j["paths"]) for j in jobs] == [["P", "C"]]
    assert all(j["mapping"] is None for j in jobs)
    assert results["P"].pose.score == -11
    assert results["D"].reasons == ("small_common_core",)
    assert results["C"].reasons == ("outside_box", "receptor_clash", "parent_core_rmsd")
    assert [(r.pose_number, r.score, r.rejection) for r in results["C"].raw_docking] == [
        (0, -11, "outside_box"),
        (1, -10, "receptor_clash"),
        (2, -9, "parent_core_rmsd"),
        (3, -8, None),
    ]
    child = results["C"].pose
    assert (child.input_id, child.parent_id, child.pose_number, child.score) == ("C", "P", 3, -8)
    np.testing.assert_allclose(
        Chem.RemoveHs(child.mol).GetConformer().GetPositions(),
        Chem.RemoveHs(inputs["candidates"]["C"]).GetConformer().GetPositions() + [0.1, 0, 0],
        atol=0.0001,
    )


def test_explicit_reference_to_prepared_mapping_and_seed_relative_rmsd(inputs):
    core = tuple(range(2, 8))
    inputs["cores"] = {"P": core, "C": core}
    seed = Chem.Mol(inputs["parent"])
    conf = seed.GetConformer()
    conf.SetPositions(conf.GetPositions() - [0.45, 0, 0])
    jobs = []
    results = docking.dock_batch(**inputs, seed_pose=seed, seed_core=core, run=replay(inputs, jobs))
    assert results["P"].pose is not None
    assert results["C"].pose is None
    assert results["C"].reasons[-1] == "fixed_core_rmsd"
    size = inputs["candidates"]["C"].GetNumAtoms()
    assert jobs[0]["mapping"]["C"] == {str(i + 1): size - 1 - i for i in core}


def test_no_explicit_to_auto_fallback(inputs):
    inputs["cores"] = {"P": (2, 3, 4)}
    with pytest.raises(ValueError, match="Missing explicit core"):
        docking.dock_batch(**inputs, run=pytest.fail)


def test_modified_fixed_atom_never_reaches_gpu(inputs):
    core = tuple(range(2, 9))  # Includes the fluorine replaced by chlorine.
    inputs["cores"] = {"P": core, "C": core}
    jobs = []
    results = docking.dock_batch(**inputs, run=replay(inputs, jobs))
    assert results["C"].reasons == ("fixed_core_mismatch",)
    assert [list(job["paths"]) for job in jobs] == [["P"]]


def test_changed_prepared_title_rejects_only_that_input(inputs):
    jobs = []
    replay_run = replay(inputs, jobs)

    def run(argv, *, cwd, stage, gpus):
        completed = replay_run(argv, cwd=cwd, stage=stage, gpus=gpus)
        if stage == "docking_prepare":
            path = cwd / "actual-C.sdf"
            path.write_text("P\n" + path.read_text().split("\n", 1)[1])
        return completed

    results = docking.dock_batch(**inputs, run=run)
    assert results["C"].reasons == ("prepared_id_mismatch",)
    assert results["P"].pose is not None
    assert [list(job["paths"]) for job in jobs] == [["P"]]


def test_pinned_ankyra_prepares_and_serializes_real_order(inputs, monkeypatch):
    source = Path(__file__).parents[2] / ".engines" / "ankyra" / "src"
    if not source.is_dir():
        pytest.skip("Optional pinned ankyra checkout unavailable")
    monkeypatch.syspath_prepend(str(source))
    binary = inputs["work"] / "unidock2"
    binary.write_text('#!/bin/sh\ntest "$1" = protein_prep && echo simulated > "$5"\n')
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", f"{binary.parent}:{os.environ['PATH']}")
    inputs["config"] = Config(resources={"cpu_workers": 4})
    inputs["cores"] = {"P": tuple(range(2, 8)), "C": tuple(range(2, 8))}

    def launch(executable, args):
        assert executable == str(binary) and args[1:3] == ["docking", "-cf"]
        config = yaml.safe_load(Path(args[3]).read_text())
        prep = config["Preprocessing"]
        assert prep["template_docking"] is True and prep["compute_center"] is False
        assert config["Hardware"]["gpu_device_id"] == 0
        assert config["Hardware"]["n_cpu"] == 4
        assert config["Advanced"]["seed"] == 42
        ref = Chem.SDMolSupplier(prep["reference_sdf_file_name"], removeHs=False)[0]
        paths = Path(config["Required"]["ligand_batch"]).read_text().splitlines()
        assert len(paths) == 2
        for path, mapping in zip(paths, prep["core_atom_mapping_dict_list"], strict=True):
            query = Chem.SDMolSupplier(path, removeHs=False)[0]
            assert len(mapping) == 6
            for i, j in mapping.items():
                assert (
                    ref.GetAtomWithIdx(int(i)).GetAtomicNum()
                    == query.GetAtomWithIdx(j).GetAtomicNum()
                )
        raise StopIteration

    def run(argv, *, cwd, stage, gpus):
        with monkeypatch.context() as patch:
            patch.chdir(cwd)
            if stage == "docking_prepare":
                docking._prepare()
            else:
                patch.setattr(os, "execv", launch)
                docking._launch()

    with pytest.raises(StopIteration):
        docking.dock_batch(**inputs, run=run)


def test_full_batch_includes_control_in_same_gpu_call(inputs):
    inputs["config"] = Config(docking={"max_candidates_per_parent": 1})
    jobs = []
    docking.dock_batch(**inputs, run=replay(inputs, jobs))
    assert [list(j["paths"]) for j in jobs] == [["P", "C"]]


def test_unreserved_batch_split_is_rejected(inputs):
    inputs["config"] = Config(docking={"max_candidates_per_parent": 1})
    inputs["candidates"]["D"] = Chem.MolFromSmiles("CCN")
    with pytest.raises(ValueError, match="batch"):
        docking.dock_batch(**inputs, run=pytest.fail)


def test_fixed_ring_allows_replacing_an_external_hydrogen(inputs):
    # The fixed heavy graph (including the pyridyl nitrogen) stays unchanged.
    core = tuple(range(2, 8))
    inputs["cores"] = {"P": core, "C": core}
    child = Chem.Mol(inputs["parent"])
    hydrogen = next(
        a for a in Chem.RemoveHs(child).GetAtoms() if a.GetIsAromatic() and a.GetTotalNumHs()
    )
    heavy = [a for a in child.GetAtoms() if a.GetAtomicNum() > 1][hydrogen.GetIdx()]
    cap = next(a for a in heavy.GetNeighbors() if a.GetAtomicNum() == 1)
    cap.SetAtomicNum(9)
    Chem.SanitizeMol(child)
    inputs["candidates"]["C"] = child
    jobs = []
    results = docking.dock_batch(**inputs, run=replay(inputs, jobs))
    assert "C" in jobs[0]["mapping"]
    assert results["C"].pose is not None


def test_partial_fixed_stereo_survives_renumbering_but_not_inversion():
    parent = Chem.MolFromSmiles("CC[C@H](O)CCF")
    child = Chem.MolFromSmiles("O[C@@H](CC)CCF")
    expected = docking._signature(parent, (0, 1, 2))
    assert Chem.MolToSmiles(child) == Chem.MolToSmiles(parent)
    assert docking._signature(child, (3, 2, 1)) == expected
    child.GetAtomWithIdx(1).InvertChirality()
    assert docking._signature(child, (3, 2, 1)) != expected
