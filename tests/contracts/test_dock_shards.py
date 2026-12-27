"""Verify GPU isolation and accounting without a CUDA process."""

import json
from pathlib import Path

import pytest

from leadopt.adapters import docking


def _job(size=130, workers=7):
    keys = ["control", *(f"C{i:03d}" for i in range(size))]
    return {
        "paths": {k: f"/tmp/{k}.sdf" for k in keys},
        "mapping": {k: {0: i + 1} for i, k in enumerate(keys)},
        "reference": "/tmp/parent.sdf",
        "seed": 42,
        "cpu_workers": workers,
    }


def test_full_batch_distributes_every_id_and_only_one_control():
    job = _job()
    shards = docking._shards(job, 4)
    assert len(shards) == 4
    assert [k for shard in shards for k in shard["paths"]] == list(job["paths"])
    assert [len(s["paths"]) for s in shards] == [33, 33, 33, 32]
    assert sum(s["cpu_workers"] for s in shards) == job["cpu_workers"]
    for item in shards:
        assert item["reference"] == job["reference"] and item["seed"] == job["seed"]
        assert item["mapping"] == {k: job["mapping"][k] for k in item["paths"]}


def test_small_batch_stays_on_one_gpu_and_auto_never_invents_mappings():
    job = _job(12, workers="auto")
    job["mapping"] = None
    assert docking._shards(job, 4) == [job]
    job = _job(512, workers=2)
    job["mapping"] = None
    shards = docking._shards(job, 4)
    assert len(shards) == 2
    assert all(s["mapping"] is None and s["cpu_workers"] == 1 for s in shards)


def test_one_gpu_per_subprocess_with_private_writable_directories(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-z,GPU-y")
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "probe.py"
    script.write_text(
        "import os, pathlib, sys\n"
        "assert sys.argv[-1] == 'dock'\n"
        "pathlib.Path('mask').write_text(os.environ['CUDA_VISIBLE_DEVICES'])\n"
    )
    monkeypatch.setattr(docking, "__file__", str(script))
    for i in range(2):
        (tmp_path / f"batch-{i:06d}").mkdir()
    docking._launch_shards(2)
    assert [(tmp_path / f"batch-{i:06d}/mask").read_text() for i in range(2)] == ["GPU-z", "GPU-y"]


@pytest.mark.parametrize("mask", ["", "GPU-a", "GPU-a,GPU-a", "0,1", "GPU-a,GPU-b,GPU-c"])
def test_group_cannot_oversubscribe_or_change_uuid_mask(monkeypatch, mask):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    with pytest.raises(ValueError, match="UUID"):
        docking._launch_shards(2)


def test_failure_keeps_engine_exit_for_parent_retry_policy(monkeypatch, tmp_path):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a,GPU-b")
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "failure.py"
    script.write_text(
        "import os\nraise SystemExit(137 if os.environ['CUDA_VISIBLE_DEVICES']=='GPU-b' else 0)\n"
    )
    monkeypatch.setattr(docking, "__file__", str(script))
    for i in range(2):
        (tmp_path / f"batch-{i:06d}").mkdir()
    with pytest.raises(SystemExit) as exc:
        docking._launch_shards(2)
    assert exc.value.code == 137


def test_cache_reuses_only_a_verified_dms_per_receptor(tmp_path, monkeypatch):
    source = Path(__file__).parents[2] / ".engines" / "ankyra" / "src"
    if not source.is_dir():
        pytest.skip("Optional pinned ankyra checkout unavailable")
    monkeypatch.syspath_prepend(str(source))
    binary = tmp_path / "unidock2"
    binary.write_text('#!/bin/sh\ntest "$1" = protein_prep || exit 2\ncat "$3" > "$5"\n')
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/bin:/usr/bin")
    pdb = tmp_path / "test.pdb"
    pdb.write_text("original")
    request = {"receptor": str(pdb), "cache": str(tmp_path / "cache")}
    first = docking._receptor_dms(request)
    assert first["receptor_cached"] is False
    second = docking._receptor_dms(request)
    assert second["receptor_cached"] is True
    assert second["receptor_sha256"] == first["receptor_sha256"]
    Path(first["receptor"]).write_text("tampered")
    with pytest.raises(ValueError, match="DMS"):
        docking._receptor_dms(request)
    pdb.write_text("changed")
    changed = docking._receptor_dms(request)
    assert changed["receptor_cached"] is False
    assert changed["receptor_sha256"] != first["receptor_sha256"]


def test_multi_gpu_dispatch_reconciles_all_ids_in_order(tmp_path):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from leadopt.chemistry.poses import seed_box
    from leadopt.config import Config

    parent = Chem.AddHs(Chem.MolFromSmiles("COc1cccnc1F"))
    assert AllChem.EmbedMolecule(parent, randomSeed=12) == 0
    x, y, z = parent.GetConformer().GetPositions()[0] + [6, 0, 0]
    receptor = tmp_path / "target.pdb"
    receptor.write_text(
        f"ATOM      1  CA  ALA A   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C  \nEND\n"
    )
    children = {f"C{i}": parent for i in range(128)}

    def run(argv, *, cwd, stage, gpus):
        if stage == "docking_prepare":
            paths = {}
            for k in ["P", *children]:
                mol = Chem.Mol(parent)
                mol.SetProp("_Name", k)
                paths[k] = str(cwd / f"{k}.sdf")
                with Chem.SDWriter(paths[k]) as writer:
                    writer.write(mol)
            report = {"threshold": 6, "paths": paths, "failed": [], "receptor": "test.dms"}
            (cwd / "prepared.json").write_text(json.dumps(report))
        else:
            assert gpus == 4
            for i in reversed(range(gpus)):
                directory = cwd / f"batch-{i:06d}"
                job = json.loads((directory / "job.json").read_text())
                with Chem.SDWriter(str(directory / "poses.sdf")) as writer:
                    for k, path in job["paths"].items():
                        mol = Chem.SDMolSupplier(path, removeHs=False)[0]
                        mol.SetProp("source_sdf_file_name", path)
                        mol.SetProp("source_mol_idx", "0")
                        mol.SetProp("ud2_molecule_name", "MOL_1_unidock2_pose_0")
                        mol.SetProp("vina_binding_free_energy", str(-i - 1))
                        writer.write(mol)

    results = docking.dock_batch(
        tmp_path,
        receptor=receptor,
        parent_id="P",
        parent=parent,
        candidates=children,
        box=seed_box(parent, padding=5, min_edge=20),
        config=Config(resources={"docking_gpu_limit": 4, "cpu_workers": 8}),
        seed=42,
        cores={},
        run=run,
    )
    assert list(results) == ["P", *children]
    assert results["P"].raw_docking[0].score == -1
    assert results["C127"].raw_docking[0].score == -4


def test_parallel_cpu_prep_replays_the_same_seeded_coordinates(tmp_path, monkeypatch):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    source = Path(__file__).parents[2] / ".engines" / "ankyra" / "src"
    if not source.is_dir():
        pytest.skip("Optional pinned ankyra checkout unavailable")
    monkeypatch.syspath_prepend(str(source))
    monkeypatch.setattr(docking, "_receptor_dms", lambda _: {"receptor": "mock.dms"})
    mol = Chem.AddHs(Chem.MolFromSmiles("COc1cccnc1F"))
    assert AllChem.EmbedMolecule(mol, randomSeed=34) == 0
    outputs = []
    for n in (1, 4):
        work = tmp_path / str(n)
        work.mkdir()
        monkeypatch.chdir(work)
        monkeypatch.setenv("OMP_NUM_THREADS", str(n))
        with Chem.SDWriter("parent.sdf") as w:
            w.write(mol)
        (work / "candidates.csv").write_text(
            "ID,SMILES\n"
            + "".join(f"C{i},COc1cccnc1{'F' if i % 2 else 'Cl'}\n" for i in range(35))
            + "bad,C\n"
        )
        request = {
            "box": {"center": [0, 0, 0], "size": [24, 24, 24]},
            "seed": 42,
            "min_core_atoms": 6,
        }
        (work / "request.json").write_text(json.dumps(request))
        docking._prepare()
        report = json.loads((work / "prepared.json").read_text())
        assert list(report["paths"]) == [f"C{i}" for i in range(35)]
        assert [item["id"] for item in report["failed"]] == ["bad"]
        outputs.append([Path(p).read_bytes() for p in report["paths"].values()])
    assert outputs[0] == outputs[1]
