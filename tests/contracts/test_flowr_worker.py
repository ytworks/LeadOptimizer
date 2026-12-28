"""Offline tests for the isolated model protocol. No Torch import or checkpoint needed."""

import hashlib
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from leadopt.adapters import flowr_worker as worker


@pytest.fixture
def model(tmp_path):
    ckpt = tmp_path / "test.ckpt"
    ckpt.write_bytes(b"known artifact")
    metadata = {
        "repositories": {"jule-c/flowr_root": "test"},
        "flowr_checkpoint": {
            "file": ckpt.name,
            "sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        },
    }
    (tmp_path / "REVISION").write_text("test\n")
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps(metadata))
    return ckpt, lock


@pytest.mark.parametrize("file", ["test.ckpt", "REVISION"])
def test_untrusted_source_or_weight_is_rejected_before_model_import(tmp_path, model, file):
    ckpt, lock = model
    assert worker.verify_install(tmp_path, lock)[0] == ckpt
    (tmp_path / file).write_text("unexpected")
    with pytest.raises(ValueError, match="mismatch"):
        worker.verify_install(tmp_path, lock)


def test_build_revisions_match_the_runtime_lock():
    directory = Path(__file__).resolve().parents[2] / "docker"
    build = (directory / "flowr/build.sh").read_text()
    lock = json.loads((directory / "dependencies.lock.json").read_text())
    assert lock["repositories"]["jule-c/flowr_root"] in build
    assert all(value in build for value in lock["flowr_checkpoint"].values())


def test_local_mode_changes_the_selected_indices_including_zero():
    job = {"mode": "substructure_inpainting", "change_atoms": [0, 3], "count": 2}
    assert worker._flags(job, 5) == ["--substructure_inpainting", "--substructure", "0", "3"]


@pytest.mark.parametrize("atoms", [[], [1, 1], [0, 1, 2], [-1], [3], [True], "0 1"])
def test_invalid_change_mask_never_reaches_model(atoms):
    with pytest.raises(ValueError):
        worker._flags({"mode": "substructure_inpainting", "change_atoms": atoms, "count": 1}, 3)


@pytest.mark.parametrize("name", ["scaffold_hopping", "scaffold_elaboration", "fragment_growing"])
def test_global_mode_flags_cannot_discard_explicit_change_atoms(name):
    opts = {"grow_size": 2} if name == "fragment_growing" else {}
    job = dict(mode=name, count=5, **opts)
    assert worker._flags(job, 4) == ["--" + name] + (["--grow_size", "2"] if opts else [])
    with pytest.raises(ValueError, match="change_atoms"):
        worker._flags(dict(job, change_atoms=[2]), 4)


@pytest.mark.parametrize("available,count", [(False, 0), (True, 2)])
def test_cuda_fallback_and_oversubscription_rejected(available, count):
    cuda = SimpleNamespace(is_available=lambda: available, device_count=lambda: count)
    with pytest.raises(RuntimeError, match="one visible"):
        worker._device(SimpleNamespace(cuda=cuda))


def test_attempts_and_original_ids_survive_failed_decodes(tmp_path):
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    mol.SetProp("pic50", "9")
    output = tmp_path / "out.sdf"
    jobs = [
        {"mode": "fragment_growing", "count": 2},
        {"mode": "scaffold_elaboration", "count": 1},
    ]

    def samples(index, job):
        return [None, mol] if index == 0 else [mol]

    assert worker._write(output, jobs, samples) == {"attempts": 3, "written": 2}
    rows = list(Chem.SDMolSupplier(str(output)))
    assert [(m.GetProp("job_index"), m.GetProp("sample_index")) for m in rows] == [
        ("0", "1"),
        ("1", "0"),
    ]
    assert [m.GetProp("mode") for m in rows] == [job["mode"] for job in jobs]
    assert all(not m.HasProp("pic50") for m in rows)
    with pytest.raises(FileExistsError):
        worker._write(output, jobs, samples)


@pytest.mark.parametrize("draws", [0, 2])
def test_incomplete_or_oversized_sample_never_publishes_partial_sdf(tmp_path, draws):
    output = tmp_path / "samples.sdf"
    with pytest.raises(RuntimeError):
        worker._write(output, [{"count": 1}], lambda idx, job: [None] * draws)
    assert not output.exists()


def test_all_failed_decodes_are_valid_empty_result(tmp_path):
    output = tmp_path / "samples.sdf"
    assert worker._write(output, [{"count": 1}], lambda *_: [None]) == {
        "attempts": 1,
        "written": 0,
    }
    assert output.read_bytes() == b""


@pytest.mark.skipif(
    os.environ.get("LEADOPT_TEST_FLOWR") != "1",
    reason="Opt in inside the offline FLOWR image with exactly one visible GPU",
)
def test_pinned_model_in_all_four_modes(tmp_path):
    from leadopt.adapters.flowr import verify

    source = Path(os.environ["LEADOPT_CUFEP_SOURCE"])
    lock = json.loads(worker.LOCK.read_text())
    for name in ("protein.pdb", "ligands.sdf"):
        relative = f"examples/rbfe_tyk2/{name}"
        assert (
            hashlib.sha256((source / relative).read_bytes()).hexdigest() == lock["sha256"][relative]
        )
    data = source / "examples/rbfe_tyk2"
    block, end, _ = (data / "ligands.sdf").read_bytes().partition(b"\nM  END\n")
    assert end and block.startswith(b"ejm_31\n")
    seed = tmp_path / "seed.sdf"
    seed.write_bytes(block + end + b"$$$$\n")
    target = tmp_path / "generated.sdf"
    jobs = [
        {"mode": "substructure_inpainting", "change_atoms": [0, 1], "count": 1},
        {"mode": "fragment_growing", "grow_size": 1, "count": 1},
        {"mode": "scaffold_hopping", "count": 1},
        {"mode": "scaffold_elaboration", "count": 1},
    ]
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "seed": 42,
                "protein": str(data / "protein.pdb"),
                "ligand": str(seed),
                "jobs": jobs,
                "output": str(target),
            }
        )
    )

    def invoke(*args):
        result = subprocess.run(
            ["leadopt-flowr", *args],
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            text=True,
            cwd=tmp_path,
        )
        report = json.loads(result.stdout)
        verify(report)
        return report

    invoke("--check")
    report = invoke("--request", str(request))
    assert report["attempts"] == len(jobs)
    assert 0 < report["written"] <= report["attempts"]
    seen = set()
    with Chem.SDMolSupplier(str(target)) as rows:
        for mol in rows:
            assert mol is not None and mol.GetConformer().Is3D()
            key = int(mol.GetProp("job_index"))
            assert 0 <= key < len(jobs) and key not in seen
            assert mol.GetProp("mode") == jobs[key]["mode"]
            assert mol.GetProp("sample_index") == "0"
            seen.add(key)
    assert len(seen) == report["written"]


def test_nonfinite_sample_cannot_poison_a_batch_or_renumber_hits(tmp_path):
    good = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(good, randomSeed=42)
    bad = Chem.Mol(good)
    bad.GetConformer().SetAtomPosition(0, (float("nan"), 0, 0))
    output = tmp_path / "samples.sdf"
    jobs = [{"mode": "fragment_growing", "count": 2}]
    result = worker._write(output, jobs, lambda *_: [bad, good])
    assert result == {"attempts": 2, "written": 1}
    (survivor,) = Chem.SDMolSupplier(str(output))
    assert survivor.GetProp("sample_index") == "1"
