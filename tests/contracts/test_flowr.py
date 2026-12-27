"""The model boundary uses real SDF files, no numerical predictions for selection."""

import json
import subprocess
from pathlib import Path

import pytest
from rdkit import Chem

from leadopt.adapters import flowr
from leadopt.config import Config
from leadopt.runtime import DiagnosticError

FIXTURE = Path(__file__).parents[1] / "fixtures/tyk2/ligands.sdf"


def ligand():
    return Chem.SDMolSupplier(str(FIXTURE))[0]


def config(**options):
    return Config(generation={"provider": "flowr_root", **options})


def response():
    lock = json.loads((FIXTURE.parents[3] / "docker/dependencies.lock.json").read_text())
    return {
        "device": "cuda:0",
        "checkpoint_sha256": lock["flowr_checkpoint"]["sha256"],
        "revision": lock["repositories"]["jule-c/flowr_root"],
    }


@pytest.mark.parametrize("field", ["device", "revision", "checkpoint_sha256"])
def test_diagnosis_rejects_substitution(field):
    report = response()
    report[field] = "wrong"
    with pytest.raises(DiagnosticError):
        flowr.verify(report)


def test_local_edits_name_only_the_atoms_to_change():
    parent = ligand()
    fixed = tuple(a.GetIdx() for a in parent.GetAtoms() if a.IsInRing())
    jobs = flowr.jobs(parent, fixed, config().generation, 13, 7)
    assert sum(job["count"] for job in jobs) == 13
    for job in jobs:
        assert job["mode"] == "substructure_inpainting"
        assert job["change_atoms"] and set(job["change_atoms"]).isdisjoint(fixed)
    assert not flowr.jobs(parent, tuple(range(parent.GetNumAtoms())), config().generation, 3, 7)


@pytest.mark.parametrize("mode", ["scaffold_hopping", "scaffold_elaboration", "fragment_growing"])
def test_global_modes_are_explicit(mode):
    (job,) = flowr.jobs(ligand(), (), config(flowr_mode=mode).generation, 4, 1)
    assert job["mode"] == mode and job["count"] == 4 and job["change_atoms"] == []
    if mode == "fragment_growing":
        assert job["grow_size"] >= 1


def test_model_output_rechecks_charge_geometry_smarts_and_identity():
    seed = ligand()
    i = next(a.GetIdx() for a in seed.GetAtoms() if a.GetSymbol() == "Cl")
    fixed = tuple(a.GetIdx() for a in seed.GetAtoms() if a.IsInRing())
    child = Chem.Mol(seed)
    child.GetAtomWithIdx(i).SetAtomicNum(35)
    child = Chem.RenumberAtoms(child, list(reversed(range(child.GetNumAtoms()))))
    cfg = config()
    job = {"change_atoms": [i], "mode": "substructure_inpainting"}
    item = flowr.accept(seed, child, fixed, job, cfg, 1)
    assert item is not None and item.fixed != fixed
    assert flowr.accept(seed, seed, fixed, job, cfg, 1) is None
    cfg.structural_filters.forbidden_smarts = ["[Br]"]
    assert flowr.accept(seed, child, fixed, job, cfg, 1) is None
    cfg.structural_filters.forbidden_smarts = []
    conf = child.GetConformer()
    for j in range(child.GetNumAtoms()):
        x, y, z = conf.GetAtomPosition(j)
        conf.SetAtomPosition(j, (x + 2, y, z))
    assert flowr.accept(seed, child, fixed, job, cfg, 1) is None
    child.GetAtomWithIdx(0).SetFormalCharge(1)
    assert (
        flowr.accept(seed, child, (), {"change_atoms": [], "mode": "scaffold_hopping"}, cfg, 1)
        is None
    )


def test_hybrid_does_not_repeat_completed_gpu_samples(tmp_path):
    invocations = []

    def worker(argv, *, cwd, stage, gpus):
        assert argv[:2] == ["leadopt-flowr", "--request"] and gpus == 1
        data = json.loads(Path(argv[2]).read_text())
        n = sum(j["count"] for j in data["jobs"])
        invocations.append(n)
        Path(data["output"]).write_bytes(b"")
        return subprocess.CompletedProcess(
            argv, 0, json.dumps(dict(response(), attempts=n, written=0)), ""
        )

    seed = ligand()
    receptor = tmp_path / "target.pdb"
    receptor.write_text("END\n")
    cfg = Config(generation={"provider": "hybrid", "hybrid_flowr_fraction": 0.5})

    def sample():
        return list(
            flowr.generate(
                seed,
                config=cfg,
                run=worker,
                work=tmp_path / "model",
                receptor=receptor,
                seed=7,
                seen=set(),
                fixed=(),
                limit=6,
                max_attempts=40,
            )
        )

    first = sample()
    assert invocations == [3] and len(first) == 6
    assert min(p.attempt for p in first) > 3 and max(p.attempt for p in first) <= 40
    assert [p.smiles for p in sample()] == [p.smiles for p in first]
    assert invocations == [3]
    next((tmp_path / "model").rglob("samples.sdf")).write_text("damaged")
    with pytest.raises(ValueError, match="checkpoint"):
        sample()
