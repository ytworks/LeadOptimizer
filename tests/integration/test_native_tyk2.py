"""Opt-in native preparation of one TYK2 edge. Never launch RBFE production."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def _verified_source() -> Path:
    checkout = os.environ.get("LEADOPT_CUFEP_SOURCE")
    if not checkout:
        pytest.fail("Set LEADOPT_CUFEP_SOURCE to the pinned cuFEP git checkout")
    root = Path(checkout).resolve(strict=True)
    lock = json.loads((Path(__file__).parents[2] / "docker/dependencies.lock.json").read_text())
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    assert revision == lock["repositories"]["ytworks/cuFEP"], "Wrong cuFEP revision"
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "src/cufep"], cwd=root, text=True
    )
    assert not changes, f"Modified cuFEP sources: {changes}"
    for name in ("protein.pdb", "ligands.sdf"):
        relative = f"examples/rbfe_tyk2/{name}"
        digest = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        assert digest == lock["sha256"][relative], f"Unexpected TYK2 input: {relative}"
    return root


def _prepare(bundle: Path, source: Path) -> None:
    command = shutil.which("fastmapper-fep")
    assert command, "Install the pinned FastMapper CLI in the cuFEP environment"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(source / "src"), env.get("PYTHONPATH")]))
    env["FASTMAPPER_CUFEP_PYTHON"] = sys.executable
    result = subprocess.run(
        [
            command,
            "prepare",
            "--input",
            str(bundle),
            "--engine",
            "cufep",
            "--platform",
            "cuda",
            "--preflight",
            "all",
            "--smoke-test",
            "representative",
        ],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        report = bundle / "cufep/report.json"
        detail = report.read_text() if report.is_file() else "No cuFEP report"
        pytest.fail(
            f"TYK2 ejm_31 -> ejm_46 preparation exited {result.returncode}\n"
            f"{result.stdout}\n{result.stderr}\n{detail}"
        )


@pytest.mark.skipif(
    os.environ.get("LEADOPT_TEST_NATIVE_TYK2") != "1",
    reason="Set LEADOPT_TEST_NATIVE_TYK2=1 in the CUDA-enabled FastMapper/cuFEP environment",
)
def test_native_tyk2_preparation(tmp_path, monkeypatch):
    source = _verified_source()
    monkeypatch.syspath_prepend(str(source / "src"))
    assert os.environ.get("RDK_USE_LEGACY_STEREO_PERCEPTION") == "1", (
        "Start pytest with RDK_USE_LEGACY_STEREO_PERCEPTION=1"
    )
    from cufep.backends.cupotential import CuPotentialBackend
    from cufep.prep import protein
    from cufep.rbfe.config import load_rbfe_config
    from cufep.rbfe.prep import prepared_edge
    from cufep.rbfe.run import edges_of, experiment_of, ligands_of
    from cufep.scheduler import visible_gpus
    from rdkit import Chem

    from leadopt.adapters import cufep, fastmapper

    assert Path(protein.__file__).resolve() == source / "src/cufep/prep/protein.py"
    assert Chem.GetUseLegacyStereoPerception(), "RDKit was initialized without legacy stereo"
    assert visible_gpus(), "cuFEP cannot see a CUDA device"
    available, reason = CuPotentialBackend.available()
    assert available, reason

    data = source / "examples/rbfe_tyk2"
    receptor = tmp_path / "receptor.pdb"
    prepared = protein.prepare_protein(data / "protein.pdb")
    caps = [r.name for r in prepared.topology.residues() if r.name in ("ACE", "NME")]
    assert caps == ["ACE", "NME"], "TYK2 UNK caps were not recognized"
    assert not prepared.report.caps_added and not prepared.report.chain_breaks
    assert prepared.topology.getNumAtoms() == 4670
    prepared.write_pdb(receptor)

    parent, child = "ejm_31", "ejm_46"
    records = list(Chem.SDMolSupplier(str(data / "ligands.sdf"), removeHs=False))
    assert all(m is not None for m in records), "Failed to parse the TYK2 ligand SDF"
    assert [m.GetProp("_Name") for m in records] == [parent, child, "ejm_49"]
    bundle = tmp_path / "map"
    manifest = fastmapper.export_direct_bundle(
        {parent: records[0], child: records[1]},
        parent_id=parent,
        receptor=receptor,
        destination=bundle,
    )
    _prepare(bundle, source)
    config = cufep.validate_preparation(bundle, reserved={(parent, child)})

    # Exercise the native production loader, including its prepared-state fingerprint.
    cfg = load_rbfe_config(config)
    assert (cfg.backend.name, cfg.backend.platform) == ("cupotential", "CUDA")
    assert cfg.mapping.allow_partial_fused_rings is False
    ligands = ligands_of(cfg)
    assert not experiment_of(cfg, ligands), "Experimental data leaked from the TYK2 fixture"
    (edge,) = manifest["edges"]
    a, b = edge["a"], edge["b"]
    assert edges_of(cfg, ligands)[0] == [(a, b)]
    assert [lig.name for lig in ligands] == [a, b]
    directory = config.parent / cfg.output.dir / "edges" / f"{a}~{b}"
    assert prepared_edge(cfg, *ligands, directory, cfg.solvation.box_shape) is not None, (
        "cuFEP would rebuild the validated edge at run time"
    )
