"""Run the actual worker boundary against simulated Boltz-2 CLI output."""

import json
import sys
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from leadopt.adapters import boltz_worker as worker


@pytest.fixture
def batch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a,GPU-c")
    monkeypatch.setattr(worker, "_same_molecule", lambda smiles: True)
    template = tmp_path / "template.pdb"
    template.touch()
    msa = tmp_path / "0.a3m"
    msa.write_text(">query\nAR\n>hit\nAC\n")
    return {
        "template": str(template),
        "proteins": [{"id": "A", "sequence": "AR", "msa": str(msa)}],
        "jobs": [
            {"id": f"p{i}", "smiles": smiles} for i, smiles in enumerate(["CCO", "CCN", "CCF"])
        ],
        "gpus": 2,
        "threads": 4,
        "seed": 120,
    }


def _write(work, name, *, record_id=None, value=-1.5, damage=None):
    root = work / "boltz_results_inputs"
    data = root / "processed/records"
    data.mkdir(parents=True, exist_ok=True)
    info = json.loads((work / "inputs" / f"{name}.yaml").read_text())
    proteins = info["templates"][0]["chain_id"]
    record = {
        "id": record_id or name,
        "affinity": {"chain_id": len(proteins)},
        "chains": [
            *({"chain_name": k, "msa_id": f"{name}_0"} for k in proteins),
            {"chain_name": "L", "msa_id": -1},
        ],
        "templates": [
            {"name": "template", "query_chain": k, "template_chain": k + "1"} for k in proteins
        ],
    }
    if damage is not None:
        damage(record)
    (data / f"{name}.json").write_text(json.dumps(record))
    directory = root / "predictions" / name
    directory.mkdir(parents=True)
    (directory / f"confidence_{name}_model_0.json").write_text(
        '{"confidence_score": 0.70, "ligand_iptm": 0.45}'
    )
    (directory / f"affinity_{name}.json").write_text(
        json.dumps({"affinity_pred_value": value, "affinity_probability_binary": 0.80})
    )


def test_worker_shards_verified_ligands_and_shares_local_protein_inputs(batch, monkeypatch):
    seen = {}

    def run(command, *, env, cwd, **kwargs):
        assert command[:2] == ["boltz", "predict"] and "--use_msa_server" not in command
        inputs = sorted(Path(command[2]).glob("*.yaml"))
        seen[env["CUDA_VISIBLE_DEVICES"]] = [path.stem for path in inputs]
        for path in inputs:
            info = json.loads(path.read_text())
            assert info["sequences"][0]["protein"] == batch["proteins"][0]
            assert info["templates"] == [
                {"pdb": batch["template"], "chain_id": ["A"], "template_id": ["A1"]}
            ]
            assert info["properties"] == [{"affinity": {"binder": "L"}}]
            if path.stem != "p1":
                _write(cwd, path.stem)
        return CompletedProcess(command, 0, stdout="")

    monkeypatch.setattr(worker.subprocess, "run", run)
    worker.predict(batch)
    assert seen == {"GPU-a": ["p0", "p2"], "GPU-c": ["p1"]}
    # p1 skipped by upstream.
    assert sorted(p.stem for p in Path("results").iterdir()) == ["p0", "p2"]
    assert json.loads(Path("results/p2.json").read_text()) == {
        "id": "p2",
        "smiles": "CCF",
        "affinity_pred_value": -1.5,
        "affinity_probability_binary": 0.8,
        "ligand_iptm": 0.45,
        "confidence_score": 0.70,
    }
    with pytest.raises(ValueError, match="Stale"):
        worker.predict(batch)


@pytest.mark.parametrize("error", [RuntimeError, OSError, KeyError])
def test_only_confirmed_standardization_changes_are_published_as_rejections(
    batch, monkeypatch, error
):
    batch["jobs"].append({"id": "p3", "smiles": "CCC"})

    def same_molecule(smiles):
        if smiles == "CCN":
            raise error("Standardization unavailable")
        return {"CCO": False, "CCF": None, "CCC": True}[smiles]

    def run(command, *, cwd, **kwargs):
        assert [p.stem for p in Path(command[2]).glob("*.yaml")] == ["p3"]
        _write(cwd, "p3")
        return CompletedProcess(command, 0, stdout="")

    monkeypatch.setattr(worker, "_same_molecule", same_molecule)
    monkeypatch.setattr(worker.subprocess, "run", run)
    worker.predict(batch)
    assert sorted(p.name for p in Path("results").iterdir()) == ["p0.json", "p3.json"]
    assert json.loads(Path("results/p0.json").read_text()) == {
        "id": "p0",
        "smiles": "CCO",
        "rejected": "standardization_changed",
    }
    assert json.loads(Path("results/p3.json").read_text())["affinity_pred_value"] == -1.5


@pytest.mark.parametrize("override", [{"record_id": "other"}, {"value": float("nan")}])
def test_mismatched_or_invalid_predictions_cannot_escape_worker(batch, monkeypatch, override):
    def run(command, *, cwd, **kwargs):
        for path in Path(command[2]).glob("*.yaml"):
            _write(cwd, path.stem, **override)
        return CompletedProcess(command, 0, stdout="")

    monkeypatch.setattr(worker.subprocess, "run", run)
    worker.predict(batch)
    assert not list(Path("results").iterdir())


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(lambda r: r["chains"][1].pop("msa_id"), id="missing-msa"),
        pytest.param(lambda r: r["chains"][1].update(msa_id=-1), id="dummy-msa"),
        pytest.param(lambda r: r["chains"].pop(1), id="missing-protein"),
        pytest.param(lambda r: r["templates"].clear(), id="no-templates"),
        pytest.param(lambda r: r["templates"].pop(), id="missing-template-chain"),
    ],
)
def test_require_msa_and_template_for_each_protein_but_allow_shared_msa(batch, monkeypatch, damage):
    batch["proteins"].append(dict(batch["proteins"][0], id="B"))

    def run(command, *, cwd, **kwargs):
        for path in Path(command[2]).glob("*.yaml"):
            _write(cwd, path.stem, damage=damage if path.stem == "p0" else None)
        return CompletedProcess(command, 0, stdout="")

    monkeypatch.setattr(worker.subprocess, "run", run)
    worker.predict(batch)
    assert sorted(p.stem for p in Path("results").iterdir()) == ["p1", "p2"]


def test_upstream_dummy_alignment_warning_invalidates_the_batch(batch, monkeypatch):
    def run(command, *, cwd, **kwargs):
        for path in Path(command[2]).glob("*.yaml"):
            _write(cwd, path.stem)
        return CompletedProcess(
            command, 0, stdout="Warning: MSA does not match input sequence, creating dummy."
        )

    monkeypatch.setattr(worker.subprocess, "run", run)
    with pytest.raises(ValueError, match="dummy MSA"):
        worker.predict(batch)
    assert not list(Path("results").iterdir())


def test_dummy_msa_on_stderr_invalidates_only_the_affected_device_batch(batch, monkeypatch):
    real_run = worker.subprocess.run

    def run(command, *, env, cwd, **kwargs):
        for path in Path(command[2]).glob("*.yaml"):
            _write(cwd, path.stem)
        if env["CUDA_VISIBLE_DEVICES"] == "GPU-c":
            return CompletedProcess(command, 0, stdout="")
        warning = "Warning: MSA does not match input sequence, creating dummy."
        return real_run(
            [sys.executable, "-c", f"import sys; print({warning!r}, file=sys.stderr)"],
            cwd=cwd,
            env=env,
            **kwargs,
        )

    monkeypatch.setattr(worker.subprocess, "run", run)
    with pytest.raises(ValueError, match="dummy MSA"):
        worker.predict(batch)
    assert [p.stem for p in Path("results").iterdir()] == ["p1"]


@pytest.mark.parametrize("name", ["p1", "../outside"])
def test_duplicate_or_unsafe_candidate_id_prevents_prediction(batch, name):
    batch["jobs"][0]["id"] = name
    with pytest.raises(ValueError, match="job ID"):
        worker.predict(batch)
    assert not Path("results").exists()


def test_cache_preparation_checks_digests_before_extracting_archive(tmp_path):
    for filename in worker.ASSETS:
        (tmp_path / filename).write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        worker.verify_assets(tmp_path, prepare=True)
    assert not (tmp_path / "mols").exists()
