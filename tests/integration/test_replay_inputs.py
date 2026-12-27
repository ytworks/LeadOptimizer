"""CPU-only checks for reading completed runs without starting an engine."""

from pathlib import Path

import pytest
import test_replay as replay
from rdkit import Chem

from leadopt.adapters import native
from leadopt.adapters.results import QCReport
from leadopt.chemistry.generate import RULESET_VERSION
from leadopt.config import Config
from leadopt.generation_csv import GenerationRecord
from leadopt.network import Observation
from leadopt.search import Search
from leadopt.selection import Candidate
from leadopt.state import digest, key, write_json

LIGANDS = Path(__file__).parents[1] / "fixtures/tyk2/ligands.sdf"


def _recording(source, *, legacy=False, **generation):
    inputs = source / "inputs"
    inputs.mkdir(parents=True)
    config = Config(
        search={"max_generations": 1, "max_resamples_without_promotion": 0},
        generation={"proposals_per_generation": 12, "proposals_per_parent": 12, **generation},
        rbfe={"reserved_repair_edges_per_generation": 0, "max_new_endpoints_per_generation": 1},
        budget={"max_rbfe_edges_per_generation": 1},
    )
    settings = config.model_dump(mode="json")
    if legacy:
        del settings["predock_filter"]
        for name in ("flowr_mode", "flowr_batch_size", "hybrid_flowr_fraction"):
            del settings["generation"][name]
    write_json(inputs / "constraints.yaml", settings)
    (inputs / "seed.sdf").write_bytes(LIGANDS.read_bytes().split(b"$$$$")[0] + b"$$$$\n")
    (inputs / "target.pdb").write_text("END\n")
    (source / "receptor.pdb").write_text("END\n")
    versions = {"rules": "rdkit-local/1" if legacy else RULESET_VERSION}
    request = {
        "inputs": {p.name: digest(p) for p in inputs.iterdir()},
        "versions": key(versions),
        "settings": key(settings),
        "dry_run": False,
    }
    write_json(source / "inputs.json", {"request": request})
    write_json(source / "versions.json", versions)
    write_json(source / "resolved.json", settings)
    work = source / "networks/g0001-first-000-seed"
    work.mkdir(parents=True)
    write_json(work / "launch.json", {"protocol": "v"})
    return work


@pytest.mark.parametrize("name", ["target.pdb", "seed.sdf", "constraints.yaml"])
def test_replay_rejects_changed_input_bytes_before_generation(tmp_path, monkeypatch, name):
    source = tmp_path / "recorded"
    _recording(source)
    path = source / "inputs" / name
    # Keep all three files readable and chemically equivalent.
    data = path.read_bytes()
    path.write_bytes(data.replace(b"ejm_31", b"renamed", 1) if name == "seed.sdf" else data + b"\n")
    monkeypatch.setattr(Search, "_generate", lambda *args: pytest.fail("unchecked inputs"))
    with pytest.raises(ValueError, match=name):
        replay._inspect(source, tmp_path)


def test_replay_rejects_changed_settings_signature_before_generation(tmp_path, monkeypatch):
    source = tmp_path / "recorded"
    _recording(source)
    saved = replay._read(source / "inputs.json")
    saved["request"]["settings"] = key({})
    write_json(source / "inputs.json", saved)
    monkeypatch.setattr(Search, "_generate", lambda *args: pytest.fail("unchecked settings"))
    with pytest.raises(ValueError, match="settings"):
        replay._inspect(source, tmp_path)


@pytest.mark.parametrize(
    "generation",
    [
        {"fixed_core_smarts": "c1cccnc1"},
        {"fixed_seed_heavy_atom_indices": [5, 3, 15, 14, 13, 6]},
    ],
)
def test_replay_restores_fixed_seed_and_candidate_cores(tmp_path, monkeypatch, generation):
    source = tmp_path / "recorded"
    _recording(source, **generation)

    class ReachedDocking(Exception):
        pass

    def inspect_batch(self, parent, batch, control, candidates, cores):
        assert parent.core == (5, 3, 15, 14, 13, 6)
        assert len(candidates) == 12
        assert all(len(cores[name]) == 6 for name in candidates)
        raise ReachedDocking

    monkeypatch.setattr(Search, "_dock", inspect_batch)
    with pytest.raises(ReachedDocking):
        replay._inspect(source, tmp_path)


@pytest.mark.parametrize("legacy", [True, False])
def test_replay_keeps_mapper_rejections_distinct_from_unfunded_poses(tmp_path, monkeypatch, legacy):
    source = tmp_path / "recorded"
    work = _recording(source, legacy=legacy)
    seed, endpoint, rejected = Chem.SDMolSupplier(str(LIGANDS), removeHs=False)
    candidates = {"A": rejected, "B": endpoint, "C": Chem.MolFromSmiles("CCO")}

    def generate(self, n, parents, resample, records):
        assert self.seed.core == ()
        for name, mol in candidates.items():
            candidate = Candidate(name, name, "seed", n, name, mol)
            records[name] = GenerationRecord(
                candidate, name, "batch", -7.0, fep_reason="shortlisted_not_run"
            )
        return {"seed": list(candidates)}

    job = native.NativePlan(
        work,
        ("B",),
        {"B": ("seed", "B")},
        (("seed", "B"),),
        {"seed": seed, "B": endpoint},
        {"A": "insufficient_path_budget", "C": "allocation_limit"},
        {"e": ("seed", "B")},
        "m",
    )

    def load(folder, request, config):
        assert config.predock_filter.enabled == (not legacy)
        signature = [
            (k, Chem.MolToMolBlock(mol)) for k, mol in {"seed": seed, **candidates}.items()
        ]
        original = replay._read(source / "resolved.json")
        assert request == key([digest(source / "receptor.pdb"), signature, original])
        return job

    path = work / "config.yaml"
    path.write_text("{}")
    write_json(
        work / "launch.json", {"protocol": "v", "calculations": ["e"], "config": digest(path)}
    )
    results = work / "runs/0001/summary.json"
    results.parent.mkdir(parents=True)
    write_json(results, {})
    for name in ("analysis", "production"):
        write_json(work / f"{name}.json", {"summary_sha256": digest(results)})
    report = QCReport((Observation("e", "seed", "B", 0.5, 0.1, "v"),), {})
    monkeypatch.setattr(Search, "_generate", generate)
    monkeypatch.setattr(native, "_load", load)
    monkeypatch.setattr(native, "_guard", lambda *a: (path, {}))
    monkeypatch.setattr(native, "audit_resolved", lambda *a: None)
    monkeypatch.setattr(replay, "read_summary", lambda *a, **kw: report)
    _, result = replay._inspect(source, tmp_path)
    rows = replay._rows(result.files[1]["all"])
    assert {r["proposal_id"]: r["fep_reason"] for r in rows} == {
        "A": "insufficient_path_budget",
        "B": "",
        "C": "shortlisted_not_run",
    }
