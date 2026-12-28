"""Resume a partially filled generation without changing its GPU requests."""

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest
from rdkit import Chem

from leadopt import search
from leadopt.adapters.ankyra import PoseResult
from leadopt.config import Config

ROOT = Path(__file__).resolve().parents[2]


def _new(out, config, runtime):
    seed = Chem.SDMolSupplier(str(ROOT / "tests/fixtures/tyk2/ligands.sdf"))[0]
    engine = search.Search(out, config, runtime, seed, (), None, out / "target.pdb", "test")
    engine.attempts = {"seed": 0}
    engine.offsets = engine.attempts.copy()
    engine.cores = {}
    return engine


@pytest.mark.parametrize("substitution", [None, 9, 35])
def test_sparse_model_replays_draw_sizes_and_exhausted_attempts(
    tmp_path, monkeypatch, substitution
):
    cfg = Config(
        generation={
            "provider": "flowr_root",
            "flowr_mode": "scaffold_elaboration",
            "proposals_per_parent": 8,
            "proposals_per_generation": 8,
            "max_attempts_per_parent": 8,
        },
        docking={"max_candidates_per_parent": 2},
    )
    (tmp_path / "target.pdb").write_text("END\n")
    lock = json.loads((ROOT / "docker/dependencies.lock.json").read_text())
    draws = []

    def worker(argv, **kwargs):
        request = json.loads(Path(argv[2]).read_text())
        (job,) = request["jobs"]
        draws.append(job["count"])
        written = int(len(draws) == 1 and substitution is not None)
        with Chem.SDWriter(request["output"]) as writer:
            if written:
                child = Chem.SDMolSupplier(request["ligand"])[0]
                next(a for a in child.GetAtoms() if a.GetSymbol() == "Cl").SetAtomicNum(
                    substitution
                )
                child.SetProp("job_index", "0")
                child.SetProp("sample_index", "0")
                child.SetProp("mode", job["mode"])
                writer.write(child)
        report = {
            "device": "cuda:0",
            "checkpoint_sha256": lock["flowr_checkpoint"]["sha256"],
            "revision": lock["repositories"]["jule-c/flowr_root"],
            "attempts": job["count"],
            "written": written,
        }
        return subprocess.CompletedProcess(argv, 0, json.dumps(report), "")

    def dock(work, *, parent_id, candidates, **kwargs):
        return {k: PoseResult(None, ("no_pose",)) for k in (parent_id, *candidates)}

    docking = Mock(side_effect=dock)
    monkeypatch.setattr(search.docking, "dock_batch", docking)
    for _ in range(2):
        engine = _new(tmp_path, cfg, Mock(side_effect=worker))
        records = {}
        for repeat in (False, True):
            engine._generate(1, {"seed": engine.seed}, repeat, records)
            assert len(records) == int(substitution is not None)
            if substitution == 35:
                assert next(iter(records.values())).filter_reasons == ("unstable_structure",)
            assert engine.attempts["seed"] == sum(draws) == 8
        accepted = int(substitution == 9)
        assert docking.call_count == accepted
        assert engine.budget.counts().started == 2 * accepted


def test_interrupted_last_batch_is_revisited_even_without_docking_checkpoint(tmp_path, monkeypatch):
    cfg = Config(
        generation={"proposals_per_parent": 1, "proposals_per_generation": 1},
        budget={"max_docking_evaluations": 2},
    )
    dock = Mock(side_effect=KeyboardInterrupt)
    monkeypatch.setattr(search.docking, "dock_batch", dock)
    engine = _new(tmp_path, cfg, Mock())
    first = {}
    with pytest.raises(KeyboardInterrupt):
        engine._generate(2, {"seed": engine.seed}, False, first)
    assert engine.budget.counts().remaining == 0 and len(first) == 1

    resumed = _new(tmp_path, cfg, Mock())
    assert not resumed._docking_exhausted(2)
    records = {}
    with pytest.raises(search.DockingError, match="docking_retry_exhausted"):
        resumed._generate(2, {"seed": resumed.seed}, False, records)
    assert records.keys() == first.keys()
    assert next(iter(records.values())).docking_reason == "docking_retry_exhausted"
    assert resumed._docking_exhausted(3)
    assert dock.call_count == 1
