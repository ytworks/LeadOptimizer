"""Recheck a completed one-edge TYK2 run without invoking docking or simulation.

Run in the GPU image without --gpus. Mount the original /results directory
at its original path read-only, set LEADOPT_REPLAY_TYK2=/results/run01.
"""

import csv
import json
import os
import shutil
from pathlib import Path

import pytest
from rdkit import Chem

from leadopt.adapters import native
from leadopt.adapters.results import read_summary
from leadopt.chemistry.poses import read_seed, seed_box
from leadopt.config import load_config
from leadopt.generation import finish_generation
from leadopt.search import Search
from leadopt.state import digest


def _read(path):
    return json.loads(path.read_text())


def _rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class _RecordedDocking:
    """Only provide engine data if the generated request matches the recorded one."""

    def __init__(self, source, output):
        self.source, self.output = source, output

    def emit(self, *args, **kwargs):
        pass

    def __call__(self, argv, *, cwd, stage, gpus):
        source = self.source / cwd.relative_to(self.output)
        if stage == "docking_prepare":
            assert (cwd / "parent.sdf").read_bytes() == (source / "parent.sdf").read_bytes()
            assert _rows(cwd / "candidates.csv") == _rows(source / "candidates.csv")
            assert _read(cwd / "request.json") == _read(source / "request.json")
            shutil.copyfile(source / "prepared.json", cwd / "prepared.json")
            return
        assert stage == "docking"
        job = _read(cwd / "job.json")
        recorded = _read(source / "job.json")
        for key in ("paths", "mapping", "receptor", "box", "seed"):
            assert job[key] == recorded[key]
        shutil.copyfile(source / "poses.sdf", cwd / "poses.sdf")


def _inspect(source, out):
    config = load_config(source / "inputs/constraints.yaml")
    assert config.search.max_generations == 1 and config.budget.max_rbfe_edges_total == 1
    seed = read_seed(source / "inputs/seed.sdf")
    box = seed_box(
        seed,
        padding=config.docking.box_padding_per_side_A,
        min_edge=config.docking.min_box_edge_A,
    )
    (launch,) = (source / "networks").glob("*/launch.json")
    protocol = _read(launch)["protocol"]
    receptor = source / "receptor.pdb"
    search = Search(out, config, _RecordedDocking(source, out), seed, (), box, receptor, protocol)
    search.attempts = {"seed": 0}
    search.offsets = search.attempts.copy()
    search.cores = {}
    records = {}
    queues = search._generate(1, {"seed": search.seed}, False, records)
    candidates = [(k, records[k].candidate.mol) for k in queues["seed"]]
    signature = [(k, Chem.MolToMolBlock(m)) for k, m in [("seed", seed), *candidates]]
    request = native._key([digest(receptor), signature, config.model_dump(mode="json")])
    job = native._load(launch.parent, request, config)
    assert len(job.edges) == len(job.endpoints) == 1
    assert list(job.calculations) == _read(launch)["calculations"]
    assert job.endpoints[0] in queues["seed"]
    assert search.db.count() == 0
    return search, records, job


@pytest.mark.skipif(not os.getenv("LEADOPT_REPLAY_TYK2"), reason="Needs recorded GPU results")
def test_replay_from_actual_pose_dump_and_native_results(tmp_path):
    source = Path(os.environ["LEADOPT_REPLAY_TYK2"])
    summary = _read(source / "summary.json")
    assert summary["status"] == "completed" and summary["budget_used"]["rbfe_edges"] == 1
    for name, expected in summary["output_sha256"].items():
        assert digest(source / name) == expected
    search, records, job = _inspect(source, tmp_path)
    path, expected = native._guard(job)
    assert digest(path) == _read(job.work / "launch.json")["config"]
    results = path.parent / "runs/0001/summary.json"
    assert (
        _read(job.work / "analysis.json")
        == _read(job.work / "production.json")
        == {"summary_sha256": digest(results)}
    )
    report = read_summary(results, expected=expected, protocol=search.protocol)
    search._record(job, 1, records, report)
    fit = search._fit()
    result = finish_generation(
        tmp_path, 1, records.values(), previous={}, fit=fit, config=search.config
    )
    original = source / "generations/0001"
    for name, path in result.files[1].items():
        previous = _rows(original / f"{name}.csv")
        actual = _rows(path)
        for before, now in zip(previous, actual, strict=True):
            assert {k: now[k] for k in before} == before
            assert now["smiles"] and all(now[k] for k in search.config.properties)
            assert now["raw_best_docking_score"] or now["docking_reason"]
    assert len(_rows(result.files[1]["fep"])) == 1
    assert len(result.finals) == summary["n_final"]
    assert search.db.count() == 0
