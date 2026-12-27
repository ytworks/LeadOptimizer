"""Recheck a completed one- or two-edge TYK2 run without invoking docking or simulation.

Use the test image built from the GPU image, without --gpus. Mount the /results directory
at its original path read-only, set LEADOPT_REPLAY_TYK2=/results/run01.
"""

import csv
import json
import os
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from rdkit import Chem
from test_docking_replay import recorded_draws

from leadopt.adapters import native
from leadopt.adapters.results import read_summary
from leadopt.chemistry.poses import fixed_core, read_seed, seed_box
from leadopt.config import Config, PredockFilter, load_config
from leadopt.generation import finish_generation
from leadopt.generation_seeds import write_seed_ledger
from leadopt.search import Parent, Search
from leadopt.state import digest, key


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
            original = _read(source / "request.json")
            if "cache" in original:
                assert original.pop("cache") == str(self.source / "docking/receptor-cache")
            assert _read(cwd / "request.json") == original
            shutil.copyfile(source / "prepared.json", cwd / "prepared.json")
            return
        assert stage == "docking"
        job = _read(cwd / "job.json")
        recorded = _read(source / "job.json")
        for field in ("paths", "mapping", "receptor", "box", "seed"):
            assert job[field] == recorded[field]
        shutil.copyfile(source / "poses.sdf", cwd / "poses.sdf")


def _replay_config(saved, config):
    legacy = "predock_filter" not in saved
    if Config.model_validate(saved) != config or (
        legacy and "predock_filter" in config.model_fields_set
    ):
        raise ValueError("Stored settings differ from the original constraints")
    if legacy:
        return config.model_copy(update={"predock_filter": PredockFilter(enabled=False)})
    return config


def _inspect(source, out):
    recorded = _read(source / "inputs.json")["request"]
    for name in ("target.pdb", "seed.sdf", "constraints.yaml"):
        path = source / "inputs" / name
        if not path.is_file() or digest(path) != recorded["inputs"].get(name):
            raise ValueError(f"Missing or changed recorded input: {name}")
    # Native request hashes must use the original settings, including any
    # omissions. Only the in-memory generation config gets the old behavior.
    settings = _read(source / "resolved.json")
    if key(settings) != recorded["settings"]:
        raise ValueError("Changed recorded settings")
    config = _replay_config(settings, load_config(source / "inputs/constraints.yaml"))
    assert config.search.max_generations in (1, 2)
    assert config.budget.max_rbfe_edges_per_generation == 1
    seed = read_seed(source / "inputs/seed.sdf")
    core = fixed_core(
        seed,
        smarts=config.generation.fixed_core_smarts,
        indices=config.generation.fixed_seed_heavy_atom_indices,
    )
    box = seed_box(
        seed,
        padding=config.docking.box_padding_per_side_A,
        min_edge=config.docking.min_box_edge_A,
    )
    launches = sorted((source / "networks").glob("*/launch.json"))
    assert len(launches) == config.search.max_generations
    protocol = _read(launches[0])["protocol"]
    receptor = source / "receptor.pdb"
    search = Search(out, config, _RecordedDocking(source, out), seed, core, box, receptor, protocol)
    parent = search.seed
    for n, launch in enumerate(launches, 1):
        pid = parent.name
        search.attempts = {pid: 0}
        search.offsets = search.attempts.copy()
        search.cores = {}
        records = {}
        with recorded_draws(source):
            queues = search._generate(n, {pid: parent}, False, records)
        candidates = [(k, records[k].candidate.mol) for k in queues[pid]]
        signature = [(k, Chem.MolToMolBlock(m)) for k, m in [(pid, parent.mol), *candidates]]
        request = native._key([digest(receptor), signature, settings])
        job = native._load(launch.parent, request, config)
        assert len(job.edges) == len(job.endpoints) == 1
        assert list(job.calculations) == _read(launch)["calculations"]
        assert _read(launch)["protocol"] == protocol
        assert job.endpoints[0] in queues[pid]
        # Search._evaluate keeps unfunded poses on the shortlist and records
        # the mapper's reason for every other rejection before starting MD.
        assert job.rejected.keys() <= set(queues[pid]) - set(job.endpoints)
        for pose, reason in job.rejected.items():
            if reason != "allocation_limit":
                records[pose] = replace(records[pose], fep_reason=reason)
        search._check_anchors(job, records)
        path, expected = native._guard(job)
        native.audit_resolved(path, config.resources.rbfe_gpu_limit)
        assert digest(path) == _read(job.work / "launch.json")["config"]
        results = path.parent / "runs/0001/summary.json"
        assert (
            _read(job.work / "analysis.json")
            == _read(job.work / "production.json")
            == {"summary_sha256": digest(results)}
        )
        report = read_summary(results, expected=expected, protocol=search.protocol)
        search._record(job, n, records, report)
        result = finish_generation(
            out, n, records.values(), previous=search.history, fit=search._fit(), config=config
        )
        search.history[n] = result.records
        if config.biohop.enabled:
            directory = out / "generations" / f"{n:04d}"
            write_seed_ledger(directory, [search.seed_pools[n, pid]], result.records)
            relative = directory.relative_to(out) / "generation_seeds.csv"
            assert digest(out / relative) == digest(source / relative)
        if n < len(launches):
            (template,) = result.templates
            c = template.candidate
            parent = Parent(c.pose_id, job.poses[c.pose_id], search.cores[c.pose_id], c.lineage)
    assert search.db.count() == 0
    return search, result


@pytest.mark.skipif(not os.getenv("LEADOPT_REPLAY_TYK2"), reason="Needs recorded GPU results")
def test_replay_from_actual_pose_dump_and_native_results(tmp_path):
    source = Path(os.environ["LEADOPT_REPLAY_TYK2"])
    summary = _read(source / "summary.json")
    assert summary["status"] == "completed"
    assert summary["budget_used"]["rbfe_edges"] == summary["generations_completed"]
    for name, expected in summary["output_sha256"].items():
        assert digest(source / name) == expected
    search, result = _inspect(source, tmp_path)
    assert len(result.files) == summary["generations_completed"]
    # Each stored request was checked against the regenerated shortlist in
    # _inspect. Older CSVs called even the unfunded part of it not_shortlisted.
    unfunded = {
        pose
        for path in (source / "networks").glob("*/map/leadopt-plan.json")
        for pose, reason in _read(path)["rejected"].items()
        if reason == "allocation_limit"
    }
    for n, files in result.files.items():
        original = source / "generations" / f"{n:04d}"
        for name, path in files.items():
            previous = _rows(original / f"{name}.csv")
            actual = _rows(path)
            for before, now in zip(previous, actual, strict=True):
                if (
                    "generator" not in before
                    and before["pose_id"] in unfunded
                    and before["fep_reason"] == "not_shortlisted"
                    and before["fep_executed"] == "0"
                ):
                    before = {**before, "fep_reason": "shortlisted_not_run"}
                assert {k: now[k] for k in before} == before
                assert now["smiles"] and all(now[k] for k in search.config.properties)
                assert now["raw_best_docking_score"] or now["docking_reason"]
                if not search.config.predock_filter.enabled:
                    assert now["predock_filtered"] == "0" and not now["filter_reasons"]
                if now["predock_filtered"] == "1":
                    assert now["docking_reason"] == "predock_filtered"
                    assert json.loads(now["filter_reasons"]) and not now["raw_best_docking_score"]
        assert len(_rows(files["fep"])) == 1
    assert len(result.finals) == summary["n_final"]
    assert search.db.count() == 0


def test_older_rdkit_only_runs_keep_their_original_settings():
    # Read-only evidence inspection is distinct from continuing a changed run.
    reference = Config().model_dump(mode="json", exclude={"predock_filter"})
    for field in ("flowr_mode", "flowr_batch_size", "hybrid_flowr_fraction"):
        del reference["generation"][field]
    original = json.dumps(reference)
    assert not _replay_config(reference, Config()).predock_filter.enabled
    assert json.dumps(reference) == original
    with pytest.raises(ValueError, match="settings"):
        _replay_config(reference, Config(predock_filter={"enabled": True}))
    reference["generation"]["min_parent_tanimoto"] = 0.8
    with pytest.raises(ValueError, match="settings"):
        _replay_config(reference, Config())
