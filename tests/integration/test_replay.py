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
from unittest.mock import patch

import pytest
from rdkit import Chem
from test_docking_replay import _RecordedConfig, recorded_draws

from leadopt.adapters import native
from leadopt.adapters.results import read_summary
from leadopt.chemistry import docking_core
from leadopt.chemistry.poses import fixed_core, read_seed, seed_box
from leadopt.config import Config, load_config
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
    if (
        Config.model_validate(saved) != config
        or ("predock_filter" not in saved and "predock_filter" in config.model_fields_set)
        or (
            "enumerate_new_stereocenters" not in saved.get("biohop", {})
            and "enumerate_new_stereocenters" in config.biohop.model_fields_set
        )
    ):
        raise ValueError("Stored settings differ from the original constraints")
    return _RecordedConfig.model_validate(saved)


def _check_preflight_failure(job):
    """Only a verified, unlaunched element mismatch can consume a shortlist entry here."""
    root = job.work / "map"
    manifest = _read(root / "common/manifest.json")
    (edge,) = manifest["edges"]
    report = _read(root / "cufep/report.json")
    assert report["engine"] == "cufep" and report["production_platform"] == "cuda"
    assert report["manifest_sha256"] == job.manifest_sha256
    assert report["input_sha256"] == manifest["sha256"]
    assert report["budget"] == manifest["budget"] == 1
    assert report["connected"] is False and report["smoke_requested"] is True
    assert report["prepared"] == report["pruned"] == report["excluded_inputs"] == []
    assert report["failed"] == [
        {
            "tag": edge["tag"],
            "a": edge["a"],
            "b": edge["b"],
            "error": "ValueError: cuFEP mapped different elements or isotopes",
        }
    ]
    assert not any(
        (job.work / name).exists()
        for name in ("launch.json", "production.json", "analysis.json", "partial.json")
    )
    assert {p.name for p in (root / "cufep").iterdir()} == {"report.json"}


def _replay_plans(search, launch, n, parent, records, queue):
    """Recompute the single-edge CPU plans from the original shortlist, in priority order."""
    source = launch.parent.parent
    checked = set()
    successful = []

    def inspect(plan, generation, rows):
        assert generation == n
        work = source / plan.work.name
        assert work not in checked
        checked.add(work)
        relative = "map/leadopt-plan.json"
        regenerated = _read(plan.work / relative)
        assert regenerated == _read(work / relative)
        job = native._load(work, regenerated["request"], search.config)
        assert len(job.edges) == len(job.endpoints) == 1
        search._check_anchors(job, rows)
        if work == launch.parent:
            successful.append(job)
            return True
        _check_preflight_failure(job)
        (target,) = job.endpoints
        rows[target] = replace(rows[target], fep_reason="preparation_rejected")
        return False

    search.repair_remaining = search.config.rbfe.reserved_repair_edges_per_generation
    with patch.object(search, "_compute", inspect):
        search._evaluate(
            n, {parent.name: parent}, records, {parent.name: list(queue)}, "first", 1, 1
        )
    assert checked == {p.parent.parent for p in source.glob(f"g{n:04d}-*/map/leadopt-plan.json")}
    (job,) = successful
    return job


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
        if config.biohop.enabled:
            job = _replay_plans(search, launch, n, parent, records, queues[pid])
            assert _read(launch)["inputs"] == digest(job.work / "map/cufep/validated.json")
            assert (job.work / "map/cufep/leadopt-strict.yaml").is_file()
        else:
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
            if "enumerate_new_stereocenters" in settings["biohop"]:
                assert digest(out / relative) == digest(source / relative)
            else:
                # Compare every historical column, including complete serialized routes.
                for before, now in zip(
                    _rows(source / relative), _rows(out / relative), strict=True
                ):
                    assert set(now) - set(before) == {"common_core_atoms", "min_core_atoms"}
                    assert {k: now[k] for k in before} == before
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
    assert "pending_rbfe" not in summary
    assert summary["budget_used"]["rbfe_edges"] == summary["generations_completed"]
    for name, expected in summary["output_sha256"].items():
        assert digest(source / name) == expected
    search, result = _inspect(source, tmp_path)
    assert len(result.files) == summary["generations_completed"]
    rejected = [
        row.proposal_id
        for rows in search.history.values()
        for row in rows
        if row.fep_reason == "preparation_rejected"
    ]
    if rejected:
        assert search.config.biohop.enabled and summary["status"] == "partial"
        assert summary["stop_reason"] == "max_generations"
        assert f"Unresolved native preparation for {', '.join(rejected)}" in summary["warnings"]
    else:
        assert summary["status"] == "completed"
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
    archived = _replay_config(reference, Config())
    assert not archived.predock_filter.enabled
    assert archived.model_dump(mode="json") == reference
    assert json.dumps(reference) == original
    with pytest.raises(ValueError, match="settings"):
        _replay_config(reference, Config(predock_filter={"enabled": True}))
    reference["generation"]["min_parent_tanimoto"] = 0.8
    with pytest.raises(ValueError, match="settings"):
        _replay_config(reference, Config())


def test_archived_biohop_draws_keep_the_original_request_and_unfiltered_order(tmp_path):
    from leadopt.chemistry.generate import canonical
    from leadopt.generation_seeds import SeedPool

    cfg = Config(
        biohop={"enabled": True, "max_seeds_per_parent": 2},
        generation={
            "proposals_per_generation": 24,
            "proposals_per_parent": 24,
            "max_attempts_per_parent": 512,
        },
    )
    saved = cfg.model_dump(mode="json")
    saved["biohop"].pop("enumerate_new_stereocenters")
    replay = _replay_config(saved, cfg)
    assert key(replay.model_dump(mode="json")) == key(saved)
    with pytest.raises(ValueError, match="settings"):
        _replay_config(saved, Config.model_validate(cfg.model_dump(mode="json")))
    seed = Chem.SDMolSupplier(
        str(Path(__file__).parents[1] / "fixtures/tyk2/ligands.sdf"), removeHs=False
    )[0]
    parent = Parent("seed", seed, (), "")
    runtime = _RecordedDocking(tmp_path, tmp_path)
    versions = {"rules": "rdkit-local/2"}
    request = {"settings": key(saved), "versions": key(versions)}
    (tmp_path / "versions.json").write_text(json.dumps(versions))
    (tmp_path / "resolved.json").write_text(json.dumps(saved))
    (tmp_path / "inputs.json").write_text(json.dumps({"request": request}))
    with recorded_draws(tmp_path):
        pool = SeedPool(parent, 1, replay, None, runtime, None, None, parent)
        draws = pool.draw(
            count=24,
            resample=False,
            offset=0,
            seen={canonical(seed)},
            outside=lambda *args: None,
            origins=set(),
            progress=lambda n: None,
            work=None,
        )
        child = {"linker": draws[1].mol}
        assert not docking_core.rejections(seed, (), replay, child)
    # The archived run selected LK017-F even though its connected core was too small.
    assert docking_core.rejections(seed, (), replay, child) == {"linker": "no_common_core"}
    assert key([d.smiles for d in draws]) == (
        "8f5a1d0fd77a25932ab91824881a66d310cafe464ff5c0ccbeee5ba08baa7f22"
    )
    (tmp_path / "resolved.json").write_text(json.dumps(cfg.model_dump(mode="json")))
    with pytest.raises(ValueError, match="settings"), recorded_draws(tmp_path):
        pytest.fail("Changed settings should invalidate the replay")


def test_replay_replans_after_an_element_mismatch_and_rejects_an_unrelated_failure(tmp_path):
    from fastmapper.fep import prepare
    from rdkit.Chem.rdDepictor import Compute2DCoords

    from leadopt.generation_csv import GenerationRecord
    from leadopt.selection import Candidate

    def pose(smiles):
        mol = Chem.MolFromSmiles(smiles)
        Compute2DCoords(mol)
        conf = mol.GetConformer()
        conf.Set3D(True)
        for i, (x, y, _) in enumerate(conf.GetPositions()):
            conf.SetAtomPosition(i, (x, y, 0.1))
        return mol

    class Rejected:
        def __init__(self, *args, **kwargs):
            pass

        def prepare(self, *args):
            raise ValueError("cuFEP mapped different elements or isotopes")

        def discard(self, tag):
            pass

    receptor = tmp_path / "receptor.pdb"
    receptor.write_text(
        "ATOM      1  CA  ALA A   1       1.000   2.000   7.000  1.00  0.00           C  \nEND\n"
    )
    config = Config(biohop={"enabled": True}, rbfe={"reserved_repair_edges_per_generation": 0})
    parent = pose("Fc1ccc(F)cc1")
    candidates = {"A": pose("Clc1ccc(Cl)cc1"), "B": pose("Fc1ccc(Cl)cc1")}
    original = tmp_path / "recording/networks"
    for i, name in enumerate(candidates):
        job = native.plan(
            original / f"g0001-first-{i:03d}-seed",
            receptor=receptor,
            parent_id="seed",
            parent=parent,
            candidates={k: candidates[k] for k in list(candidates)[i:]},
            config=config,
            max_edges=1,
            max_endpoints=1,
            intermediate_pose=None,
        )
        assert job.endpoints == (name,)
        if i == 0:
            prepare(job.work / "map", "cufep", adapter_class=Rejected)
            rejection = job.work / "map/cufep/report.json"
    launch = job.work / "launch.json"
    launch.write_text("{}")

    def replay(out):
        out.mkdir()
        runtime = _RecordedDocking(tmp_path / "recording", out)
        search = Search(out, config, runtime, parent, (), None, receptor, "v1")
        records = {
            k: GenerationRecord(Candidate(k, k, "seed", 1, k, m), k, "batch", -7)
            for k, m in candidates.items()
        }
        approved = _replay_plans(search, launch, 1, search.seed, records, list(candidates))
        assert approved.endpoints == ("B",)
        assert records["A"].fep_reason == "preparation_rejected"
        assert search.db.count() == 0

    replay(tmp_path / "good")
    report = _read(rejection)
    report["failed"][0]["error"] = "RuntimeError: failed to start"
    rejection.write_text(json.dumps(report))
    with pytest.raises(AssertionError):
        replay(tmp_path / "bad")
