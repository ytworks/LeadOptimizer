"""Boltz predictions order mapping requests and preserve the accepted docking poses."""

import json
import sqlite3
import subprocess
from contextlib import closing

import pytest
from rdkit import Chem

from leadopt.adapters import boltz
from leadopt.config import Config
from leadopt.generation_csv import GenerationRecord
from leadopt.network import fit_network
from leadopt.runtime import DiagnosticError, PendingExecution
from leadopt.selection import Candidate, ranked_candidates
from leadopt.state import State, key, write_json


class Worker:
    replaying = False
    analysis_only = None

    def __init__(self, folder):
        self.out = folder
        self.config = Config(
            properties={},
            boltz2={"enabled": True, "msa_database_dir": str(folder)},
            resources={"boltz2_gpu_limit": 8, "cpu_workers": 4},
        )
        self.report = {"boltz": boltz.VERSION, "sha256": boltz.ASSETS, "cuda": True}
        self.calls = []
        self.batches = []

    def emit(self, *args, **kwargs):
        pass

    def __call__(self, argv, *, cwd, stage, gpus):
        if stage == "boltz2_check":
            assert argv == ["leadopt-boltz2", "--check"] and gpus == 1
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(self.report))
        assert argv == ["leadopt-boltz2", "request.json"] and stage == "boltz2"
        request = json.loads((cwd / "request.json").read_bytes())
        assert request["gpus"] == gpus == min(8, len(request["jobs"]))
        assert request["threads"] == 4 and request["seed"] == self.config.seed
        self.calls.append([job["id"] for job in request["jobs"]])
        results, error = self.batches.pop(0)
        (cwd / "results").mkdir()
        for job in request["jobs"]:
            name = job["id"]
            if name not in results:
                continue
            row = {
                **job,
                "affinity_pred_value": 0,
                "affinity_probability_binary": 0.9,
                "ligand_iptm": 0.56,
                "confidence_score": 0.75,
                **results[name],
            }
            if "rejected" in results[name]:
                row = {**job, **results[name]}
            (cwd / "results" / f"{name}.json").write_text(json.dumps(row))
        if error:
            raise error


@pytest.fixture
def args(tmp_path, monkeypatch):
    worker = Worker(tmp_path)
    (tmp_path / "boltz2").mkdir()
    monkeypatch.setattr(boltz, "prepare_msa", lambda **kw: {"fingerprint": "checked-msa"})
    return {
        "runtime": worker,
        "config": worker.config,
        "db": State(tmp_path / "state.sqlite", worker.config),
        "out": tmp_path,
        "receptor": tmp_path / "receptor.pdb",
        "generation": 1,
        "resample": False,
    }


def _records(queues):
    records = {}
    for parent, names in queues.items():
        for name in names:
            n = len(records) + 1
            mol = Chem.MolFromSmiles("C" * n + "O")
            conformer = Chem.Conformer(mol.GetNumAtoms())
            conformer.SetAtomPosition(0, (1, 2, n))
            mol.AddConformer(conformer)
            records[name] = GenerationRecord(
                Candidate(name, name, parent, 1, name, mol), name, "batch", -8, control_score=-7
            )
    return records


def test_affinity_reorders_24_docked_poses_but_only_for_the_12_fep_slots(args):
    names = [f"mol{i:02}" for i in range(24)]
    queues = {"seed": names}
    rows = _records(queues)
    before = {n: r.candidate.mol.GetConformer().GetPositions().tobytes() for n, r in rows.items()}
    predictions = {n: {"affinity_pred_value": -i} for i, n in enumerate(names)}
    # Across the cutoff, tied candidates keep docking priority, even against a higher probability.
    predictions["mol11"].update(affinity_pred_value=-12, affinity_probability_binary=0.1)
    args["runtime"].batches = [(predictions, None)]
    order = boltz.screen(queues, rows, **args)
    assert order == {"seed": [*reversed(names[13:]), "mol11"]}
    assert rows["mol11"].boltz2_rank == 12 and rows["mol11"].docking_rank == 12
    assert rows["mol11"].boltz2_affinity == -12 and rows["mol11"].boltz2_probability == 0.1
    assert rows["mol11"].boltz2_ligand_iptm == 0.56 and rows["mol11"].boltz2_confidence == 0.75
    assert rows["mol12"].boltz2_rank == 13 and rows["mol12"].boltz2_reason == "outside_shortlist"
    assert rows["mol23"].fep_reason == "shortlisted_not_run"
    assert before == {
        n: r.candidate.mol.GetConformer().GetPositions().tobytes() for n, r in rows.items()
    }
    fit = fit_network("seed", [], protocol="p")
    (unmeasured,) = ranked_candidates([rows["mol12"]], fit, args["config"])
    assert unmeasured.candidate.pose_id == "mol12" and unmeasured.seed.ddg is None
    assert args["db"].count() == 0


def test_parent_ranks_are_independent_in_initial_and_resample_waves(args):
    args["config"].docking.shortlist_per_parent = 1
    worker = args["runtime"]
    worker.batches = [
        ({"a": {}, "b": {"affinity_pred_value": -2}, "c": {"affinity_pred_value": 1}}, None),
        ({"d": {}, "e": {}}, None),
    ]
    first = {"p": ["a", "b"], "q": ["c"]}
    second = {"p": ["d"], "q": ["e"]}
    rows = _records(first)
    assert boltz.screen(first, rows, **args) == {"p": ["b"], "q": ["c"]}
    rows.update(_records(second))
    args["resample"] = True
    assert boltz.screen(second, rows, **args) == second
    assert [r.boltz2_rank for r in rows.values()] == [2, 1, 1, 1, 1]
    assert worker.calls == [["a", "b", "c"], ["d", "e"]]


def test_worker_failure_retries_only_unfinished_jobs_and_replays_frozen_failures(args):
    queues = {"seed": ["a", "b", "c"]}
    rows = _records(queues)
    worker = args["runtime"]
    worker.batches = [
        ({"a": {"affinity_pred_value": 0.4}}, subprocess.CalledProcessError(1, "worker")),
        ({"b": {}}, None),
    ]
    assert boltz.screen(queues, rows, **args) == {"seed": ["b", "a"]}
    assert rows["c"].boltz2_reason == "prediction_failed" and rows["c"].boltz2_rank is None
    assert rows["c"].fep_reason == "boltz2_failed"
    worker.analysis_only = True
    replay = _records(queues)
    assert boltz.screen(queues, replay, **args) == {"seed": ["b", "a"]}
    assert [r.boltz2_fields() for r in replay.values()] == [
        r.boltz2_fields() for r in rows.values()
    ]
    assert worker.calls == [["a", "b", "c"], ["b", "c"]]


def test_rejection_survives_pending_wave_and_resume_retries_only_missing_results(args):
    queues = {"seed": ["a", "b"]}
    worker = args["runtime"]
    worker.batches = [
        ({"a": {"rejected": "standardization_changed"}}, None),
        ({}, None),
        ({"b": {}}, None),
    ]
    rows = _records(queues)
    with pytest.raises(PendingExecution):
        boltz.screen(queues, rows, **args)
    assert rows["a"].boltz2_reason == "standardization_changed"
    assert rows["b"].boltz2_reason == "prediction_failed"
    resumed = _records(queues)
    assert boltz.screen(queues, resumed, **args) == {"seed": ["b"]}
    assert resumed["a"].boltz2_reason == "standardization_changed"
    assert worker.calls == [["a", "b"], ["b"], ["b"]]


def test_frozen_wave_distinguishes_rejection_from_missing_prediction(args):
    queues = {"p": ["a"], "q": ["b", "c"]}
    worker = args["runtime"]
    worker.batches = [({"a": {"rejected": "standardization_changed"}, "b": {}}, None), ({}, None)]
    rows = _records(queues)
    expected = {"p": [], "q": ["b"]}
    assert boltz.screen(queues, rows, **args) == expected
    assert worker.calls == [["a", "b", "c"], ["c"]]
    worker.replaying = True
    replay = _records(queues)
    assert boltz.screen(queues, replay, **args) == expected
    assert replay["a"].boltz2_reason == "standardization_changed"
    assert replay["c"].boltz2_reason == "prediction_failed"
    with closing(sqlite3.connect(args["db"].path)) as db, db:
        db.execute("DELETE FROM checkpoints WHERE id = 'boltz2-score-a'")
    with pytest.raises(ValueError, match="Missing or unexpected"):
        boltz.screen(queues, _records(queues), **args)


def test_all_rejections_freeze_empty_parent_queues_without_retries(args):
    queues = {"p": ["a"], "q": ["b"]}
    worker = args["runtime"]
    worker.batches = [({name: {"rejected": "standardization_changed"} for name in "ab"}, None)]
    for replaying in (False, True):
        worker.replaying = replaying
        rows = _records(queues)
        assert boltz.screen(queues, rows, **args) == {"p": [], "q": []}
        for row in rows.values():
            assert row.boltz2_rank is None and row.boltz2_affinity is None
            assert row.boltz2_reason == "standardization_changed"
            assert row.fep_reason == "boltz2_failed"
    assert worker.calls == [["a", "b"]]


@pytest.mark.parametrize(
    "invalid",
    [
        {"id": "other"},
        {"smiles": "CCO"},
        {"affinity_pred_value": float("nan")},
        {"confidence_score": float("inf")},
        {"ligand_iptm": False},
        {"affinity_probability_binary": -0.01},
        {"rejected": "standardization_changed", "id": "other"},
        {"rejected": "standardization_changed", "smiles": "CCO"},
        {"rejected": "other"},
        {
            "rejected": "standardization_changed",
            "affinity_pred_value": 0,
            "affinity_probability_binary": 0.9,
            "ligand_iptm": 0.56,
            "confidence_score": 0.75,
        },
    ],
)
def test_invalid_predictions_do_not_enter_fep_even_if_the_worker_exits_zero(args, invalid):
    queues = {"seed": ["a", "b"]}
    rows = _records(queues)
    args["config"].budget.max_transient_retries = 0
    args["runtime"].batches = [({"a": invalid, "b": {}}, None)]
    assert boltz.screen(queues, rows, **args) == {"seed": ["b"]}
    assert rows["a"].boltz2_reason == "invalid_result" and rows["a"].boltz2_affinity is None


def test_all_failed_can_resume_but_never_fall_through_to_docking_order(args):
    queues = {"seed": ["a"]}
    rows = _records(queues)
    args["runtime"].batches = [({}, None), ({}, None), ({"a": {}}, None)]
    with pytest.raises(PendingExecution):
        boltz.screen(queues, rows, **args)
    assert rows["a"].fep_reason == "boltz2_failed"
    assert boltz.screen(queues, _records(queues), **args) == queues


def test_interruption_saves_complete_predictions_without_ranking_a_partial_wave(args):
    queues = {"seed": ["a", "b"]}
    rows = _records(queues)
    worker = args["runtime"]
    worker.batches = [({"a": {}}, KeyboardInterrupt()), ({"b": {"affinity_pred_value": -1}}, None)]
    with pytest.raises(KeyboardInterrupt):
        boltz.screen(queues, rows, **args)
    assert rows["a"].boltz2_affinity == 0 and rows["a"].boltz2_rank is None
    assert rows["b"].boltz2_affinity is None
    worker.replaying = True
    with pytest.raises(ValueError, match="Missing Boltz-2 ranking"):
        boltz.screen(queues, _records(queues), **args)
    worker.replaying = False
    assert boltz.screen(queues, _records(queues), **args) == {"seed": ["b", "a"]}
    assert worker.calls == [["a", "b"], ["b"]]


def test_lost_prediction_in_a_frozen_ranking_is_rejected_on_replay(args):
    queues = {"seed": ["a"]}
    args["runtime"].batches = [({"a": {}}, None)]
    boltz.screen(queues, _records(queues), **args)
    with closing(sqlite3.connect(args["db"].path)) as db, db:
        db.execute("DELETE FROM checkpoints WHERE id = 'boltz2-score-a'")
    with pytest.raises(ValueError, match="Missing or unexpected"):
        boltz.screen(queues, _records(queues), **args)


def test_changed_alignment_cannot_reuse_a_frozen_ranking(args, monkeypatch):
    queues = {"seed": ["a"]}
    args["runtime"].batches = [({"a": {}}, None)]
    boltz.screen(queues, _records(queues), **args)
    monkeypatch.setattr(boltz, "prepare_msa", lambda **kw: {"fingerprint": "new-msa"})
    with pytest.raises(ValueError, match="Stale or damaged checkpoint"):
        boltz.screen(queues, _records(queues), **args)


@pytest.mark.parametrize("queues", [{"other": ["a"]}, {"seed": ["a", "a"]}])
def test_wrong_parent_or_repeated_pose_cannot_start_a_prediction(args, queues):
    with pytest.raises(ValueError, match="shortlist identity"):
        boltz.screen(queues, _records({"seed": ["a"]}), **args)


def test_empty_pool_needs_neither_alignment_nor_prediction(args, monkeypatch):
    monkeypatch.setattr(boltz, "prepare_msa", pytest.fail)
    assert boltz.screen({"seed": []}, {}, **args) == {"seed": []}


@pytest.fixture
def checked_db(tmp_path, monkeypatch):
    monkeypatch.setattr(boltz.shutil, "which", lambda program: program)
    files = {name: 2 if size else 0 for name, size in boltz.boltz_database.COMPONENTS.items()}
    monkeypatch.setattr(boltz.boltz_database, "COMPONENTS", files)
    for name, size in files.items():
        (tmp_path / name).write_bytes(b"db"[:size])
    metadata = {"files": files, "version": boltz.boltz_database.VERSION}
    write_json(tmp_path / "LEADOPT_DB.json", metadata)
    return metadata


def test_diagnosis_binds_the_local_database_to_the_checked_gpu_model(args, checked_db):
    runtime = args["runtime"]
    assert boltz.diagnose(runtime) == {**runtime.report, "msa_database": key(checked_db)}
    (runtime.out / "colabfold_envdb_202108_db_aln.index").write_bytes(b"")
    with pytest.raises(DiagnosticError, match="Damaged MSA database"):
        boltz.diagnose(runtime)


@pytest.mark.parametrize("override", [{"cuda": False}, {"boltz": "old"}, {"sha256": {}}])
def test_diagnosis_rejects_wrong_worker_or_model(args, checked_db, override):
    args["runtime"].report.update(override)
    with pytest.raises(DiagnosticError, match="model or CUDA"):
        boltz.diagnose(args["runtime"])


def test_diagnosis_rejects_wrong_local_database_version(args, checked_db):
    checked_db["version"] = {"colabfold": "wrong"}
    write_json(args["runtime"].out / "LEADOPT_DB.json", checked_db)
    with pytest.raises(DiagnosticError, match="database version"):
        boltz.diagnose(args["runtime"])
