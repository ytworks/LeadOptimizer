"""Opt-in reranking of archived TYK2 generations, without rerunning engines."""

import csv
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from rdkit import Chem

from leadopt.chemistry.generate import canonical
from leadopt.config import Config
from leadopt.generation import finish_generation
from leadopt.generation_csv import GenerationRecord
from leadopt.network import Observation, fit_network
from leadopt.search import _pose
from leadopt.selection import Candidate
from leadopt.state import digest, key


def _network(db, source, config, qc_count, generation=1):
    ledger = set(
        db.execute("SELECT id, a, b, protocol FROM calculations WHERE generation<=?", (generation,))
    )
    (protocol,) = {row[3] for row in ledger}
    observations = []
    with (source / "edges.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["generation"]) > generation:
                continue
            calc, a, b = (row[k] for k in ("calculation_id", "a", "b"))
            ledger.remove((calc, a, b, row["protocol"]))
            if not row["reason"]:
                observations.append(
                    Observation(calc, a, b, float(row["ddg"]), float(row["se"]), protocol)
                )
    assert not ledger and len(observations) == qc_count
    return fit_network("seed", observations, protocol=protocol, cycle_z_max=config.rbfe.cycle_z_max)


def _docking(db, generation):
    controls, accepted = {}, {}
    for batch, retained, value, sha in db.execute(
        """
        SELECT batch_id, retained, value, sha256 FROM docking_batches
        JOIN checkpoints ON batch_id = checkpoints.id
        WHERE kind='candidate' AND state='started' AND batch_id GLOB ?
    """,
        (f"g{generation:04d}-*",),
    ):
        entries = json.loads(value)
        assert key(entries) == sha and set(entries) == set(json.loads(retained))
        (control,) = (k for k in entries if k.startswith(f"{batch}-control-"))
        controls[control] = entries.pop(control).get("score")
        for name, entry in entries.items():
            if "score" in entry:
                accepted[batch, name] = entry
    return controls, accepted


def _records(db, source, fit, generation=1):
    controls, accepted = _docking(db, generation)
    endpoints = {
        pose
        for (pose,) in db.execute("SELECT pose FROM endpoints WHERE generation=?", (generation,))
    }
    with (source / f"generations/{generation:04d}/all.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            batch, proposal, pose = (row[k] for k in ("batch_id", "proposal_id", "pose_id"))
            parent = row["parent_pose_id"]
            assert int(row["generation"]) == generation
            if generation == 1:
                assert parent == "seed"
            if "selection_rank" not in row:
                assert row["selected"] == "0"
            assert row["structure_id"] == "S" + key(row["smiles"])[:24]
            control = controls.get(f"{batch}-control-{parent}")
            if row.get("control_score"):
                assert control == float(row["control_score"])
            score = None
            if pose:
                assert proposal == pose
                entry = accepted.pop((batch, pose))
                score = entry["score"]
                mol = _pose(entry)
                assert canonical(mol) == row["smiles"] and float(row["docking_score"]) == score
            else:
                assert row["docking_reason"] and not row["docking_score"]
                mol = Chem.MolFromSmiles(row["smiles"])
            attempts = tuple(json.loads(row["fep_attempt_ids"] or "[]"))
            if attempts:
                endpoints.remove(pose)
                assert row["fep_role"] == "endpoint"
                contrast = fit.contrast("seed", pose)
                assert contrast.status == row["seed_qc"]
                if contrast.ddg is not None:
                    assert contrast.ddg == pytest.approx(float(row["ddg_vs_seed"]))
                    assert contrast.se == pytest.approx(float(row["se_vs_seed"]))
            yield GenerationRecord(
                Candidate(row["structure_id"], pose, parent, generation, row["lineage"], mol),
                proposal,
                batch,
                score,
                docking_reason=row["docking_reason"],
                control_score=control,
                fep_path=tuple(json.loads(row["fep_path"] or "[]")),
                fep_origin=row.get("fep_origin", ""),
                fep_reason=row["fep_reason"],
                fep_attempt_ids=attempts,
                filter_reasons=tuple(json.loads(row["filter_reasons"] or "[]")),
            )
    assert not accepted and not endpoints


@pytest.mark.skipif(
    not os.getenv("LEADOPT_CONTINUOUS_REPLAY"), reason="Needs archived first generations"
)
@pytest.mark.parametrize(
    "seed,total,posed", [(42, 29883, 7701), (43, 29880, 7654), (44, 29880, 7625)]
)
def test_continues_from_real_docking_with_no_confirmed_gain(tmp_path, seed, total, posed):
    root = Path(os.environ["LEADOPT_CONTINUOUS_REPLAY"])
    name = "large5-304ee5276440" + (f"-r{seed}" if seed != 42 else "")
    source = root / name / "results"
    database = root / "continuous" / name / "results/run01/state.sqlite"
    summary = json.loads((source / "summary.json").read_text())
    for file in ("resolved.json", "edges.csv", "generations/0001/all.csv"):
        assert digest(source / file) == summary["output_sha256"][file]
    settings = json.loads((source / "resolved.json").read_text())
    assert settings["schema_version"] == 1 and settings["seed"] == seed
    assert summary["n_final"] == summary["generations"][0]["templates"] == 0
    # Retain the original thresholds, changing only the policy and parent count.
    settings["schema_version"] = 2
    settings["search"].pop("parents_per_generation")
    config = Config.model_validate(settings)
    uri = database.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        fit = _network(db, source, config, summary["generations"][0]["qc_passed_edges"])
        records = tuple(_records(db, source, fit))
    assert len(records) == total and sum(bool(r.candidate.pose_id) for r in records) == posed
    result = finish_generation(
        tmp_path, 1, records, previous={}, fit=fit, config=config, write_csv=False
    )
    assert not result.finals
    for ranking in (result.templates, result.recommended):
        assert len(ranking) == len({d.candidate.structure_id for d in ranking}) == 10
        assert all(d.candidate.pose_id and d.candidate.mol.GetConformer().Is3D() for d in ranking)
    assert sum(r.is_template for r in result.records) == 10
    assert not any(r.rbfe_improvement_confirmed for r in result.records)


@pytest.mark.skipif(
    not os.getenv("LEADOPT_CONTINUOUS_GPU_RESULT"), reason="Needs archived five-generation TYK2 run"
)
def test_seed_relative_loss_changes_only_the_last_generation_parent(tmp_path):
    source = Path(os.environ["LEADOPT_CONTINUOUS_GPU_RESULT"])
    summary = json.loads((source / "summary.json").read_text())
    for file in ("resolved.json", "edges.csv", "templates.csv", "recommended.csv", "final.csv"):
        assert digest(source / file) == summary["output_sha256"][file]
    config = Config.model_validate_json((source / "resolved.json").read_text())
    assert config.schema_version == 2
    assert len(summary["generations"]) == summary["generations_completed"] == 5

    with (source / "templates.csv").open(newline="") as stream:
        original = {
            (int(r["generation"]), int(r["selection_rank"])): r["pose_id"]
            for r in csv.DictReader(stream)
        }
    old = "g0005-p000-r0-b00000-00001"
    replacement = "g0005-p000-r0-b00000-00003"
    assert original[5, 1] == "g0005-p001-r0-b00000-00007" and original[5, 2] == old
    history = {}
    parents = {"seed"}
    passed = 0
    uri = (source / "state.sqlite").resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for n, stats in enumerate(summary["generations"], 1):
            file = f"generations/{n:04d}/all.csv"
            assert digest(source / file) == summary["output_sha256"][file]
            passed += stats["qc_passed_edges"]
            fit = _network(db, source, config, passed, n)
            records = tuple(_records(db, source, fit, n))
            assert len(records) == 24 and {r.candidate.parent_pose_id for r in records} == parents
            result = finish_generation(
                tmp_path, n, records, previous=history, fit=fit, config=config, write_csv=False
            )
            selected = [d.candidate.pose_id for d in result.templates]
            if n == 5:
                former = next(r for r in records if r.candidate.pose_id == old)
                assert former.candidate.parent_pose_id not in fit.estimates
                contrast = fit.contrast("seed", old)
                assert (contrast.ddg, contrast.se) == pytest.approx((7.56, 0.17), abs=0.005)
            assert selected == [original[n, 1], replacement if n == 5 else original[n, 2]]
            parents = set(selected)
            history[n] = result.records

    substitute = next(r for r in history[5] if r.candidate.pose_id == replacement)
    assert substitute.is_template and substitute.selection_rank == 2
    assert not substitute.fep_attempt_ids and not substitute.rbfe_improvement_confirmed
    assert substitute.selection_evidence_origin == "docking"
    assert substitute.selection_ddg is substitute.selection_se is None
    with (source / "recommended.csv").open(newline="") as stream:
        assert [d.candidate.pose_id for d in result.recommended] == [
            r["pose_id"] for r in csv.DictReader(stream)
        ]
    with (source / "final.csv").open(newline="") as stream:
        assert not list(csv.DictReader(stream)) and not result.finals
