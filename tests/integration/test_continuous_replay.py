"""Opt-in reranking of three archived first generations, without rerunning engines."""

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


def _network(db, source, config, qc_count):
    ledger = set(db.execute("SELECT id, a, b, protocol FROM calculations WHERE generation=1"))
    (protocol,) = {row[3] for row in ledger}
    observations = []
    with (source / "edges.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            calc, a, b = (row[k] for k in ("calculation_id", "a", "b"))
            ledger.remove((calc, a, b, row["protocol"]))
            if not row["reason"]:
                observations.append(
                    Observation(calc, a, b, float(row["ddg"]), float(row["se"]), protocol)
                )
    assert not ledger and len(observations) == qc_count
    return fit_network("seed", observations, protocol=protocol, cycle_z_max=config.rbfe.cycle_z_max)


def _docking(db):
    controls, accepted = {}, {}
    for batch, retained, value, sha in db.execute("""
        SELECT batch_id, retained, value, sha256 FROM docking_batches
        JOIN checkpoints ON batch_id = checkpoints.id
        WHERE kind='candidate' AND state='started'
    """):
        entries = json.loads(value)
        assert key(entries) == sha and set(entries) == set(json.loads(retained))
        controls[batch] = entries.pop(f"{batch}-control-seed").get("score")
        for name, entry in entries.items():
            if "score" in entry:
                accepted[batch, name] = entry
    return controls, accepted


def _records(db, source, fit):
    controls, accepted = _docking(db)
    endpoints = {pose for (pose,) in db.execute("SELECT pose FROM endpoints WHERE generation=1")}
    with (source / "generations/0001/all.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            batch, proposal, pose = (row[k] for k in ("batch_id", "proposal_id", "pose_id"))
            assert row["generation"] == "1" and row["parent_pose_id"] == "seed"
            assert row["selected"] == "0" and row["structure_id"] == "S" + key(row["smiles"])[:24]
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
                Candidate(row["structure_id"], pose, "seed", 1, row["lineage"], mol),
                proposal,
                batch,
                score,
                docking_reason=row["docking_reason"],
                control_score=controls.get(batch),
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
