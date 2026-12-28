"""A docked proposal can supply a bridge without consuming an endpoint slot."""

import json
from types import SimpleNamespace

import pytest
import test_native
from test_generation_csv import rows

from leadopt.adapters import native
from leadopt.adapters.mapping_audit import MappingAudit
from leadopt.adapters.results import QCReport
from leadopt.config import Config
from leadopt.generation import finish_generation
from leadopt.generation_csv import GenerationRecord
from leadopt.network import Observation
from leadopt.runtime import BudgetStop
from leadopt.search import Search
from leadopt.selection import Candidate
from leadopt.state import write_json

inputs = test_native.inputs


def _reject_preparation(job, target):
    root = job.work / "map"
    manifest = json.loads((root / "common/manifest.json").read_text())
    labels = {k: v["id"] for k, v in manifest["ligands"].items()}
    passed, failed = [], []
    for edge in manifest["edges"]:
        if target in (labels[edge["a"]], labels[edge["b"]]):
            failed.append(dict(edge, error="force field unavailable"))
        else:
            passed.append(edge)
    assert len(failed) == 1
    (root / "cufep").mkdir()
    write_json(
        root / "cufep/report.json",
        {
            "engine": "cufep",
            "manifest_sha256": job.manifest_sha256,
            "prepared": passed,
            "failed": failed,
            "pruned": [],
        },
    )
    raise native.PreparationError("force field unavailable")


@pytest.fixture
def preflight(tmp_path, inputs, monkeypatch):
    """Use real fixed-pose plans and the ledger. Simulate cuFEP at the launch boundary."""
    mols = {
        **inputs["candidates"],
        "I": test_native.posed("Fc1ccc(Cl)cc1"),
        "D": test_native.posed("Brc1ccc(Br)cc1"),
        "E": test_native.posed("Brc1ccc(Cl)cc1"),
    }
    cfg = Config(properties={}, mapping={"intermediates": "off"})
    runtime = SimpleNamespace(
        emit=lambda *a, **kw: None, check_rbfe=lambda *a, **kw: None, usage=dict
    )
    monkeypatch.setattr(MappingAudit, "__call__", lambda self, folder: [])
    prepared, admitted = [], []

    def run(order, slots, failures):
        audit = MappingAudit(None)
        # Only I can connect C and E to the parent.
        audit.blocked = {frozenset((a, b)) for a in ("seed", "D", "E") for b in "CE" if a != b}
        search = Search(
            tmp_path,
            cfg,
            runtime,
            inputs["parent"],
            (),
            None,
            inputs["receptor"],
            "v1",
            audit=audit,
        )
        search.repair_remaining = 0
        records = {
            k: GenerationRecord(
                Candidate(k, k, "seed", 1, k, mols[k]),
                k,
                "batch",
                -7,
                fep_reason="shortlisted_not_run",
            )
            for k in order
        }

        def execute(job, *, reserve, **kwargs):
            marker = job.work / "production.json"
            if not marker.exists():
                prepared.append(job)
                if len(prepared) <= len(failures):
                    _reject_preparation(job, failures[len(prepared) - 1])
                reserve(job)
                admitted.append(job)
                write_json(marker, {})
            return QCReport(
                tuple(
                    Observation(k, a, b, 0.2, 0.1, "v1") for k, (a, b) in job.calculations.items()
                ),
                {},
            )

        monkeypatch.setattr(native, "execute", execute)
        search._evaluate(
            1, {"seed": search.seed}, records, {"seed": list(order)}, "first", slots, slots + 1
        )
        return search, records, prepared, admitted

    return run


@pytest.mark.parametrize("order", ["CI", "CID"])
def test_failed_bridge_leaves_unattempted_proposal_at_original_priority(preflight, order):
    search, records, prepared, admitted = preflight(order, 1, ["C"])
    assert prepared[0].paths == {"C": ("seed", "I", "C")}
    assert [job.endpoints for job in admitted] == [("I",)]
    assert records["C"].fep_reason == "preparation_rejected"
    assert records["I"].fep_attempt_ids and not records["I"].helper_attempt_ids
    assert search.db.count() == 1


@pytest.mark.parametrize("survivors", ["C", "CE"])
def test_prepared_routes_keep_shared_bridge_and_replay_once(preflight, survivors):
    args = (survivors + "DI", len(survivors) + 1, ["D"])
    for _ in range(2):
        search, records, prepared, admitted = preflight(*args)
        assert len(prepared) == 2 and prepared[0].work != prepared[1].work
        (retry,) = admitted
        assert retry.paths == {k: ("seed", "I", k) for k in survivors}
        assert not retry.closures and search.db.count() == len(survivors) + 1
        assert records["D"].fep_reason == "preparation_rejected"
        result = finish_generation(
            search.out, 1, records.values(), previous={}, fit=search._fit(), config=search.config
        )
        roles = {row["pose_id"]: row["fep_role"] for row in rows(result.files[1]["fep"])}
        assert roles == {**dict.fromkeys(survivors, "endpoint"), "I": "intermediate_only"}


def test_failed_recovery_returns_unused_bridge_to_ordinary_queue(preflight):
    search, records, prepared, admitted = preflight("CDI", 2, ["D", "C"])
    assert [job.endpoints for job in prepared] == [("C", "D"), ("C",), ("I",)]
    assert len(admitted) == search.db.count() == 1
    assert records["C"].fep_reason == "preparation_rejected"
    assert records["I"].fep_attempt_ids and not records["I"].helper_attempt_ids


@pytest.mark.parametrize("stage", ["prepared_only", "interrupted", "completed"])
def test_generated_helper_exposes_only_its_admitted_prefix(tmp_path, inputs, monkeypatch, stage):
    cfg = Config(properties={}, rbfe={"max_new_endpoints_per_generation": 1})
    mols = {**inputs["candidates"], "I": test_native.posed("Fc1ccc(Cl)cc1")}
    job = native.plan(
        **dict(inputs, parent_id="seed", candidates=mols, max_edges=2, config=cfg),
        excluded=[("seed", "C")],
    )
    assert job.paths == {"C": ("seed", "I", "C")}
    admitted = stage != "prepared_only"
    first = next(k for k, pair in job.calculations.items() if pair == ("seed", "I"))

    def execute(job, *, reserve, **kwargs):
        if admitted:
            reserve(job)
        if stage != "completed":
            raise BudgetStop("max_wall_hours")
        # I improves binding. The actual endpoint C is worse than the seed.
        return QCReport(
            tuple(
                Observation(k, a, b, -1.0 if k == first else -2.0, 0.1, "v1")
                for k, (a, b) in job.calculations.items()
            ),
            {},
        )

    monkeypatch.setattr(native, "execute", execute)
    runtime = SimpleNamespace(
        emit=lambda *a, **kw: None, check_rbfe=lambda *a, **kw: None, usage=dict
    )
    search = Search(tmp_path, cfg, runtime, inputs["parent"], (), None, inputs["receptor"], "v1")
    records = {
        k: GenerationRecord(
            Candidate(k, k, "seed", 1, k, mol), k, "batch", -7, fep_reason=job.rejected.get(k, "")
        )
        for k, mol in mols.items()
    }
    if stage == "completed":
        assert search._compute(job, 1, records)
        search.result = finish_generation(
            tmp_path, 1, records.values(), previous={}, fit=search._fit(), config=cfg
        )
    else:
        with pytest.raises(BudgetStop):
            search._compute(job, 1, records)
        search._snapshot(1, records)
    files = search.result.files[1]
    assert not rows(files["selected"]) and not search._admissible(records)
    assert search.db.count() == (2 if admitted else 0)
    assert search.counts_by_generation()[0]["fep_endpoints"] == int(admitted)
    executed = {r["pose_id"]: r for r in rows(files["fep"])}
    if not admitted:
        assert not executed
        return
    assert set(executed) == {"C", "I"}
    assert executed["C"]["fep_role"] == "endpoint"
    helper = executed["I"]
    assert helper["fep_executed"] == "1" and helper["fep_role"] == "intermediate_only"
    assert json.loads(helper["fep_attempt_ids"]) == [first]
    assert json.loads(helper["fep_path"]) == ["seed", "I"]
    if stage == "completed":
        assert helper["parent_qc"] == "unchecked"
        assert float(helper["ddg_vs_parent"]) == pytest.approx(-1)
    else:
        assert helper["fep_reason"] == "incomplete" and not helper["ddg_vs_parent"]
