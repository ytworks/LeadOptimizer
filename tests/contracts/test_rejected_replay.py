"""A failed preflight before an interrupted analysis is replayable without GPU time."""

import json

import pytest
import test_native
from fastmapper.fep import prepare
from test_preparation import FakeAdapter

from leadopt.adapters import native, replan
from leadopt.config import Config
from leadopt.generation_csv import GenerationRecord
from leadopt.runtime import BudgetStop, Runtime
from leadopt.search import Search
from leadopt.selection import Candidate
from leadopt.state import write_json

inputs = test_native.inputs


def _bundle(inputs, rejected=1):
    class Adapter(FakeAdapter):
        def prepare(self, tag, *args):
            if int(tag) <= rejected:
                raise ValueError("cuFEP effective atom maps disagree between legs")
            return super().prepare(tag, *args)

    poses = dict(inputs["candidates"], D=test_native.posed("Cc1ccc(F)cc1"))
    job = native.plan(
        **dict(
            inputs,
            parent_id="seed",
            candidates=poses,
            max_edges=2,
            config=Config(mapping={"intermediates": "off"}),
        )
    )
    assert len(job.edges) == 2
    report = prepare(job.work / "map", "cufep", adapter_class=Adapter)
    assert len(report["failed"]) == rejected
    return job


def _records(job):
    return {
        name: GenerationRecord(
            Candidate(name, name, "seed", 1, name, job.poses[name]), name, "batch", -7
        )
        for name in job.endpoints
    }


@pytest.mark.parametrize("rejected", [1, 2])
@pytest.mark.parametrize("cap", ["gpu", "wall"])
def test_prior_rejection_replays_below_md_start_budget(tmp_path, inputs, rejected, cap):
    job = _bundle(inputs, rejected)
    cfg = Config(budget={"max_gpu_hours": 1} if cap == "gpu" else {"max_wall_hours": 0.03})
    later = tmp_path / "later"
    later.mkdir()
    write_json(later / "production.json", {})
    pending = {"network": later.name, "generation": 1, "stage": "analysis"}
    with Runtime(tmp_path, cfg) as runtime:
        runtime._account["gpu_hours"] = 1.0
        runtime.pending_rbfe = pending.copy()
        runtime.replaying = True
        runtime.resume_analysis(later, 0)
        assert bool(runtime.analysis_only) == (cap == "gpu")
        search = Search(
            tmp_path, cfg, runtime, inputs["parent"], (), None, inputs["receptor"], "v1"
        )
        assert search._compute(job, 1, _records(job)) is False
        assert runtime.pending_rbfe == pending and runtime.replaying
        assert search.db.count() == 0
        assert runtime.usage()["gpu_hours"] == 1.0


def test_partial_failure_with_missing_charges_never_repeats_preflight(inputs):
    job = _bundle(inputs)
    root = job.work / "map"
    (root / "common/charges/cufep.json").unlink()
    evidence = root / "cufep/report.json"
    before = evidence.read_bytes()
    with pytest.raises(native.PreparationError):
        native.execute(
            job,
            config=inputs["config"],
            protocol="v1",
            run=lambda *a, **kw: pytest.fail("repeated preflight"),
            reserve=lambda *_: pytest.fail("reserved rejected network"),
        )
    assert evidence.read_bytes() == before


@pytest.mark.parametrize(
    "issue",
    ["missing", "bad_manifest", "unknown_edge", "empty_error", "malformed", "success", "admitted"],
)
def test_guards_still_apply_without_valid_rejection(tmp_path, inputs, issue):
    job = _bundle(inputs, 0 if issue == "success" else 1)
    report = job.work / "map/cufep/report.json"
    data = json.loads(report.read_text())
    if issue == "missing":
        report.unlink()
    elif issue == "malformed":
        report.write_text("{")
    elif issue == "unknown_edge":
        data["failed"][0]["tag"] = "unexpected"
        write_json(report, data)
    elif issue == "empty_error":
        data["failed"][0]["error"] = " "
        write_json(report, data)
    elif issue == "bad_manifest":
        data["manifest_sha256"] = "stale"
        write_json(report, data)
    cfg = Config(budget={"max_wall_hours": 0.03})
    with Runtime(tmp_path, cfg) as runtime:
        search = Search(
            tmp_path, cfg, runtime, inputs["parent"], (), None, inputs["receptor"], "v1"
        )
        if issue == "admitted":
            search.db.reserve(1, job, "v1")
        with pytest.raises(BudgetStop, match="max_wall_hours"):
            search._compute(job, 1, _records(job))
        assert search.db.count() == (2 if issue == "admitted" else 0)


@pytest.mark.parametrize(
    "marker",
    [
        "launch.json",
        "production.json",
        "partial.json",
        "analysis.json",
        "map/cufep/runs/0001/summary.json",
    ],
)
def test_native_evidence_cannot_override_launch_or_publication(inputs, marker):
    job = _bundle(inputs)
    (job.work / marker).parent.mkdir(parents=True, exist_ok=True)
    write_json(job.work / marker, {})
    assert not replan.recorded_rejection(job)


@pytest.mark.parametrize("invalid", [[], {"prepared": "bogus", "failed": []}])
def test_invalid_report_cannot_trigger_charge_recovery(inputs, invalid):
    job = _bundle(inputs, rejected=2)
    write_json(job.work / "map/cufep/report.json", invalid)
    with pytest.raises(ValueError):
        native.execute(
            job,
            config=inputs["config"],
            protocol="v1",
            run=lambda *a, **kw: pytest.fail("repeated preflight"),
            reserve=lambda *_: pytest.fail("reserved rejected network"),
        )
