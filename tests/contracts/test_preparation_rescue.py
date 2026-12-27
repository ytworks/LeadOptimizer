"""An edge-specific native mismatch can still surface at the leg checks."""

import json
from types import SimpleNamespace

import pytest
import test_native

from leadopt.adapters import native
from leadopt.adapters.mapping_audit import MappingAudit
from leadopt.adapters.results import QCReport
from leadopt.config import Config
from leadopt.generation_csv import GenerationRecord
from leadopt.network import Observation
from leadopt.search import Search
from leadopt.selection import Candidate
from leadopt.state import write_json

inputs = test_native.inputs


class PassedProbe(MappingAudit):
    def __call__(self, folder):
        return []


@pytest.mark.parametrize("failure", ["mismatch", "unrelated", "changed", "unknown", "no_budget"])
def test_only_an_identified_mapping_failure_is_rerouted(inputs, failure, monkeypatch, tmp_path):
    cfg = Config(mapping={"hard_quality": 0.4})
    runtime = SimpleNamespace(
        usage=dict, emit=lambda *a, **k: None, check_rbfe=lambda *a, **k: None
    )
    audit = PassedProbe(runtime)
    s = Search(
        tmp_path, cfg, runtime, inputs["parent"], (), None, inputs["receptor"], "v", audit=audit
    )
    s.repair_remaining = 0
    c = Candidate("s", "C", "seed", 1, "L", inputs["candidates"]["C"])
    records = {"C": GenerationRecord(c, "C", "batch", -8)}
    s._bridge = lambda p, name, mol: test_native.posed("Fc1ccc(Cl)cc1")
    attempts = []

    def run(job, reserve, **kw):
        attempts.append(job.work)
        if len(attempts) == 1:
            assert job.paths["C"] == ("seed", "C")
            root = job.work / "map"
            manifest = json.loads((root / "common/manifest.json").read_text())
            (edge,) = manifest["edges"]
            error = "ValueError: cuFEP effective atom maps disagree between legs"
            failed = dict(
                edge, error=error if failure != "unrelated" else "RuntimeError: out of memory"
            )
            if failure == "unknown":
                failed["tag"] = "fake"
            (root / "cufep").mkdir()
            write_json(
                root / "cufep/report.json",
                {
                    "engine": "cufep",
                    "manifest_sha256": "stale" if failure == "changed" else job.manifest_sha256,
                    "prepared": [],
                    "pruned": [],
                    "failed": [failed],
                },
            )
            raise native.PreparationError("leg check")
        assert len(job.edges) == 2 and len(job.paths["C"]) == 3
        assert s.db.count() == 0
        reserve(job)
        return QCReport(
            tuple(Observation(k, a, b, -0.5, 0.1, "v") for k, (a, b) in job.calculations.items()),
            {},
        )

    monkeypatch.setattr(native, "execute", run)
    s._evaluate(
        1, {"seed": s.seed}, records, {"seed": ["C"]}, "wave", 1, 1 if failure == "no_budget" else 2
    )
    if failure == "mismatch":
        assert len(set(attempts)) == 2 and s.db.count() == 2
        assert not records["C"].fep_reason
        assert records["C"].direct_mapping_reason == "native_mapping_mismatch"
        assert any(e.get("stage") == "prepare" for e in audit.events)
    else:
        assert len(attempts) == 1 and s.db.count() == 0
        if failure != "no_budget":
            assert not audit.blocked
            assert records["C"].fep_reason == "preparation_rejected"
