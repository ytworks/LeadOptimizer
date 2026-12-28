"""Replay a rejected native route before CPU-only recovery of its replacement."""

from itertools import pairwise

import pytest
from fastmapper.fep import prepare
from rdkit import Chem
from test_preparation import FakeAdapter
from test_run import _invoke, _rows
from test_run import example as example  # noqa: PLC0414 - register the CLI fixture

from leadopt import runtime, search
from leadopt.adapters.mapping_audit import MappingAudit
from leadopt.adapters.native import execute as native_execute
from leadopt.adapters.native import plan as native_plan
from leadopt.adapters.results import QCReport
from leadopt.chemistry.generate import Proposal, canonical
from leadopt.network import Observation
from leadopt.state import write_json


def test_gpu_budget_allows_analysis_after_earlier_mapping_rejection(example, monkeypatch, capsys):
    # ejm_46 -> ejm_49 can use ejm_31 as a validated two-edge bridge.
    (helper,) = Chem.SDMolSupplier(str(example.sdf), removeHs=False)
    with Chem.SDWriter(str(example.sdf)) as writer:
        writer.write(example.final)
    example.config.write_text(
        example.config.read_text().replace(
            "max_rbfe_edges_per_generation: 1",
            "max_rbfe_edges_per_generation: 2\n  max_gpu_hours: 1",
        )
    )
    actions = []

    def generate(*args, **kwargs):
        yield Proposal(example.off_range, canonical(example.off_range), (), "replace", 1)

    def bridge(self, parent, name, mol):
        return helper if canonical(mol) == canonical(helper) else None

    class Rejected(FakeAdapter):
        def prepare(self, *args):
            actions.append("prepare_direct")
            raise ValueError("cuFEP effective atom maps disagree between legs")

    def execute(job, *, run, reserve, protocol, config):
        if len(job.edges) == 1:
            if not (job.work / "map/cufep/report.json").exists():
                prepare(job.work / "map", "cufep", adapter_class=Rejected)
            return native_execute(job, run=run, reserve=reserve, protocol=protocol, config=config)
        marker = job.work / "production.json"
        if not marker.exists():
            actions.append("launch_bridge")
            reserve(job)
            write_json(marker, {})
            run._account["gpu_hours"] = 1
            raise runtime.BudgetStop("max_gpu_hours")
        assert run.analysis_only.work == job.work
        run.check()
        actions.append("analyze_bridge")
        write_json(job.work / "analysis.json", {})
        (route,) = job.paths.values()
        forward = set(pairwise(route))
        return QCReport(
            tuple(
                Observation(k, a, b, -0.5 if (a, b) in forward else 0.5, 0.1, protocol)
                for k, (a, b) in job.calculations.items()
            ),
            {},
        )

    monkeypatch.setattr(search, "generate", generate)
    monkeypatch.setattr(search.Search, "_bridge", bridge)
    monkeypatch.setattr(MappingAudit, "__call__", lambda *_: [])
    monkeypatch.setattr(search.native, "plan", native_plan)
    monkeypatch.setattr(search.native, "execute", execute)
    first = _invoke(example.argv, capsys, expected=3)
    assert first["pending_rbfe"]["stage"] == "analysis"
    assert actions == ["prepare_direct", "launch_bridge"]
    monkeypatch.setattr(runtime.Runtime, "diagnose", lambda *_: pytest.fail("GPU probe"))
    monkeypatch.setattr(MappingAudit, "__call__", lambda *_: pytest.fail("repeated probe"))
    resume = [*example.argv, "--resume"]
    done = _invoke(resume, capsys)
    assert done["status"] == "completed" and done["stop_reason"] == "max_gpu_hours"
    assert "pending_rbfe" not in done and _invoke(resume, capsys) == done
    assert actions == ["prepare_direct", "launch_bridge", "analyze_bridge"]
    assert example.calls == {"dock": 1}
    for result in first, done:
        assert result["budget_used"]["rbfe_edges"] == 2
        assert result["budget_used"]["gpu_hours"] == 1
        assert result["budget_used"]["docking_evaluations"] == 2
    (row,) = _rows(example.out / "generations/0001/fep.csv")
    assert row["mapping_rescued"] == "1" and float(row["ddg_vs_parent"]) == pytest.approx(-1)
