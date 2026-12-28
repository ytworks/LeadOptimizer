"""Report only the outcomes of surviving plans in the CLI and generation CSVs."""

import pytest
from test_run import _invoke, _rows
from test_run import example as example  # noqa: PLC0414 - register the CLI fixture

from leadopt import search
from leadopt.adapters.native import NativePlan, PreparationError
from leadopt.adapters.results import QCReport
from leadopt.chemistry.generate import Proposal, canonical
from leadopt.network import Observation


@pytest.mark.parametrize("first", ["direct", "helper", "stop_before_admission"])
def test_unfunded_proposal_keeps_no_rejection_or_helper_role(example, monkeypatch, capsys, first):
    example.config.write_text(
        example.config.read_text()
        .replace("max_generations: 2", "max_generations: 1")
        .replace("max_new_endpoints_per_generation: 1", "max_new_endpoints_per_generation: 2")
        .replace("max_rbfe_edges_per_generation: 1", "max_rbfe_edges_per_generation: 2")
    )

    def generate(*args, **kwargs):
        for i, mol in enumerate((example.off_range, example.final), 1):
            yield Proposal(mol, canonical(mol), (), "replace", i)

    def plan(work, *, candidates, parent, excluded, **kwargs):
        c, d = candidates
        poses = {"seed": parent, **candidates}
        if excluded:
            poses["V"] = poses.pop(d)
            paths = {c: ("seed", "V", c)}
            rejected = {d: "allocation_limit"}
            edges = (("seed", "V"), ("V", c))
        elif first == "direct":
            paths = {k: ("seed", k) for k in candidates}
            rejected = {}
            edges = tuple(paths.values())
        else:
            paths = {c: ("seed", d, c)}
            rejected = {d: "intermediate_only"}
            edges = (("seed", d), (d, c))
        return NativePlan(
            work,
            tuple(paths),
            paths,
            edges,
            poses,
            rejected,
            dict(zip(("ab", "bc"), edges)),
            work.name,
        )

    def execute(job, *, reserve, protocol, **kwargs):
        if first == "stop_before_admission":
            raise search.BudgetStop("max_wall_hours")
        if "V" not in job.poses:
            raise PreparationError("one mapping failed")
        reserve(job)
        return QCReport(
            tuple(
                Observation(k, a, b, 0.2, 0.1, protocol) for k, (a, b) in job.calculations.items()
            ),
            {},
        )

    def issues(job):
        a, b = job.edges[0 if first == "direct" else 1]
        return ({"a": a, "b": b, "reason": "native_mapping_mismatch"},)

    monkeypatch.setattr(search, "generate", generate)
    monkeypatch.setattr(
        search, "shortlist", lambda group, **kw: [r.candidate.pose_id for r in group]
    )
    monkeypatch.setattr(search.native, "plan", plan)
    monkeypatch.setattr(search.native, "execute", execute)
    monkeypatch.setattr(search, "failed_mappings", issues)
    result = _invoke(example.argv, capsys)
    assert result["status"] == "completed"
    assert not any("Unresolved native preparation" in w for w in result["warnings"])
    folder = example.out / "generations/0001"
    c, d = _rows(folder / "all.csv")
    assert d["fep_reason"] == "shortlisted_not_run"
    assert d["fep_executed"] == "0" and not d["fep_role"]
    if first == "stop_before_admission":
        assert result["budget_used"]["rbfe_edges"] == 0
        assert not _rows(folder / "fep.csv")
    else:
        assert result["budget_used"]["rbfe_edges"] == 2
        assert _rows(folder / "fep.csv") == [c]
        if first == "direct":
            assert c["direct_mapping_reason"] == "native_mapping_mismatch"
