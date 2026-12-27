"""A docked proposal can supply a bridge without consuming an endpoint slot."""

import json
from types import SimpleNamespace

import pytest
import test_native
from test_generation_csv import rows

from leadopt.adapters import native
from leadopt.adapters.results import QCReport
from leadopt.config import Config
from leadopt.generation import finish_generation
from leadopt.generation_csv import GenerationRecord
from leadopt.network import Observation
from leadopt.runtime import BudgetStop
from leadopt.search import Search
from leadopt.selection import Candidate

inputs = test_native.inputs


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
