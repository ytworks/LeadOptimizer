"""A native mismatch may be solved with a QC-passing prefix and one new edge."""

import json
from types import SimpleNamespace

import pytest
import test_cycle_verification
import test_native
from test_native import posed

from leadopt.adapters import native
from leadopt.adapters.mapping_audit import MappingAudit
from leadopt.adapters.results import QCReport
from leadopt.config import Config
from leadopt.generation import finish_generation
from leadopt.generation_csv import GenerationRecord
from leadopt.network import Observation
from leadopt.search import Parent, Search
from leadopt.selection import Candidate

inputs = test_native.inputs
held = test_cycle_verification.held


class Audit(MappingAudit):
    def __init__(self, reject):
        super().__init__(None)
        self.reject = reject
        self.probed = []

    def __call__(self, folder):
        data = json.loads((folder / "common/manifest.json").read_text())
        failures = []
        for edge in data["edges"]:
            a, b = [data["ligands"][edge[k]]["id"] for k in ("a", "b")]
            pair = frozenset((a, b))
            assert pair not in self.probed
            self.probed.append(pair)
            if pair in self.reject:
                failures.append({"a": a, "b": b, "reason": "element_mismatch"})
        return failures


@pytest.mark.parametrize(
    "case,edges",
    [
        ("one_edge", 1),
        ("blocked", 1),
        ("virtual", 2),
        ("lower_priority", 1),
        ("rejected_anchor", 1),
    ],
)
def test_strong_direct_fails_native_check_but_one_paid_link_is_enough(
    tmp_path, inputs, monkeypatch, case, edges
):
    direct = frozenset(("C", "P"))
    audit = Audit({direct})
    probes = []
    if case == "blocked":
        audit.blocked.add(direct)
    else:
        probes.append(direct)
    runner = SimpleNamespace(emit=lambda *a, **k: None, check_rbfe=lambda *a, **k: None, usage=dict)
    seed = posed("Fc1ccc(Cl)cc1")
    parent = Parent("P", inputs["parent"], (), "L")
    child = Candidate("S", "C", "P", 2, "L", inputs["candidates"]["C"])
    records = {"C": GenerationRecord(child, "C", "batch", -8.0)}
    if case == "lower_priority":
        low = Candidate("T", "D", "P", 2, "L", posed("Cc1ccc(F)cc1"))
        records["D"] = GenerationRecord(low, "D", "batch", -7.0)
    config = Config(mapping={"hard_quality": 0.4})
    search = Search(tmp_path, config, runner, seed, (), None, inputs["receptor"], "v", audit=audit)
    search._bridge = lambda *args: pytest.fail("unnecessary virtual intermediate")
    search.poses = {"seed": seed, "P": parent.mol}
    search.observations = [Observation("prior", "seed", "P", -0.8, 0.2, "v")]
    search.repair_remaining = 0
    if case == "rejected_anchor":
        search.poses["A"] = posed("Brc1ccc(Cl)cc1")
        search.observations.append(Observation("branch", "seed", "A", -0.2, 0.1, "v"))
        # A and seed have equal FastMapper quality. A wins the ID tie-break.
        pair = frozenset(("A", "C"))
        audit.reject.add(pair)
        probes.append(pair)

    def execute(job, *, reserve, **kwargs):
        assert job.paths == {"C": ("seed", "C")}
        reserve(job)
        (calc,) = job.calculations
        return QCReport((Observation(calc, "seed", "C", -1.3, 0.1, "v"),), {})

    monkeypatch.setattr(native, "execute", execute)
    search._evaluate(2, {"P": parent}, records, {"P": list(records)}, "first", 1, edges)
    assert search.db.count() == 1
    assert records["C"].candidate.parent_pose_id == "P"
    assert records["C"].fep_path == ("P", "seed", "C")
    assert records["C"].reused_ids == ("prior",)
    assert search._fit().contrast("P", "C").ddg == pytest.approx(-0.5)
    assert audit.probed == probes + [frozenset(("seed", "C"))]


def test_unmeasured_parent_preserves_rejected_seed_edge_after_paid_anchor_rescue(
    tmp_path, inputs, monkeypatch
):
    direct = frozenset(("seed", "C"))
    audit = Audit({direct})
    runner = SimpleNamespace(emit=lambda *a, **k: None, check_rbfe=lambda *a, **k: None, usage=dict)
    config = Config(schema_version=2, properties={}, mapping={"hard_quality": 0.4})
    search = Search(
        tmp_path, config, runner, inputs["parent"], (), None, inputs["receptor"], "v", audit=audit
    )
    parent = Parent("P", posed("Cc1ccc(F)cc1"), (), "L")
    child = Candidate("S", "C", "P", 2, "L", inputs["candidates"]["C"])
    records = {"C": GenerationRecord(child, "C", "batch", -8.0, control_score=-7.0)}
    search.poses = {"seed": search.seed.mol, "A": posed("Fc1ccc(Cl)cc1")}
    search.observations = [Observation("prior", "seed", "A", -0.8, 0.2, "v")]
    search.repair_remaining = 0

    def execute(job, *, reserve, **kwargs):
        assert job.paths == {"C": ("A", "C")}
        reserve(job)
        (calc,) = job.calculations
        return QCReport((Observation(calc, "A", "C", -0.5, 0.1, "v"),), {})

    monkeypatch.setattr(native, "execute", execute)
    search._evaluate(2, {"P": parent}, records, {"P": ["C"]}, "first", 1, 1)
    assert audit.probed == [direct, frozenset(("A", "C"))]
    assert search.db.count() == 1
    assert records["C"].fep_path == ("seed", "A", "C")
    assert records["C"].direct_mapping_reason == "element_mismatch"
    result = finish_generation(
        tmp_path, 2, records.values(), previous={1: ()}, fit=search._fit(), config=config
    )
    from test_generation_csv import rows

    (row,) = rows(result.files[2]["fep"])
    assert row["parent_pose_id"] == "P" and row["fep_origin"] == "A"
    assert row["mapping_rescued"] == "0" and row["ddg_vs_parent"] == ""
    assert float(row["ddg_vs_seed"]) == pytest.approx(-1.3)


@pytest.mark.parametrize("blocked", [False, True])
def test_recheck_avoids_a_blocked_comparison_edge_and_uses_an_independent_anchor(
    held, monkeypatch, blocked
):
    search, records, _ = held
    search.poses["seed"] = posed("Brc1ccc(Cl)cc1")
    search.seed.mol = search.poses["seed"]
    direct = frozenset(("C", "seed"))
    search.audit = Audit({direct})
    if blocked:
        search.audit.blocked.add(direct)

    def execute(job, *, reserve, **kwargs):
        assert job.paths == {"C": ("B", "C")}
        reserve(job)
        (calc,) = job.calculations
        return QCReport((Observation(calc, "B", "C", -0.8, 0.1, "v"),), {})

    monkeypatch.setattr(native, "execute", execute)
    search._verify_cycles(1, records, 7)
    assert records["C"].fep_path == ("seed", "B", "C")
    assert search.db.count() == 6
    assert search.audit.probed == ([] if blocked else [direct]) + [frozenset(("B", "C"))]
