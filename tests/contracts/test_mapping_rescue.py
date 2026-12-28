"""A failed native correspondence can disconnect an otherwise strong direct edge."""

import json

import pytest
import test_native
from rdkit import Chem
from test_native import posed

from leadopt.adapters import native
from leadopt.config import Config

inputs = test_native.inputs


def reject_direct(folder):
    man = json.loads((folder / "common/manifest.json").read_text())
    failed = []
    for e in man["edges"]:
        a, b = [man["ligands"][e[k]]["id"] for k in ("a", "b")]
        if {a, b} == {"P", "C"}:
            failed.append(
                {"a": a, "b": b, "reason": "element_mismatch", "differences": [{"a": 1, "b": 4}]}
            )
    return failed


def setup(inputs):
    return dict(
        inputs,
        max_edges=2,
        candidates={**inputs["candidates"], "I": posed("Fc1ccc(Cl)cc1")},
        config=Config(),
        audit=reject_direct,
    )


def test_repair_uses_accepted_later_pose_and_counts_shared_edge_once(inputs):
    kwargs = setup(inputs)
    job = native.plan(**kwargs)
    assert job.paths == {"C": ("P", "I", "C"), "I": ("P", "I")}
    assert len(job.edges) == 2
    assert all(set(pair) != {"P", "C"} for pair in job.edges)
    assert native.plan(**dict(kwargs, audit=lambda *a: pytest.fail("new probe"))).paths == job.paths
    with pytest.raises(ValueError, match="inputs changed"):
        native.plan(**dict(kwargs, max_edges=1))


def test_single_endpoint_does_not_promote_helper(inputs):
    job = native.plan(**setup(inputs), max_endpoints=1)
    assert job.paths == {"C": ("P", "I", "C")}
    assert job.endpoints == ("C",)


def test_one_edge_never_attempts_a_two_edge_bridge(inputs):
    job = native.plan(**dict(setup(inputs), max_edges=1))
    assert job.paths == {"I": ("P", "I")}
    assert job.rejected["C"] == "insufficient_path_budget"


def test_virtual_repair_does_not_restore_high_scoring_incompatible_direct(inputs):
    called = []

    def dock(name, mol):
        called.append(name)
        text = Chem.MolToSmiles(mol)
        return posed(text) if text == "Fc1ccc(Cl)cc1" else None

    job = native.plan(
        **dict(inputs, max_edges=2, intermediate_pose=dock, config=Config(), audit=reject_direct)
    )
    assert len(job.paths["C"]) == 3 and job.paths["C"][1] in called
    assert len(called) == len(set(called))


def test_incompatible_direct_can_leave_no_plan(inputs):
    assert native.plan(**inputs, audit=reject_direct) is None


@pytest.mark.parametrize("mode", ["off", "bridge", "auto"])
def test_existing_shortlist_link_does_not_require_a_generated_suggestion(inputs, mode):
    args = setup(inputs)
    args["candidates"]["I"] = posed("Oc1ccc(Cl)cc1")
    args["config"] = Config(mapping={"intermediates": mode, "hard_quality": 0.4})
    args["intermediate_pose"] = lambda *_: pytest.fail("unnecessary docking")
    job = native.plan(**args)
    assert job.paths == {"C": ("P", "I", "C"), "I": ("P", "I")}


@pytest.mark.parametrize("tamper", ["mapping_failures", "rejected", "mapping_evidence_sha256"])
def test_do_not_reuse_altered_probe_results(inputs, tamper):
    args = dict(inputs, audit=reject_direct)
    assert native.plan(**args) is None
    path = inputs["work"] / "map/leadopt-plan.json"
    data = json.loads(path.read_text())
    data.pop(tamper, None)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="evidence"):
        native.plan(**args)
