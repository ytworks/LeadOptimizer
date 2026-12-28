"""Exercise the real CLI, generation barriers, ledgers and publication on CPU."""

import csv
import json
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem

from leadopt import cli, receptor, runtime, search
from leadopt.adapters.ankyra import PoseResult, SelectedPose
from leadopt.adapters.native import NativePlan
from leadopt.adapters.results import QCReport
from leadopt.chemistry.generate import Proposal, canonical
from leadopt.network import Observation
from leadopt.state import key


def _rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _invoke(argv, capsys, expected=0):
    code = cli.main(argv)
    captured = capsys.readouterr()
    assert code == expected, (captured.out, captured.err)
    assert len(captured.out.splitlines()) == 1
    return json.loads(captured.out)


@pytest.fixture
def example(tmp_path, monkeypatch):
    records = Chem.SDMolSupplier(
        str(Path(__file__).parents[1] / "fixtures/tyk2/ligands.sdf"), removeHs=False
    )
    seed, final, off_range = records[0], records[1], records[2]
    other = Chem.Mol(seed)
    next(a for a in other.GetAtoms() if a.GetSymbol() == "Cl").SetAtomicNum(9)
    protein, sdf, yaml = (tmp_path / path for path in ("protein.pdb", "seed.sdf", "limits.yaml"))
    protein.write_text(
        "ATOM      1  CA  ALA A   1      -4.000  26.000 -22.000  1.00  0.00           C  \nEND\n"
    )
    with Chem.SDWriter(str(sdf)) as writer:
        writer.write(seed)
    yaml.write_text(
        """\
schema_version: 1
search:
  max_generations: 2
  parents_per_generation: 1
  max_resamples_without_promotion: 0
generation:
  proposals_per_generation: 2
  proposals_per_parent: 2
mapping:
  intermediates: bridge
rbfe:
  max_new_endpoints_per_generation: 1
  reserved_repair_edges_per_generation: 0
budget:
  max_docking_evaluations: 5
  max_rbfe_edges_per_generation: 1
  max_rbfe_edges_total: 2
"""
    )
    out = tmp_path / "out"
    argv = [
        "run",
        "--protein",
        str(protein),
        "--ligand",
        str(sdf),
        "--config",
        str(yaml),
        "--out",
        str(out),
        "--json",
    ]
    calls = Counter()

    def diagnose(self):
        return {"backend": "cupotential", "docking": "unidock2", "gpu_uuids": ["GPU-test"]}

    def prepare(path, destination, ligand, run):
        info = receptor.inspect_receptor(path, ligand)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
        return {"input": info, "prepared": info, "native": {}, "warnings": []}

    def generate(parent, *, limit, **kwargs):
        if canonical(parent) == canonical(seed):
            proposals = [off_range, other]
        else:
            assert canonical(parent) == canonical(off_range)
            proposals = [final]
        for i, mol in enumerate(proposals[:limit], 1):
            yield Proposal(mol, canonical(mol), (), f"replace:{i}", i)

    def dock(work, *, parent_id, parent, candidates, **kwargs):
        calls["dock"] += 1
        result = {}
        for i, (name, mol) in enumerate({parent_id: parent, **candidates}.items()):
            if canonical(mol) == canonical(other):
                result[name] = PoseResult(None, ("receptor_clash",))
                continue
            pose = SelectedPose(
                name,
                parent_id,
                work / f"{name}.sdf",
                0,
                0,
                work / "shared.sdf",
                i,
                -7.0 if name == parent_id else -8.0,
                mol,
            )
            result[name] = PoseResult(pose, ())
        return result

    def plan(work, *, parent_id, parent, candidates, **kwargs):
        (endpoint,) = candidates
        edge = (parent_id, endpoint)
        return NativePlan(
            work,
            (endpoint,),
            {endpoint: edge},
            (edge,),
            {parent_id: parent, **candidates},
            {},
            {f"edge-{endpoint}": edge},
            key(edge),
        )

    def execute(job, *, protocol, reserve, **kwargs):
        reserve(job)
        calls["execute"] += 1
        ((calc, (a, b)),) = job.calculations.items()
        ddg, se = (-0.8, 0.2) if a == "seed" else (-0.5, 0.1)
        return QCReport((Observation(calc, a, b, ddg, se, protocol),), {})

    monkeypatch.setattr(runtime.Runtime, "diagnose", diagnose)
    monkeypatch.setattr(cli, "prepare_receptor", prepare)
    monkeypatch.setattr(search, "generate", generate)
    monkeypatch.setattr(search.docking, "dock_batch", dock)
    monkeypatch.setattr(search.native, "plan", plan)
    monkeypatch.setattr(search.native, "execute", execute)
    return SimpleNamespace(
        argv=argv, out=out, calls=calls, config=yaml, sdf=sdf, final=final, off_range=off_range
    )


def test_two_generations_preserve_off_range_template_and_resume_once(example, capsys):
    result = _invoke(example.argv, capsys)
    out = example.out
    assert result["generations_completed"] == 2
    assert result["n_final"] == 1
    assert result["budget_used"]["docking_evaluations"] == 5
    assert result["budget_used"]["rbfe_edges"] == 2
    assert result["run_id"] == json.loads((out / "summary.json").read_text())["run_id"]
    assert len(_rows(out / "edges.csv")) == 2
    first = out / "generations" / "0001"
    second = out / "generations" / "0002"
    promoted, rejected = _rows(first / "all.csv")
    assert _rows(first / "selected.csv") == _rows(first / "fep.csv") == [promoted]
    assert promoted["smiles"] == canonical(example.off_range)
    assert promoted["is_template"] == "1" and promoted["is_final"] == "0"
    assert float(promoted["clogp"]) > 4.5
    assert rejected["docking_reason"] == "receptor_clash"
    assert rejected["fep_executed"] == "0" and rejected["ddg_vs_parent"] == ""
    (child,) = _rows(second / "fep.csv")
    assert _rows(out / "compounds.csv") == [promoted, rejected, child]
    assert child["parent_pose_id"] == promoted["pose_id"]
    assert child["lineage"] == promoted["lineage"]
    assert float(child["ddg_vs_parent"]) == pytest.approx(-0.5)
    assert float(child["ddg_vs_seed"]) == pytest.approx(-1.3)
    assert float(child["se_vs_seed"]) == pytest.approx(0.05**0.5)
    (ranked,) = _rows(out / "final.csv")
    (pose,) = Chem.SDMolSupplier(str(out / "final.sdf"), removeHs=False)
    assert ranked["pose_id"] == pose.GetProp("pose_id") == child["pose_id"]
    assert canonical(pose) == canonical(example.final)
    assert not pose.HasProp("r_exp_dg")
    np.testing.assert_allclose(
        pose.GetConformer().GetPositions(), example.final.GetConformer().GetPositions(), atol=1e-4
    )
    assert example.calls == {"dock": 2, "execute": 2}
    resumed = _invoke([*example.argv, "--resume"], capsys)
    assert resumed["run_id"] == result["run_id"]
    assert resumed["n_final"] == 1
    assert example.calls == {"dock": 2, "execute": 2}


def test_auto_reuses_the_seed_for_a_weak_edge_but_preserves_the_generating_parent(example, capsys):
    example.config.write_text(
        example.config.read_text().replace("intermediates: bridge", "intermediates: auto")
    )
    result = _invoke(example.argv, capsys)
    assert result["budget_used"]["rbfe_edges"] == 2
    parent, _, child = _rows(example.out / "compounds.csv")
    assert child["parent_pose_id"] == parent["pose_id"]
    assert json.loads(child["fep_path"]) == [parent["pose_id"], "seed", child["pose_id"]]
    assert child["fep_reused_ids"] == parent["fep_attempt_ids"]
    assert float(child["ddg_vs_parent"]) == pytest.approx(0.0)
    assert float(child["ddg_vs_seed"]) == pytest.approx(-0.8)


def test_changed_constraints_cannot_reuse_finished_run(example, capsys):
    _invoke(example.argv, capsys)
    previous = (example.out / "final.csv").read_bytes()
    example.config.write_text(example.config.read_text() + "seed: 43\n")
    _invoke([*example.argv, "--resume"], capsys, expected=2)
    assert (example.out / "final.csv").read_bytes() == previous
    assert example.calls == {"dock": 2, "execute": 2}


def test_shortlisted_but_unfunded_pose_keeps_its_own_reason(example, monkeypatch, capsys):
    example.config.write_text(
        example.config.read_text().replace("max_generations: 2", "max_generations: 1")
    )
    original = search.native.plan

    def generate(*args, **kwargs):
        for i, mol in enumerate((example.off_range, example.final), 1):
            yield Proposal(mol, canonical(mol), (), f"replace:{i}", i)

    def first_only(work, *, candidates, max_endpoints, **kwargs):
        assert len(candidates) == 2 and max_endpoints == 1
        first = next(iter(candidates))
        return original(work, candidates={first: candidates[first]}, **kwargs)

    monkeypatch.setattr(search, "generate", generate)
    monkeypatch.setattr(search.native, "plan", first_only)
    _invoke(example.argv, capsys)
    directory = example.out / "generations/0001"
    rows = _rows(directory / "all.csv")
    assert rows == _rows(example.out / "compounds.csv")
    (skipped,) = [row for row in rows if row["fep_executed"] == "0"]
    assert skipped["docking_score"] and skipped["fep_reason"] == "shortlisted_not_run"
    assert _rows(directory / "fep.csv") == [row for row in rows if row["fep_executed"] == "1"]


def test_multiple_seed_records_fail_before_dispatch(example, capsys):
    example.sdf.write_bytes(example.sdf.read_bytes() * 2)
    _invoke(example.argv, capsys, expected=2)
    assert not example.calls


def test_truncated_generation_is_a_normal_empty_result(example, capsys):
    config = example.config.read_text()
    example.config.write_text(
        config.replace("max_docking_evaluations: 5", "max_docking_evaluations: 2")
    )
    result = _invoke(example.argv, capsys)
    assert result["stop_reason"] == "max_docking_evaluations"
    assert result["budget_used"]["docking_evaluations"] == 2
    assert result["budget_used"]["rbfe_edges"] == 1
    assert result["best"] is None and result["n_final"] == 0
    assert len(_rows(example.out / "compounds.csv")) == 1
    assert _rows(example.out / "final.csv") == []
    assert (example.out / "final.sdf").read_bytes() == b""
    assert example.calls == {"dock": 1, "execute": 1}


def test_failed_md_stays_charged_and_cannot_promote(example, monkeypatch, capsys):
    def fail(job, *, reserve, **kwargs):
        reserve(job)
        raise subprocess.CalledProcessError(1, ["./run.sh"])

    monkeypatch.setattr(search.native, "execute", fail)
    result = _invoke(example.argv, capsys, expected=3)
    assert result["n_final"] == 0 and result["best"] is None
    assert result["budget_used"]["rbfe_edges"] == 1
    (edge,) = _rows(example.out / "edges.csv")
    assert edge["reason"] == "execution_failed"
    assert _rows(example.out / "templates.csv") == []


def test_deadline_before_admission_does_not_charge_md(example, capsys):
    example.config.write_text(
        example.config.read_text().replace("budget:", "budget:\n  max_gpu_hours: 0.01")
    )
    result = _invoke(example.argv, capsys)
    assert result["stop_reason"] == "max_gpu_hours"
    assert result["budget_used"]["rbfe_edges"] == 0
    assert not example.calls["execute"]
    assert result["generations_completed"] == 0
    pending, rejected = _rows(example.out / "generations/0001/all.csv")
    assert pending["fep_executed"] == "0" and pending["fep_reason"] == "not_admitted"
    assert pending["docking_score"] and not pending["fep_attempt_ids"]
    assert rejected["docking_reason"] == "receptor_clash"
    assert _rows(example.out / "generations/0001/fep.csv") == []
    assert _rows(example.out / "edges.csv") == []


def test_deadline_during_md_preserves_charged_endpoint_without_promotion(
    example, monkeypatch, capsys
):
    def expire(job, *, reserve, **kwargs):
        reserve(job)
        raise runtime.BudgetStop("max_wall_hours")

    monkeypatch.setattr(search.native, "execute", expire)
    result = _invoke(example.argv, capsys, expected=3)
    assert result["status"] == "partial"
    assert result["stop_reason"] == "max_wall_hours" and result["generations_completed"] == 0
    assert result["budget_used"]["rbfe_edges"] == 1
    (edge,) = _rows(example.out / "edges.csv")
    (attempted,) = _rows(example.out / "generations/0001/fep.csv")
    assert json.loads(attempted["fep_attempt_ids"]) == [edge["calculation_id"]]
    assert attempted["fep_executed"] == "1"
    assert attempted["fep_reason"] == edge["reason"] == "incomplete"
    assert attempted["ddg_vs_parent"] == attempted["se_vs_parent"] == ""
    assert attempted["is_template"] == attempted["is_final"] == "0"
    assert _rows(example.out / "generations/0001/selected.csv") == []
    assert len(_rows(example.out / "compounds.csv")) == 2


def test_interrupted_second_generation_keeps_history_and_resumes(example, monkeypatch, capsys):
    execute = search.native.execute

    def interrupt(job, *, reserve, **kwargs):
        if job.edges[0][0] == "seed":
            return execute(job, reserve=reserve, **kwargs)
        reserve(job)
        raise KeyboardInterrupt

    monkeypatch.setattr(search.native, "execute", interrupt)
    result = _invoke(example.argv, capsys, expected=3)
    assert result["status"] == "interrupted" and result["generations_completed"] == 1
    assert result["budget_used"]["rbfe_edges"] == 2
    promoted, _, pending = _rows(example.out / "compounds.csv")
    assert promoted["is_template"] == "1" and pending["parent_pose_id"] == promoted["pose_id"]
    assert pending["fep_reason"] == "incomplete" and not pending["ddg_vs_seed"]
    assert _rows(example.out / "generations/0002/fep.csv") == [pending]
    assert _rows(example.out / "templates.csv") == [promoted]
    monkeypatch.setattr(search.native, "execute", execute)
    resumed = _invoke([*example.argv, "--resume"], capsys)
    assert resumed["budget_used"]["rbfe_edges"] == 2 and resumed["n_final"] == 1
    assert example.calls["dock"] == 2
    assert len(_rows(example.out / "compounds.csv")) == 3


def test_interrupt_in_next_docking_batch_retains_both_proposals(example, monkeypatch, capsys):
    example.config.write_text(
        example.config.read_text() + "docking: {max_candidates_per_parent: 1}\n"
    )
    dock = search.docking.dock_batch

    def interrupt(*args, **kwargs):
        if example.calls["dock"]:
            raise KeyboardInterrupt
        return dock(*args, **kwargs)

    monkeypatch.setattr(search.docking, "dock_batch", interrupt)
    result = _invoke(example.argv, capsys, expected=3)
    assert result["budget_used"]["rbfe_edges"] == 0
    complete, pending = _rows(example.out / "generations/0001/all.csv")
    assert complete["docking_score"] and complete["pose_id"]
    assert pending["docking_reason"] == "docking_incomplete"
    assert pending["docking_score"] == pending["pose_id"] == ""
    assert _rows(example.out / "compounds.csv") == [complete, pending]


def test_native_report_with_execution_error_marks_partial(example, monkeypatch, capsys):
    def incomplete(job, *, reserve, **kwargs):
        reserve(job)
        return SimpleNamespace(
            observations=(),
            rejected={k: ("execution_failed",) for k in job.calculations},
            execution_error="cuFEP exited with incomplete results",
        )

    monkeypatch.setattr(search.native, "execute", incomplete)
    result = _invoke(example.argv, capsys, expected=3)
    assert result["status"] == "partial"
    assert "cuFEP exited with incomplete results" in result["warnings"]
    assert result["n_final"] == 0


@pytest.mark.parametrize("still_fails", [False, True])
def test_partial_preparation_only_replans_complete_paths_once(
    example, monkeypatch, capsys, still_fails
):
    execute = search.native.execute
    attempts = []
    example.config.write_text(
        example.config.read_text().replace("max_generations: 2", "max_generations: 1")
    )

    def reject_bundle(job, **kwargs):
        attempts.append(job.work)
        if len(attempts) == 1 or still_fails:
            raise search.native.PreparationError("partial native graph")
        return execute(job, **kwargs)

    monkeypatch.setattr(search.native, "execute", reject_bundle)
    monkeypatch.setattr(search, "surviving_endpoints", lambda job: job.endpoints, raising=False)
    result = _invoke(example.argv, capsys, expected=3 if still_fails else 0)
    assert len(set(attempts)) == len(attempts) == 2
    assert result["budget_used"]["rbfe_edges"] == int(not still_fails)
    assert len(_rows(example.out / "generations/0001/fep.csv")) == int(not still_fails)
    if still_fails:
        assert any("preparation" in item.lower() for item in result["warnings"])


def test_native_output_error_retains_charged_endpoint_and_no_promotion(
    example, monkeypatch, capsys
):
    def bad_report(job, *, reserve, **kwargs):
        reserve(job)
        raise ValueError("invalid native summary")

    monkeypatch.setattr(search.native, "execute", bad_report)
    result = _invoke(example.argv, capsys, expected=3)
    assert result["status"] == "partial" and result["n_final"] == 0
    assert result["budget_used"]["rbfe_edges"] == 1
    assert any("invalid native summary" in warning for warning in result["warnings"])
    (edge,) = _rows(example.out / "edges.csv")
    (row,) = _rows(example.out / "generations/0001/fep.csv")
    assert row["fep_reason"] == edge["reason"] == "execution_failed"
    assert row["selected"] == "0" and row["ddg_vs_seed"] == ""


def test_failed_command_before_reservation_never_creates_fake_execution(
    example, monkeypatch, capsys
):
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["fastmapper-fep", "prepare"])

    monkeypatch.setattr(search.native, "execute", fail)
    result = _invoke(example.argv, capsys, expected=3)
    assert result["budget_used"]["rbfe_edges"] == 0
    assert not _rows(example.out / "edges.csv")
    assert not _rows(example.out / "generations/0001/fep.csv")
    assert _rows(example.out / "compounds.csv")[0]["fep_reason"] == "preparation_rejected"


def test_verification_allowance_is_shared_across_parents_and_waves(tmp_path, monkeypatch):
    plans = []

    def plan(work, *, parent_id, candidates, max_closures, max_edges, **kwargs):
        endpoint = next(iter(candidates))
        plans.append((parent_id, max_closures))
        cost = 2 if max_closures and max_edges >= 2 else 1
        return SimpleNamespace(endpoints=(endpoint,), edges=range(cost), rejected={})

    monkeypatch.setattr(search.native, "plan", plan)
    controller = object.__new__(search.Search)
    controller.out = tmp_path
    controller.config = SimpleNamespace(schema_version=1)
    controller.receptor = None
    controller.repair_remaining = 2
    controller.observations = []
    controller._compute = lambda *args: True
    parents = dict.fromkeys("AB", SimpleNamespace(mol=None))
    records = dict.fromkeys("XYZ", SimpleNamespace(candidate=SimpleNamespace(mol=None)))
    queues = {"A": ["X"], "B": ["Y"]}
    controller._evaluate(1, parents, records, queues, "first", 2, 4)
    controller._evaluate(1, parents, records, {"A": ["Z"], "B": []}, "next", 1, 1)
    assert plans == [("A", 1), ("B", 1), ("A", 0)]


def test_generation_counts_separate_generated_proposals_from_executed_edges(example, capsys):
    summary = _invoke(example.argv, capsys)
    first, second = summary["generations"]
    assert first == {
        "generation": 1,
        "completed": True,
        "generated": 2,
        "predock_filtered": 0,
        "filter_reasons": {},
        "docking_accepted": 1,
        "fep_endpoints": 1,
        "new_edges": 1,
        "qc_passed_edges": 1,
        "templates": 1,
        "finals": 0,
        "direct_edge_difference_vs_all": 1,
    }
    assert second["direct_edge_difference_vs_all"] == 0
    assert second["finals"] == summary["n_final"] == 1
    assert (
        sum(g["new_edges"] for g in summary["generations"]) == summary["budget_used"]["rbfe_edges"]
    )


def test_generation_records_explain_the_route_and_historical_promotion(example, capsys):
    _invoke(example.argv, capsys)
    parent, rejected, child = _rows(example.out / "compounds.csv")
    assert parent["generator"] == "rdkit_local" and parent["edit_site"] == "replace:1"
    assert json.loads(child["fep_path"]) == [parent["pose_id"], child["pose_id"]]
    assert float(parent["promotion_ddg_vs_parent"]) == pytest.approx(-0.8)
    assert float(parent["promotion_se_vs_parent"]) == pytest.approx(0.2)
    assert rejected["promotion_ddg_vs_parent"] == rejected["fep_path"] == ""
    graph = json.loads((example.out / "lineage.json").read_text())
    assert graph["proposals"][-1]["fep_path"] == json.loads(child["fep_path"])


@pytest.mark.parametrize("transient", [True, False])
def test_failed_docking_keeps_every_proposal_and_never_retries_permanent_failures(
    example, monkeypatch, capsys, transient
):
    attempts = []

    def fail(work, **kwargs):
        attempts.append(work)
        raise subprocess.CalledProcessError(137 if transient else 2, ["unidock2"], stderr="failure")

    monkeypatch.setattr(search.docking, "dock_batch", fail)
    example.config.write_text(
        example.config.read_text().replace(
            "max_docking_evaluations: 5", "max_docking_evaluations: 6"
        )
    )
    result = _invoke(example.argv, capsys, expected=1)
    assert len(attempts) == len(set(attempts)) == (2 if transient else 1)
    assert result["budget_used"]["docking_evaluations"] == 3 * len(attempts)
    assert result["budget_used"]["rbfe_edges"] == 0
    rows = _rows(example.out / "generations/0001/all.csv")
    assert len(rows) == 2 and rows == _rows(example.out / "compounds.csv")
    assert all(row["smiles"] and row["mw"] and not row["docking_score"] for row in rows)
    expected_reason = "docking_retry_exhausted" if transient else "docking_process_failed"
    assert all(row["docking_reason"] == expected_reason for row in rows)
    assert not _rows(example.out / "generations/0001/selected.csv")
    assert not _rows(example.out / "generations/0001/fep.csv")
    _invoke([*example.argv, "--resume"], capsys, expected=1)
    assert len(attempts) == (2 if transient else 1)


def test_no_native_preflight_when_even_the_shutdown_margin_exceeds_budget(
    example, monkeypatch, capsys
):
    example.config.write_text(
        example.config.read_text().replace("budget:", "budget:\n  max_gpu_hours: 0.01")
    )

    def waste(*a, **kwargs):
        pytest.fail("Native preparation started without enough time for production")

    monkeypatch.setattr(search.native, "execute", waste)
    result = _invoke(example.argv, capsys)
    assert result["stop_reason"] == "max_gpu_hours"
    assert result["budget_used"]["rbfe_edges"] == 0


def test_no_charge_if_gpu_budget_expires_before_docking_admission(example, monkeypatch, capsys):
    example.config.write_text(
        example.config.read_text().replace("budget:", "budget:\n  max_gpu_hours: 1")
    )

    def check(self, gpus=0):
        if gpus:
            raise runtime.BudgetStop("max_gpu_hours")

    monkeypatch.setattr(runtime.Runtime, "check", check)
    result = _invoke(example.argv, capsys)
    assert result["stop_reason"] == "max_gpu_hours"
    assert result["budget_used"]["docking_evaluations"] == 0
    assert example.calls == {}
    assert search.DockingBudget(example.out / "state.sqlite", 5).counts().reserved == 0
    assert {r["docking_reason"] for r in _rows(example.out / "compounds.csv")} == {
        "docking_incomplete"
    }


def test_rejected_draws_observe_wall_deadline_before_the_batch_fills(example, monkeypatch, capsys):
    example.config.write_text(
        example.config.read_text().replace("budget:", "budget:\n  max_wall_hours: 1")
    )
    draws = []

    def generate(*args, progress, **kwargs):
        for i in range(1, 513):
            draws.append(i)
            progress(i)
        yield from ()

    def check(self, gpus=0):
        if draws:
            raise runtime.BudgetStop("max_wall_hours")

    monkeypatch.setattr(runtime.Runtime, "check", check)
    monkeypatch.setattr(search, "generate", generate)
    result = _invoke(example.argv, capsys)
    assert result["stop_reason"] == "max_wall_hours"
    assert 0 < len(draws) < 512
    assert result["budget_used"]["docking_evaluations"] == 0


def test_screened_first_slot_survives_interruption_without_docking_or_fep(
    example, monkeypatch, capsys
):
    example.config.write_text(
        example.config.read_text().replace("max_generations: 2", "max_generations: 1")
    )
    excluded = Chem.Mol(example.final)
    next(a for a in excluded.GetAtoms() if a.GetSymbol() == "Cl").SetAtomicNum(35)

    def generate(*args, **kwargs):
        for i, mol in enumerate((excluded, example.final), 1):
            yield Proposal(mol, canonical(mol), (), "replace:1", i)

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    plan = search.native.plan
    monkeypatch.setattr(search, "generate", generate)
    monkeypatch.setattr(search.native, "plan", interrupt)
    stopped = _invoke(example.argv, capsys, expected=3)
    assert stopped["budget_used"]["docking_evaluations"] == 2
    monkeypatch.setattr(search.native, "plan", plan)
    summary = _invoke([*example.argv, "--resume"], capsys)
    assert summary["budget_used"]["docking_evaluations"] == 2
    assert example.calls == {"dock": 1, "execute": 1}
    (stats,) = summary["generations"]
    assert stats["generated"] == 2 and stats["predock_filtered"] == 1
    assert stats["filter_reasons"] == {"unstable_structure": 1}
    folder = example.out / "generations/0001"
    rejected, accepted = _rows(folder / "all.csv")
    assert rejected["smiles"] == canonical(excluded) and rejected["qed"] and rejected["mw"]
    assert rejected["predock_filtered"] == "1" and rejected["selected"] == "0"
    assert json.loads(rejected["filter_reasons"]) == ["unstable_structure"]
    assert rejected["fep_reason"] == rejected["docking_reason"] == "predock_filtered"
    assert rejected["docking_score"] == rejected["raw_best_docking_score"] == ""
    assert not json.loads(rejected["docking_poses"]) and rejected["fep_executed"] == "0"
    assert accepted["smiles"] == canonical(example.final) and accepted["docking_score"]
    assert accepted["predock_filtered"] == "0" and accepted["filter_reasons"] == ""
    assert _rows(folder / "selected.csv") == _rows(folder / "fep.csv") == [accepted]


def test_no_docking_even_after_all_filtered_resample(example, monkeypatch, capsys):
    text = example.config.read_text().replace(
        "max_resamples_without_promotion: 0", "max_resamples_without_promotion: 1"
    )
    example.config.write_text(text + "predock_filter: {minimums: {mw: 500}}\n")
    draws = []

    def generate(*args, limit, **kwargs):
        assert limit == 1
        mol = (example.off_range, example.final)[len(draws)]
        draws.append(canonical(mol))
        yield Proposal(mol, canonical(mol), (), "grow:2", 1)

    monkeypatch.setattr(search, "generate", generate)
    monkeypatch.setattr(search.docking, "dock_batch", pytest.fail)
    monkeypatch.setattr(search.native, "plan", pytest.fail)
    summary = _invoke(example.argv, capsys)
    assert summary["stop_reason"] == "all_filtered"
    assert (
        summary["budget_used"]["docking_evaluations"] == summary["budget_used"]["rbfe_edges"] == 0
    )
    assert summary["best"] is None and summary["generations"][0]["predock_filtered"] == 2
    assert search.DockingBudget(example.out / "state.sqlite", 5).counts().remaining == 5
    folder = example.out / "generations/0001"
    assert _rows(folder / "selected.csv") == _rows(folder / "fep.csv") == []
    rows = _rows(folder / "all.csv")
    assert len(draws) == len(rows) == 2
    assert all(json.loads(r["filter_reasons"]) == ["min_mw"] for r in rows)
    assert _invoke([*example.argv, "--resume"], capsys) == summary


def test_filtered_intermediate_is_never_reserved(example):
    cfg = cli.load_config(example.config)
    engine = search.Search(
        example.out.parent,
        cfg,
        SimpleNamespace(emit=lambda *a, **kw: None),
        example.final,
        (),
        None,
        None,
        "test",
    )
    assert engine._bridge(engine.seed, "I", Chem.MolFromSmiles("CCBr")) is None
    assert engine.budget.counts().remaining == 5


def test_dry_run_reports_the_same_reasons(example, capsys):
    example.config.write_text(
        example.config.read_text() + "predock_filter: {minimums: {mw: 500}}\n"
    )
    result = _invoke([*example.argv, "--dry-run"], capsys)
    rows = _rows(example.out / "preview.csv")
    assert len(rows) == result["preview_count"] == 2
    assert all(
        r["predock_filtered"] == "1" and "min_mw" in json.loads(r["filter_reasons"]) for r in rows
    )


def test_retry_never_reintroduces_filtered_candidates(example, monkeypatch, capsys):
    config = example.config.read_text().replace("max_generations: 2", "max_generations: 1")
    example.config.write_text(config + "predock_filter: {minimums: {mw: 340}}\n")
    dock = search.docking.dock_batch
    attempts = []

    def fail_once(*args, candidates, **kwargs):
        attempts.append({k: canonical(mol) for k, mol in candidates.items()})
        if len(attempts) == 1:
            raise subprocess.CalledProcessError(137, ["unidock2"])
        return dock(*args, candidates=candidates, **kwargs)

    monkeypatch.setattr(search.docking, "dock_batch", fail_once)
    result = _invoke(example.argv, capsys)
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert list(attempts[0].values()) == [canonical(example.off_range)]
    assert result["budget_used"]["docking_evaluations"] == 4
    assert result["generations"][0]["filter_reasons"] == {"min_mw": 1}
