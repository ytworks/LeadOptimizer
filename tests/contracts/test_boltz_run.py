"""Exercise both screening barriers through the real search and publication."""

import json
from collections import Counter

import test_run
from test_run import _invoke, _rows

from leadopt import search
from leadopt.chemistry.generate import Proposal, canonical
from leadopt.runtime import Runtime

example = test_run.example


def _enable(example, monkeypatch, *, outcome="scored"):
    root = example.config.parent
    (root / "LEADOPT_DB.json").write_text('{"version": "test"}')
    text = example.config.read_text().replace("schema_version: 1", "schema_version: 2")
    if "boltz2:" not in text:
        example.config.write_text(text + f"boltz2: {{enabled: true, msa_database_dir: '{root}'}}\n")
    calls = Counter()

    def run(self, argv, *, cwd, stage, gpus):
        calls[stage] += 1
        if stage == "boltz2_msa":
            assert not gpus
            (cwd / "hits").mkdir()
            (cwd / "hits/receptor.a3m").write_text(">query\nA\n>other\nC\n")
            return
        assert stage == "boltz2" and gpus == 1
        request = json.loads((cwd / "request.json").read_bytes())
        assert request["proteins"][0]["sequence"] == "A"
        (job,) = request["jobs"]
        if outcome == "missing":
            return
        result = dict(
            job,
            affinity_pred_value=-1.2,
            affinity_probability_binary=0.9,
            ligand_iptm=0.8,
            confidence_score=0.7,
        )
        if outcome in {"rejected", "interrupted"}:
            result = dict(job, rejected="standardization_changed")
        (cwd / "results").mkdir()
        (cwd / "results" / (job["id"] + ".json")).write_text(json.dumps(result))
        if outcome == "interrupted":
            raise KeyboardInterrupt

    monkeypatch.setattr(Runtime, "__call__", run)
    return calls


def test_two_generations_share_one_msa_and_resume_without_repeating(example, monkeypatch, capsys):
    calls = _enable(example, monkeypatch)
    summary = _invoke(example.argv, capsys)
    assert summary["n_final"] == 1
    assert [s["boltz2_shortlisted"] for s in summary["generations"]] == [1, 1]
    first, rejected, second = _rows(example.out / "compounds.csv")
    assert not rejected["boltz2_rank"]
    for row in (first, second):
        assert row["docking_rank"] == row["boltz2_rank"] == row["fep_executed"] == "1"
        assert float(row["boltz2_affinity"]) == -1.2
    assert first["is_final"] == "0"
    assert second["parent_pose_id"] == first["pose_id"]
    assert _invoke([*example.argv, "--resume"], capsys) == summary
    assert calls == {"boltz2_msa": 1, "boltz2": 2}
    assert example.calls == {"dock": 2, "execute": 2}


def test_no_success_stops_before_fep_and_recovers_on_resume(example, monkeypatch, capsys):
    calls = _enable(example, monkeypatch, outcome="missing")
    partial = _invoke(example.argv, capsys, 3)
    assert partial["status"] == "partial" and partial["generations_completed"] == 0
    assert partial["generations"][0]["boltz2_failed"] == 1
    assert example.calls == {"dock": 1}
    assert calls == {"boltz2_msa": 1, "boltz2": 2}
    new_calls = _enable(example, monkeypatch)
    summary = _invoke([*example.argv, "--resume"], capsys)
    assert summary["status"] == "completed"
    assert new_calls == {"boltz2": 2}
    assert example.calls == {"dock": 2, "execute": 2}


def test_rejection_survives_interrupt_and_keeps_eligible_parent_and_recommendation(
    example, monkeypatch, capsys
):
    calls = _enable(example, monkeypatch, outcome="interrupted")
    partial = _invoke(example.argv, capsys, 3)
    assert partial["status"] == "interrupted"
    assert partial["generations"][0]["boltz2_failed"] == 1
    first = example.out / "generations/0001"
    interrupted = _rows(first / "all.csv")
    assert interrupted == _rows(example.out / "compounds.csv")
    assert interrupted[0]["boltz2_reason"] == "standardization_changed"
    assert calls == {"boltz2_msa": 1, "boltz2": 1}

    new_calls = _enable(example, monkeypatch, outcome="rejected")
    summary = _invoke([*example.argv, "--resume"], capsys)
    assert summary["generations_completed"] == 2 and summary["budget_used"]["rbfe_edges"] == 0
    for generation in summary["generations"]:
        assert generation["boltz2_candidates"] == generation["boltz2_failed"] == 1
        assert generation["boltz2_scored"] == generation["boltz2_shortlisted"] == 0
    parent, _, child = _rows(example.out / "compounds.csv")
    assert parent["is_template"] == "1" and child["parent_pose_id"] == parent["pose_id"]
    assert child["pose_id"] in {r["pose_id"] for r in _rows(example.out / "recommended.csv")}
    for row in (parent, child):
        assert row["docking_rank"] == "1" and row["fep_executed"] == "0"
        assert row["boltz2_reason"] == "standardization_changed"
        assert row["fep_reason"] == "boltz2_failed"
        assert not row["boltz2_rank"] and not row["boltz2_affinity"]
    assert _invoke([*example.argv, "--resume"], capsys) == summary
    assert new_calls == {"boltz2": 1}
    assert example.calls == {"dock": 2}


def test_all_rejections_allow_an_independent_resample_inside_the_docking_budget(
    example, monkeypatch, capsys
):
    example.config.write_text(
        example.config.read_text()
        .replace("max_generations: 2", "max_generations: 1")
        .replace("max_resamples_without_promotion: 0", "max_resamples_without_promotion: 1")
    )

    def generate(*args, seen, **kwargs):
        mol = example.final if canonical(example.off_range) in seen else example.off_range
        yield Proposal(mol, canonical(mol), (), "replace:1", 1)

    monkeypatch.setattr(search, "generate", generate)
    calls = _enable(example, monkeypatch, outcome="rejected")
    summary = _invoke(example.argv, capsys)
    assert summary["generations"][0]["boltz2_failed"] == 2
    assert summary["budget_used"]["docking_evaluations"] == 4
    initial, resampled = _rows(example.out / "generations/0001/all.csv")
    assert "-r0-" in initial["batch_id"] and "-r1-" in resampled["batch_id"]
    assert initial["docking_rank"] == resampled["docking_rank"] == "1"
    assert _invoke([*example.argv, "--resume"], capsys) == summary
    assert calls == {"boltz2_msa": 1, "boltz2": 2}
    assert example.calls == {"dock": 2}
