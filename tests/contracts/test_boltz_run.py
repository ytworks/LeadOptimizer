"""Exercise both screening barriers through the real search and publication."""

import json
from collections import Counter

import test_run
from test_run import _invoke, _rows

from leadopt.runtime import Runtime

example = test_run.example


def _enable(example, monkeypatch, *, fail=False):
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
        if fail:
            return
        result = dict(
            job,
            affinity_pred_value=-1.2,
            affinity_probability_binary=0.9,
            ligand_iptm=0.8,
            confidence_score=0.7,
        )
        (cwd / "results").mkdir()
        (cwd / "results" / (job["id"] + ".json")).write_text(json.dumps(result))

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
    calls = _enable(example, monkeypatch, fail=True)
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
