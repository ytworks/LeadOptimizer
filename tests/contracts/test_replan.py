"""Recovery must create a new input, never launch a subset of a failed bundle."""

import json
from types import SimpleNamespace

import pytest

from leadopt.adapters.replan import surviving_endpoints
from leadopt.state import digest, write_json


@pytest.fixture
def failure(tmp_path):
    root = tmp_path / "map"
    (root / "cufep").mkdir(parents=True)
    (root / "common").mkdir()
    labels = {"Lp": "P", "La": "A", "Lb": "B", "Li": "I"}
    rows = [
        {"a": "Lp", "b": "La", "tag": "1"},
        {"a": "Lp", "b": "Li", "tag": "2"},
        {"a": "Lb", "b": "Li", "tag": "3"},
    ]
    manifest = root / "common/manifest.json"
    write_json(manifest, {"ligands": {k: {"id": v} for k, v in labels.items()}, "edges": rows})
    job = SimpleNamespace(
        paths={"A": ("P", "A"), "B": ("P", "I", "B")},
        edges=(("P", "A"), ("P", "I"), ("B", "I")),
        manifest_sha256=digest(manifest),
        work=tmp_path,
    )
    report = root / "cufep/report.json"
    write_json(
        report,
        {
            "engine": "cufep",
            "manifest_sha256": job.manifest_sha256,
            "prepared": [rows[0]],
            "failed": [rows[2]],
            "pruned": ["2"],
        },
    )
    return job, report


def test_preserve_only_complete_routes_to_the_original_parent(failure):
    job, report = failure
    before = report.read_bytes()
    assert surviving_endpoints(job) == ("A",)
    assert report.read_bytes() == before


@pytest.mark.parametrize("issue", ["substituted", "changed", "duplicate", "omission", "missing"])
def test_ambiguous_or_changed_report_supplies_no_retry_targets(failure, issue):
    job, report = failure
    data = json.loads(report.read_text())
    if issue == "substituted":
        data["prepared"][0]["tag"] = "R00001"
    elif issue == "changed":
        data["manifest_sha256"] = "not-ours"
    elif issue == "duplicate":
        data["prepared"] *= 2
    elif issue == "omission":
        data["pruned"] = []
    if issue == "missing":
        report.unlink()
    else:
        write_json(report, data)
    assert surviving_endpoints(job) == ()
