"""Exercise one real two-edge TYK2 transformation without initiating production.

The three archived poses stand in for accepted docking poses in this test only.
Never pass the three-record library to leadopt run.
"""

import json
import os
from pathlib import Path

import pytest
from rdkit import Chem

from leadopt.adapters import native
from leadopt.chemistry.generate import canonical
from leadopt.config import Config
from leadopt.runtime import Runtime
from leadopt.state import digest

DATA = Path(__file__).resolve().parents[1] / "fixtures/tyk2/ligands.sdf"


def _plan(out, receptor, cfg):
    assert digest(DATA) == "ab36ff888a4d0fcdc2727356e7d7daf89fecfb10d6781261239a5faf4f3799d4"
    helper, parent, target = Chem.SDMolSupplier(str(DATA), removeHs=False)
    for mol in (helper, parent, target):
        for prop in mol.GetPropNames():
            mol.ClearProp(prop)
    visits = []

    def pose(label, mol):
        if canonical(mol) != canonical(helper):
            return None
        visits.append(label)
        return helper

    args = {
        "work": out / "unit",
        "parent_id": "P",
        "parent": parent,
        "candidates": {"C": target},
        "receptor": receptor,
        "max_edges": 2,
        "config": cfg,
        "intermediate_pose": pose,
    }
    job = native.plan(**args)
    assert len(visits) == 1
    assert job.endpoints == ("C",)
    assert job.paths == {"C": ("P", visits[0], "C")}
    assert len(job.calculations) == 2
    args["intermediate_pose"] = lambda *a: pytest.fail("Resuming a completed plan must not redock")
    restored = native.plan(**args)
    assert restored.calculations == job.calculations and restored.paths == job.paths
    root = job.work / "map"
    assert all(
        (root / f).is_file()
        for f in ("report.json", "pairs.csv", "intermediates.csv", "common/manifest.json")
    )
    manifest = json.loads((root / "common/manifest.json").read_text())
    assert [x["id"] for x in manifest["ligands"].values() if x["intermediate"]] == visits
    return job


@pytest.mark.skipif(not os.getenv("LEADOPT_TYK2_RECEPTOR"), reason="Needs a checked TYK2 receptor")
def test_real_tyk2_intermediate_plan_and_optional_preflight(tmp_path):
    receptor = Path(os.environ["LEADOPT_TYK2_RECEPTOR"]).resolve(strict=True)
    cfg = Config(
        mapping={"min_improvement": 0.01},
        resources={"gpu_count": 1, "docking_gpu_limit": 1, "rbfe_gpu_limit": 1, "cpu_workers": 4},
    )
    job = _plan(tmp_path, receptor, cfg)
    if os.getenv("LEADOPT_PREFLIGHT_BRIDGE") != "1":
        return

    class GateReached(Exception):
        pass

    def guard(plan):
        assert plan.calculations == job.calculations
        raise GateReached

    with Runtime(tmp_path, cfg) as runtime:
        runtime.diagnose()
        with pytest.raises(GateReached):
            native.execute(job, config=cfg, protocol="preflight-only", run=runtime, reserve=guard)
    assert (job.work / "map/cufep/validated.json").is_file()
    assert not (job.work / "production.json").exists()
    # Native preparation creates runs/ for its own checks. Audit process
    # launches and production results, including an interrupted MD invocation.
    events = (json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines())
    started = [event["stage"] for event in events if event.get("status") == "starting"]
    assert started.count("prepare") == 1
    assert not {"rbfe", "analyze"}.intersection(started)
    assert not (job.work / "map/cufep/runs/0001/summary.json").exists()
