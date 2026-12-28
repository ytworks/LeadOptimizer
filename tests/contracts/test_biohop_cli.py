"""Exercise the BioHop catalog and RDKit through run, with synthetic engine results."""

import json
from collections import Counter
from dataclasses import replace

import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import rdDistGeom
from test_run import _invoke, _rows
from test_run import example as example  # noqa: PLC0414 - same CPU engine fixture as run

from leadopt import generation_seeds, runtime, search
from leadopt.chemistry import biohop
from leadopt.chemistry.generate import canonical, generate
from leadopt.chemistry.poses import read_seed

# The two symmetry-related Cl replacements on ejm_31 lead to the same product.
_DIRECT = "CC(=O)Nc1cc(NC(=O)c2c(C)cccc2Cl)ccn1"


@pytest.fixture
def expanded(example, monkeypatch):
    example.config.write_text(
        """\
schema_version: 1
seed: 42
search:
  max_generations: 1
  parents_per_generation: 1
  max_resamples_without_promotion: 0
generation:
  proposals_per_generation: 24
  proposals_per_parent: 24
  max_attempts_per_parent: 512
biohop:
  enabled: true
  max_seeds_per_parent: 2
docking:
  max_candidates_per_parent: 16
  shortlist_per_parent: 1
mapping:
  intermediates: bridge
rbfe:
  max_new_endpoints_per_generation: 1
  reserved_repair_edges_per_generation: 0
budget:
  max_docking_evaluations: 52
  max_rbfe_edges_per_generation: 1
  max_rbfe_edges_total: 2
resources:
  cpu_workers: 1
properties: {}
"""
    )
    # Restore real generation in the shared fixture. Each mock docking batch has
    # one control, and a strongly preferred direct product for the first edge.
    monkeypatch.setattr(search, "generate", generate)
    dock = search.docking.dock_batch
    example.batches = []

    def poses(work, *, parent_id, parent, candidates, **kwargs):
        example.batches.append((parent_id, canonical(parent), tuple(candidates)))
        center = Chem.RemoveHs(parent).GetConformer().GetPositions().mean(axis=0)
        embedded = {}
        for name, mol in candidates.items():
            pose = Chem.AddHs(mol)
            assert rdDistGeom.EmbedMolecule(pose, randomSeed=42) == 0
            conf = pose.GetConformer()
            conf.SetPositions(conf.GetPositions() + center)
            embedded[name] = pose
        result = dock(work, parent_id=parent_id, parent=parent, candidates=embedded, **kwargs)
        for name, mol in embedded.items():
            if canonical(mol) == _DIRECT:
                result[name] = replace(result[name], pose=replace(result[name].pose, score=-12.0))
        return result

    monkeypatch.setattr(search.docking, "dock_batch", poses)
    return example


def test_one_parent_budget_and_control_cover_direct_products_and_descendants(expanded, capsys):
    result = _invoke(expanded.argv, capsys)
    directory = expanded.out / "generations/0001"
    seeds = _rows(directory / "generation_seeds.csv")
    rows = _rows(directory / "all.csv")
    assert len(seeds) == 73 and len({s["generation_seed_id"] for s in seeds}) == 73
    assert len(rows) == len({r["smiles"] for r in rows}) == 24
    assert Counter((r["generation_seed_type"], r["is_biohop_product"]) for r in rows) == {
        ("template", "0"): 12,
        ("biohop", "1"): 2,
        ("biohop", "0"): 10,
    }
    assert {s["parent_pose_id"] for s in seeds} == {r["parent_pose_id"] for r in rows} == {"seed"}
    assert sum(int(s["attempts"]) for s in seeds) <= 512
    assert sum(int(s["allocated"]) for s in seeds) == 24
    counts = {s["generation_seed_id"]: int(s["generated"]) for s in seeds if int(s["generated"])}
    assert counts == Counter(r["generation_seed_id"] for r in rows)
    assert sum(int(s["docking_accepted"]) for s in seeds) == sum(bool(r["pose_id"]) for r in rows)
    assert (
        sum(int(s["templates"]) for s in seeds) == sum(int(s["fep_endpoints"]) for s in seeds) == 1
    )
    assert {p for _, p, _ in expanded.batches} == {canonical(read_seed(expanded.sdf))}
    assert all(control.endswith("-control-seed") for control, _, _ in expanded.batches)
    docked = [name for _, _, names in expanded.batches for name in names]
    assert docked == [r["proposal_id"] for r in rows if r["predock_filtered"] == "0"]
    assert result["budget_used"]["docking_evaluations"] == len(docked) + len(expanded.batches)
    assert result["budget_used"]["rbfe_edges"] == expanded.calls["execute"] == 1
    (direct,) = _rows(directory / "fep.csv")
    assert _rows(directory / "selected.csv") == [direct]
    assert direct["smiles"] == direct["generation_seed_smiles"] == _DIRECT
    assert json.loads(direct["biohop_rule_ids"]) == ["FG010-F", "FG010-F"]
    assert json.loads(direct["fep_path"]) == ["seed", direct["pose_id"]]
    assert all(not r["ddg_vs_parent"] for r in rows if r["proposal_id"] != direct["proposal_id"])


def test_filtered_inventory_and_proposals_never_reach_docking(expanded, capsys):
    with expanded.config.open("a") as stream:
        stream.write("predock_filter:\n  minimums: {mw: 1000}\n")
    result = _invoke(expanded.argv, capsys)
    assert result["stop_reason"] == "all_filtered"
    directory = expanded.out / "generations/0001"
    seeds = _rows(directory / "generation_seeds.csv")
    assert any(s["reason"] == "predock_filtered" for s in seeds)
    assert all(not int(s["allocated"]) for s in seeds if s["generation_seed_type"] == "biohop")
    rows = _rows(directory / "all.csv")
    assert len(rows) == 24
    assert all("min_mw" in json.loads(r["filter_reasons"]) and not r["docking_score"] for r in rows)
    assert not expanded.batches and not expanded.calls
    assert result["budget_used"]["docking_evaluations"] == result["budget_used"]["rbfe_edges"] == 0


def test_next_generation_expands_only_the_fep_promoted_pose(expanded, capsys):
    expanded.config.write_text(
        expanded.config.read_text().replace("max_generations: 1", "max_generations: 2")
    )
    result = _invoke(expanded.argv, capsys)
    assert result["generations_completed"] == 2
    first, second = (expanded.out / f"generations/{n:04d}" for n in (1, 2))
    (promoted,) = _rows(first / "fep.csv")
    assert promoted["smiles"] == _DIRECT and promoted["is_template"] == "1"
    parent = promoted["pose_id"]
    seeds = _rows(second / "generation_seeds.csv")
    assert {s["parent_pose_id"] for s in seeds} == {parent}
    assert [s["smiles"] for s in seeds if s["generation_seed_type"] == "template"] == [_DIRECT]
    assert any(s["generation_seed_type"] == "biohop" and int(s["generated"]) for s in seeds)
    children = _rows(second / "all.csv")
    assert {r["parent_pose_id"] for r in children} == {parent}
    assert {r["lineage"] for r in children} == {promoted["lineage"]}
    assert not {r["smiles"] for r in children} & {r["smiles"] for r in _rows(first / "all.csv")}
    assert {p for name, p, _ in expanded.batches if name.startswith("g0002-")} == {_DIRECT}
    (endpoint,) = _rows(second / "fep.csv")
    assert json.loads(endpoint["fep_path"])[0] == parent
    assert float(endpoint["ddg_vs_parent"]) == pytest.approx(float(endpoint["ddg_vs_seed"]) + 0.8)
    assert result["budget_used"]["rbfe_edges"] == expanded.calls["execute"] == 2


def test_interrupted_first_provider_preserves_partial_wave_and_resumes(
    expanded, monkeypatch, capsys
):
    def interrupt(*args, **kwargs):
        yield next(generate(*args, **kwargs))
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(generation_seeds, "generate", interrupt)
        stopped = _invoke(expanded.argv, capsys, expected=3)
    assert stopped["status"] == "interrupted"
    assert not expanded.batches and not expanded.calls
    assert (
        stopped["budget_used"]["docking_evaluations"] == stopped["budget_used"]["rbfe_edges"] == 0
    )
    directory = expanded.out / "generations/0001"
    pending = _rows(directory / "all.csv")
    assert Counter(r["generator"] for r in pending) == {"biohop": 2, "rdkit_local": 1}
    assert all(not r["docking_score"] and r["docking_reason"] for r in pending)
    assert sum(int(s["generated"]) for s in _rows(directory / "generation_seeds.csv")) == 3

    done = _invoke([*expanded.argv, "--resume"], capsys)
    completed = _rows(directory / "all.csv")
    assert len(completed) == len({r["smiles"] for r in completed}) == 24
    for before, after in zip(pending, completed[:3], strict=True):
        for name in ("proposal_id", "generation_seed_id", "smiles", "generation_attempt"):
            assert before[name] == after[name]
    assert done["budget_used"]["rbfe_edges"] == expanded.calls["execute"] == 1
    assert done["budget_used"]["docking_evaluations"] == sum(
        1 + len(names) for _, _, names in expanded.batches
    )


def test_interrupted_first_dock_preserves_the_full_generated_wave(expanded, monkeypatch, capsys):
    def interrupt(work, *, candidates, **kwargs):
        assert len(candidates) <= 16
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(search.docking, "dock_batch", interrupt)
        result = _invoke(expanded.argv, capsys, expected=3)
    assert result["status"] == "interrupted"
    directory = expanded.out / "generations/0001"
    before = _rows(directory / "all.csv")
    assert len(before) == 24 and len({r["batch_id"] for r in before}) == 2
    assert all(not r["docking_score"] and r["docking_reason"] for r in before)
    assert sum(int(s["generated"]) for s in _rows(directory / "generation_seeds.csv")) == 24
    assert result["budget_used"]["rbfe_edges"] == 0
    assert result["budget_used"]["docking_evaluations"] <= 17
    done = _invoke([*expanded.argv, "--resume"], capsys)
    assert done["budget_used"]["rbfe_edges"] == 1
    after = _rows(directory / "all.csv")
    for pending, completed in zip(before, after, strict=True):
        for name in ("proposal_id", "smiles", "generation_seed_id"):
            assert pending[name] == completed[name]


def test_interrupted_second_parent_keeps_the_first_parents_generated_rows(
    expanded, monkeypatch, capsys
):
    cfg = yaml.safe_load(expanded.config.read_text())
    cfg["search"].update(max_generations=2, parents_per_generation=2)
    cfg["generation"]["max_tanimoto_between_templates"] = 1.0
    cfg["docking"]["shortlist_per_parent"] = 2
    cfg["rbfe"]["max_new_endpoints_per_generation"] = 2
    cfg["budget"].update(max_rbfe_edges_per_generation=2, max_rbfe_edges_total=4)
    expanded.config.write_text(yaml.safe_dump(cfg))
    plan = search.native.plan
    enumerate_variants = biohop.enumerate_variants
    visited = []

    def one_edge(work, *, candidates, **kwargs):
        name = next(iter(candidates))
        return plan(work, candidates={name: candidates[name]}, **kwargs)

    def interrupt(parent, *args, **kwargs):
        visited.append(canonical(parent))
        if len(visited) == 3:
            raise KeyboardInterrupt
        return enumerate_variants(parent, *args, **kwargs)

    monkeypatch.setattr(search.native, "plan", one_edge)
    monkeypatch.setattr(biohop, "enumerate_variants", interrupt)
    result = _invoke(expanded.argv, capsys, expected=3)
    assert result["generations_completed"] == 1 and result["budget_used"]["rbfe_edges"] == 2
    parents = _rows(expanded.out / "templates.csv")
    assert {r["smiles"] for r in parents} == set(visited[1:])
    (first,) = [r for r in parents if r["smiles"] == visited[1]]
    directory = expanded.out / "generations/0002"
    rows = _rows(directory / "all.csv")
    assert len(rows) == 12
    assert {r["parent_pose_id"] for r in rows} == {first["pose_id"]}
    assert sum(int(s["generated"]) for s in _rows(directory / "generation_seeds.csv")) == len(rows)


def test_analysis_recovery_replays_seed_inventory_and_draws_without_new_work(
    expanded, monkeypatch, capsys
):
    expanded.config.write_text(
        expanded.config.read_text().replace("budget:", "budget:\n  max_gpu_hours: 1")
    )
    execute = search.native.execute
    reports = {}

    def interrupted(job, *, run, **kwargs):
        if job.work not in reports:
            reports[job.work] = execute(job, run=run, **kwargs)
            job.work.mkdir(parents=True)
            (job.work / "production.json").write_text("{}")
            run._account["gpu_hours"] = 1
            raise KeyboardInterrupt
        (job.work / "analysis.json").write_text("{}")
        return reports[job.work]

    monkeypatch.setattr(search.native, "execute", interrupted)
    pending = _invoke(expanded.argv, capsys, expected=3)
    assert pending["pending_rbfe"]["stage"] == "analysis"
    directory = expanded.out / "generations/0001"
    inventory = _rows(directory / "generation_seeds.csv")
    before = _rows(directory / "all.csv")
    assert not _rows(directory / "selected.csv")

    def forbidden(*args, **kwargs):
        pytest.fail("analysis-only recovery cannot expand, generate, probe GPUs or dock")

    monkeypatch.setattr(generation_seeds, "generate", forbidden)
    monkeypatch.setattr(biohop, "enumerate_variants", forbidden)
    monkeypatch.setattr(search, "generate", forbidden)
    monkeypatch.setattr(runtime.Runtime, "diagnose", forbidden)
    monkeypatch.setattr(search.docking, "dock_batch", forbidden)
    resume = [*expanded.argv, "--resume"]
    done = _invoke(resume, capsys)
    assert done["stop_reason"] == "max_gpu_hours" and done["n_final"] == 1
    assert "pending_rbfe" not in done and done["generations_completed"] == 0
    assert _rows(directory / "generation_seeds.csv") == inventory
    after = _rows(directory / "all.csv")
    for first, replayed in zip(before, after, strict=True):
        for key in (
            "proposal_id",
            "generation_seed_id",
            "smiles",
            "docking_score",
            "biohop_rule_ids",
        ):
            assert first[key] == replayed[key]
    for key in ("gpu_hours", "rbfe_edges", "docking_evaluations"):
        assert done["budget_used"][key] == pending["budget_used"][key]
    assert done == _invoke(resume, capsys)
    assert expanded.calls["execute"] == 1
