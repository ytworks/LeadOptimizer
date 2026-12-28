"""Check the connected docking core before reserving GPU work."""

import json
from types import SimpleNamespace

import pytest
from rdkit import Chem
from test_docking import inputs as inputs  # noqa: PLC0414
from test_docking import replay
from test_run import _invoke, _rows
from test_run import example as example  # noqa: PLC0414

from leadopt import cli, search
from leadopt.adapters import docking
from leadopt.chemistry.generate import Proposal, canonical
from leadopt.chemistry.poses import read_seed
from leadopt.config import Config

# LK017-F on TYK2 changes the central amide. The largest connected MCS has 10 atoms.
LINKER = "CC(=O)Nc1cc(-n2nncc2-c2c(Cl)cccc2Cl)ccn1"


@pytest.mark.parametrize("minimum, expected", [(None, 6), (8, 8)])
def test_fixed_size_before_automatic_default_and_after_yaml(inputs, minimum, expected):
    inputs["cores"] = dict.fromkeys(("P", "C"), tuple(range(2, 8)))
    inputs["config"] = Config(docking={"min_core_atoms": minimum})
    runner = replay(inputs, [])

    def run(argv, *, cwd, stage, gpus):
        if stage == "docking_prepare":
            request = json.loads((cwd / "request.json").read_text())
            assert request["min_core_atoms"] == expected
        return runner(argv, cwd=cwd, stage=stage, gpus=gpus)

    assert docking.dock_batch(**inputs, run=run)["C"].pose is not None


@pytest.mark.parametrize("enabled", [True, False])
def test_disconnected_linker_keeps_its_id_without_spending_docking(
    example, monkeypatch, capsys, enabled
):
    cfg = example.config.read_text().replace("max_generations: 2", "max_generations: 1")
    example.config.write_text(cfg + f"predock_filter: {{enabled: {str(enabled).lower()}}}\n")

    def generate(*args, **kwargs):
        for i, mol in enumerate((Chem.MolFromSmiles(LINKER), example.off_range), 1):
            yield Proposal(mol, canonical(mol), (), f"grow:{i}", i)

    monkeypatch.setattr(search, "generate", generate)
    summary = _invoke(example.argv, capsys)
    excluded, kept = _rows(example.out / "generations/0001/all.csv")
    assert excluded["docking_reason"] == excluded["fep_reason"] == "no_common_core"
    assert excluded["predock_filtered"] == "0" and not excluded["docking_score"]
    assert kept["proposal_id"].endswith("00001") and kept["docking_score"]
    assert summary["budget_used"]["docking_evaluations"] == 2


def test_predock_event_counts_one_rejection_for_two_alerts_before_core_screening(
    example, monkeypatch, capsys
):
    cfg = example.config.read_text().replace("max_generations: 2", "max_generations: 1")
    cfg = cfg.replace("proposals_per_generation: 2", "proposals_per_generation: 3")
    cfg = cfg.replace("proposals_per_parent: 2", "proposals_per_parent: 3")
    example.config.write_text(cfg + "predock_filter: {minimums: {mw: 200}}\n")

    def generate(*args, **kwargs):
        mols = Chem.MolFromSmiles("Brc1ccccc1"), Chem.MolFromSmiles(LINKER), example.final
        for i, mol in enumerate(mols, 1):
            yield Proposal(mol, canonical(mol), (), f"grow:{i}", i)

    monkeypatch.setattr(search, "generate", generate)
    summary = _invoke(example.argv, capsys)
    (stats,) = summary["generations"]
    events = [json.loads(line) for line in (example.out / "events.jsonl").read_text().splitlines()]
    (screened,) = (e for e in events if e["stage"] == "predock_filtered")
    (core,) = (e for e in events if e["stage"] == "docking_core_rejected")
    filtered, disconnected, kept = _rows(example.out / "generations/0001/all.csv")
    assert filtered["predock_filtered"] == "1" and not filtered["docking_score"]
    assert disconnected["docking_reason"] == "no_common_core" and kept["docking_score"]
    assert (
        screened["filter_reasons"]
        == stats["filter_reasons"]
        == {"unstable_structure": 1, "min_mw": 1}
    )
    assert screened["excluded"] == stats["predock_filtered"] == 1
    assert screened["admitted"] == 2
    assert screened["excluded"] + screened["admitted"] == stats["generated"] == 3
    assert core["reasons"] == {"no_common_core": 1} and core["admitted"] == 1
    assert summary["budget_used"]["docking_evaluations"] == 2


def test_intermediate_with_insufficient_core_reserves_nothing(example, monkeypatch):
    events = []
    engine = search.Search(
        example.out.parent,
        cli.load_config(example.config),
        SimpleNamespace(emit=lambda stage, **kw: events.append((stage, kw))),
        read_seed(example.sdf),
        (),
        None,
        None,
        "test",
    )
    monkeypatch.setattr(engine, "_dock", lambda *args: pytest.fail("unexpected docking"))
    assert engine._bridge(engine.seed, "I", Chem.MolFromSmiles(LINKER)) is None
    assert engine.budget.counts().remaining == 5
    assert events[-1][1]["reason"] == "no_common_core"


def test_fixed_tyk2_ring_preserves_the_anchor_in_linker_replacements(example):
    from leadopt.chemistry.docking_core import core_size, rejections, threshold

    seed = read_seed(example.sdf)
    linker = Chem.MolFromSmiles(LINKER)
    fixed = Chem.RemoveHs(seed).GetSubstructMatch(Chem.MolFromSmarts("c1cccnc1"))
    assert len(fixed) == 6
    assert core_size(seed, linker) == 10
    assert threshold(seed, (), Config()) == 11
    assert threshold(seed, fixed, Config()) == 6
    assert not rejections(seed, fixed, Config(), {"L": linker})
    cfg = Config(docking={"min_core_atoms": 11})
    assert rejections(seed, fixed, cfg, {"L": linker}) == {"L": "no_common_core"}


def test_whole_batch_core_failure_frees_control_and_candidates(example, monkeypatch, capsys):
    cfg = example.config.read_text().replace("max_generations: 2", "max_generations: 1")
    example.config.write_text(cfg + "docking: {min_core_atoms: 22}\n")
    monkeypatch.setattr(search.docking, "dock_batch", pytest.fail)
    summary = _invoke(example.argv, capsys)
    assert summary["budget_used"]["docking_evaluations"] == 0
    assert search.DockingBudget(example.out / "state.sqlite", 5).counts().remaining == 5
    rows = _rows(example.out / "generations/0001/all.csv")
    assert len(rows) == 2 and all(r["docking_reason"] == "no_common_core" for r in rows)


def test_timeout_cannot_approve_a_partial_mcs_and_replay_does_not_redraw(example, monkeypatch):
    from leadopt.chemistry import docking_core

    cfg = Config(resources={"cpu_workers": 2})
    seed = read_seed(example.sdf)
    db = search.State(example.out.parent / "state.sqlite", cfg)
    candidates = {str(i): Chem.Mol(example.final) for i in range(16)}
    monkeypatch.setattr(
        docking_core.rdFMCS,
        "FindMCS",
        lambda *a, **kw: SimpleNamespace(canceled=True, numAtoms=20),
    )
    expected = dict.fromkeys(candidates, "common_core_timeout")
    for _ in range(2):
        assert docking_core.screened_out(db, "batch", seed, (), cfg, candidates) == expected
        monkeypatch.setattr(docking_core.rdFMCS, "FindMCS", pytest.fail)
    with pytest.raises(ValueError, match="Stale"):
        docking_core.screened_out(db, "batch", seed, (1, 2), cfg, candidates)
