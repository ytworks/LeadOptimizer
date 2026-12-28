"""Static molecular results survive a new fit, CSV rewrite and interruption."""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest
from rdkit import Chem
from test_generation_csv import network, record, rows
from test_run import _invoke
from test_run import example as example  # noqa: PLC0414 - expose the existing pytest fixture

from leadopt import selection, shortlist
from leadopt.config import Config
from leadopt.generation import finish_generation
from leadopt.search import Search


def test_native_pose_handoff_reuses_shortlist_descriptors(example, monkeypatch, capsys):
    calls = Counter()
    calculate = selection.calculate_properties

    def observe(mol):
        calls[Chem.MolToSmiles(mol)] += 1
        return calculate(mol)

    monkeypatch.setattr(selection, "calculate_properties", observe)
    summary = _invoke(example.argv, capsys)
    assert summary["generations_completed"] == 2
    assert calls == Counter(row["smiles"] for row in rows(example.out / "compounds.csv"))


def test_chemistry_is_computed_once_from_shortlist_through_rewrite_and_snapshot(
    tmp_path, monkeypatch
):
    config = Config(
        schema_version=1,
        properties={"heavy_atoms": {"final": [1, 8], "target": [1, 4], "scale": 2, "weight": 1}},
        structural_filters={"forbidden_smarts": ["[#9]"], "required_final_smarts": ["[#6]"]},
        resources={"cpu_workers": 1},
    )
    batch = [
        record("A", fep_attempt_ids=("PA",)),
        record("B", smiles="Oc1ccccc1O", fep_attempt_ids=("PB",)),
        record("C", smiles="CCF", fep_reason="budget"),
        record("D", smiles="CCCl", score=None, docking_reason="receptor_clash"),
    ]
    counts = Counter()

    def count(name, func):
        def wrapped(*args, **kwargs):
            counts[name] += 1
            return func(*args, **kwargs)

        return wrapped

    catalog = selection.pains_catalog()
    spy = SimpleNamespace(GetMatches=count("pains", catalog.GetMatches))
    monkeypatch.setattr(selection, "pains_catalog", lambda: spy)
    for name in ("calculate_properties", "evaluate_properties"):
        counted = count(name, getattr(selection, name))
        monkeypatch.setattr(selection, name, counted)
        if hasattr(shortlist, name):
            monkeypatch.setattr(shortlist, name, counted)
    monkeypatch.setattr(Chem, "MolFromSmarts", count("compiled", Chem.MolFromSmarts))
    monkeypatch.setattr(Chem.Mol, "HasSubstructMatch", count("matched", Chem.Mol.HasSubstructMatch))
    shortlist.shortlist(
        batch, parent=Chem.MolFromSmiles("CC"), controls={"batch-P": -6}, sites={}, config=config
    )
    fit = network(("P", "A", -0.8, 0.1), ("P", "B", -0.6, 0.1))
    first = finish_generation(tmp_path, 1, batch, previous={}, fit=fit, config=config)
    expected = {
        "calculate_properties": 4,
        "evaluate_properties": 4,
        "pains": 4,
        "compiled": 2,
        "matched": 8,
    }
    assert counts == expected
    original = {k: path.read_bytes() for k, path in first.files[1].items()}
    history = {1: first.records}
    changed = network(("P", "A", 0.3, 0.1), ("P", "B", -0.2, 0.1))
    second = finish_generation(tmp_path, 2, [], previous=history, fit=changed, config=config)
    assert counts == expected
    a, b, c, _ = rows(second.files[1]["all"])
    assert a["is_template"] == "1" and a["is_final"] == "0"
    assert float(a["promotion_ddg_vs_parent"]) == pytest.approx(-0.8)
    assert float(a["ddg_vs_parent"]) == pytest.approx(0.3)
    assert "catechol" in b["pains"] and "forbidden:[#9]" in c["final_failures"]

    search = object.__new__(Search)
    search.out, search.config, search.history = tmp_path, config, history
    search._fit = lambda: fit
    search._publish = lambda _: None
    search._snapshot(2, {})
    assert counts == expected
    assert {k: path.read_bytes() for k, path in search.result.files[1].items()} == original


def test_replay_without_csv_only_scores_endpoints_until_export(tmp_path, monkeypatch):
    config = Config(schema_version=1, properties={})
    fit = network(("P", "A", -0.8, 0.1))
    measured = record("A", fep_attempt_ids=("PA",))
    other = record("B", smiles="CCN", fep_reason="budget")
    calls = []
    calculate = selection.calculate_properties

    def observe(mol):
        calls.append(Chem.MolToSmiles(mol))
        return calculate(mol)

    monkeypatch.setattr(selection, "calculate_properties", observe)
    first = finish_generation(
        tmp_path, 1, [measured, other], previous={}, fit=fit, config=config, write_csv=False
    )
    assert not first.files and not (tmp_path / "generations").exists()
    assert calls == ["CCO"]
    finish_generation(tmp_path, 2, [], previous={1: first.records}, fit=fit, config=config)
    assert calls == ["CCO", "CCN"]


def test_changing_filters_rules_or_molecule_invalidates_only_static_chemistry():
    config = Config(properties={"heavy_atoms": Config().properties["heavy_atoms"]})
    candidate = record("A").candidate
    fit = network(("P", "A", -0.8, 0.1))
    first = selection.assess(candidate, fit, config)
    assert first.final_failures == ("property:heavy_atoms",)
    config.properties.clear()
    config.structural_filters.forbidden_smarts.append("[#8]")
    second = selection.assess(candidate, fit, config)
    assert second.final_failures == ("forbidden:[#8]",)
    changed = replace(candidate, mol=Chem.MolFromSmiles("CCN"))
    assert not selection.assess(changed, fit, config).final_failures
