"""Exercise the CPU Kartograf probe with the real FastMapper SDF and map validators."""

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest
from fastmapper.engines import cufep
from rdkit import Chem
from test_native import posed

from leadopt.adapters import _mapping_check as worker
from leadopt.adapters.fastmapper import export_direct_bundle
from leadopt.adapters.mapping_audit import MappingAudit
from leadopt.generation_csv import GenerationRecord
from leadopt.selection import Candidate


class MappingError(ValueError):
    pass


@pytest.fixture
def probe(tmp_path, monkeypatch):
    folder = tmp_path / "map"
    receptor = tmp_path / "receptor.pdb"
    receptor.write_text(
        "ATOM      1  CA  ALA A   1       1.000   2.000   7.000  1.00  0.00           C  \nEND\n"
    )
    parent = posed("Clc1ccc(Cl)cc1")
    child = posed("Cc1ccc(Cl)cc1")
    xyz = parent.GetConformer().GetAtomPosition(0)
    child.GetConformer().SetAtomPosition(0, (xyz.x, xyz.y, xyz.z + 0.1457))
    manifest = export_direct_bundle(
        {"P": parent, "C": child, "D": posed("Fc1ccc(Cl)cc1")},
        parent_id="P",
        receptor=receptor,
        destination=folder,
    )
    maps = {edge["b"]: dict(edge["all_atom_pairs"]) for edge in manifest["edges"]}

    def load(path):
        (mol,) = Chem.SDMolSupplier(str(path), removeHs=False)
        assert mol.GetNumAtoms() > mol.GetNumHeavyAtoms()
        return [SimpleNamespace(name=mol.GetProp("_Name"), to_rdkit=lambda: mol)]

    def validate(config):
        assert config["mapping"] == {"allow_partial_fused_rings": False}
        return SimpleNamespace(mapping=SimpleNamespace(settings=lambda: config["mapping"]))

    def suggest(left, right, settings):
        assert not settings["allow_partial_fused_rings"] and left.name == "L00001"
        reply = maps[right.name]
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(cufep, "version", lambda project: "test")
    for module, fields in [
        ("prep.ligand", {"load_ligands": load}),
        ("rbfe.config", {"RbfeConfig": SimpleNamespace(model_validate=validate)}),
        ("rbfe.mapping", {"MappingError": MappingError, "kartograf_mapping": suggest}),
    ]:
        monkeypatch.setitem(sys.modules, "cufep." + module, SimpleNamespace(**fields))
    return folder, maps


def test_differences_preserve_isotopes_and_both_sides_of_a_changed_assignment():
    left, right = posed("[13CH3]O"), posed("OC")
    changes = worker.difference(left, right, {0: 1}, {0: 0})
    assert [(c["source"], c["i"], c["j"], c["elements"], c["isotopes"]) for c in changes] == [
        ("kartograf", 0, 0, ["C", "O"], [13, 0]),
        ("fastmapper", 0, 1, ["C", "C"], [13, 0]),
    ]


def test_only_the_edge_with_extra_cl_to_c_is_rejected_and_sdf_is_unchanged(probe):
    folder, maps = probe
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    maps["L00002"][0] = 0
    report = worker.inspect(folder)
    assert report["checked"] == 2
    assert report["manifest"] == hashlib.sha256(before[folder / "common/manifest.json"]).hexdigest()
    (issue,) = report["rejected"]
    assert (issue["a"], issue["b"], issue["reason"]) == ("P", "C", "element_mismatch")
    assert issue["differences"] == [
        {
            "source": "kartograf",
            "i": 0,
            "j": 0,
            "elements": ["Cl", "C"],
            "isotopes": [0, 0],
            "distance_A": pytest.approx(0.1457),
        }
    ]
    assert {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()} == before
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_only_hydrogen_omissions_may_differ(probe):
    folder, maps = probe
    pairs = maps["L00002"]
    maps["L00002"] = {i: j for i, j in pairs.items() if i < 8}
    assert worker.inspect(folder)["rejected"] == []
    del maps["L00002"][1]
    (issue,) = worker.inspect(folder)["rejected"]
    assert issue["reason"] == "native_mapping_mismatch"
    assert any(c["source"] == "fastmapper" and c["i"] == 1 for c in issue["differences"])


def test_no_native_mapping_is_distinct_from_a_broken_environment(probe):
    folder, maps = probe
    maps["L00002"] = MappingError("no matching atoms")
    (issue,) = worker.inspect(folder)["rejected"]
    assert issue["reason"] == "no_native_mapping"
    assert issue["message"] == "no matching atoms"
    assert all(c["source"] == "fastmapper" for c in issue["differences"])
    maps["L00002"] = RuntimeError("missing backend")
    with pytest.raises(RuntimeError, match="missing backend"):
        worker.inspect(folder)


def test_hydrogens_must_share_corresponding_heavy_parents(probe):
    folder, maps = probe
    native = maps["L00002"]
    native[8], native[9] = native[9], native[8]
    (issue,) = worker.inspect(folder)["rejected"]
    assert issue["reason"] == "native_mapping_mismatch" and "hydrogen" in issue["message"]
    assert all(c["elements"] == ["H", "H"] for c in issue["differences"])


def test_corrupted_sdf_cannot_be_reclassified_as_a_mapping_failure(probe):
    folder, _ = probe
    (folder / "common/ligands.sdf").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        worker.inspect(folder)


@pytest.mark.parametrize("invalid", [{-1: 1}, {1: 999}, {0.5: 1}, {True: 1}])
def test_invalid_native_indices_are_engine_errors_not_chemical_rejections(probe, invalid):
    folder, maps = probe
    maps["L00002"] = invalid
    with pytest.raises(ValueError, match="Invalid Kartograf indices.*P.*C"):
        worker.inspect(folder)


@pytest.mark.parametrize(
    "change", [{"a": "C", "b": "P"}, {"b": "missing"}, {"reason": "backend_failure"}]
)
def test_rejected_edge_must_match_the_direction_and_reason_of_the_probe(probe, change):
    folder, maps = probe
    maps["L00002"][0] = 0
    report = worker.inspect(folder)
    report["rejected"][0].update(change)
    audit = MappingAudit(lambda *a, **kw: SimpleNamespace(stdout=json.dumps(report)))
    with pytest.raises(ValueError, match="Mismatched Kartograf"):
        audit(folder)


def test_failed_probe_retains_its_own_manifest_when_no_network_survives(probe):
    folder, maps = probe
    maps["L00002"][0] = 0
    maps["L00003"] = MappingError("empty")
    report = worker.inspect(folder)
    audit = MappingAudit(lambda *a, **kw: SimpleNamespace(stdout=json.dumps(report)))
    failures = audit(folder)
    plan = {
        "parent": "P",
        "mapping_failures": failures,
        "paths": {},
        "manifest_sha256": None,
        "rejected": {"C": "insufficient_path_budget", "D": "insufficient_path_budget"},
    }
    (folder / "leadopt-plan.json").write_text(json.dumps(plan))
    records = {
        name: GenerationRecord(Candidate(name, name, parent, 1, "a", None), name, "batch", -8)
        for name, parent in (("C", "P"), ("D", "other_parent"))
    }
    assert audit.collect(folder.parent, records) == plan["rejected"]
    assert records["C"].direct_mapping_reason == "element_mismatch"
    assert not records["D"].direct_mapping_reason
    assert audit.blocked == {frozenset(("P", "C")), frozenset(("P", "D"))}
    audit.publish(folder.parent)
    log = folder.parent / "mapping_diagnostics.jsonl"
    issues = [json.loads(line) for line in log.read_text().splitlines()]
    assert [issue["manifest"] for issue in issues] == [report["manifest"]] * 2


@pytest.mark.parametrize("source", ["probe", "preparation"])
@pytest.mark.parametrize(
    "route_base,expected",
    [
        ("seed", "element_mismatch"),  # P is unmeasured. The direct attempt starts at seed.
        ("P", ""),  # P is measured. A paid P-to-seed prefix makes this an indirect attempt.
    ],
)
def test_seed_edge_rejection_depends_on_the_direct_route_base(
    tmp_path, source, route_base, expected
):
    audit = MappingAudit(None)
    child = Candidate("S", "C", "P", 2, "L", None)
    records = {"C": GenerationRecord(child, "C", "batch", -8)}
    failures = [{"a": "seed", "b": "C", "reason": "element_mismatch"}]
    if source == "probe":
        plan = {"parent": "seed", "mapping_failures": failures, "paths": {}, "rejected": {}}
        (tmp_path / "map").mkdir()
        (tmp_path / "map/leadopt-plan.json").write_text(json.dumps(plan))
        audit.collect(tmp_path, records, route_base=route_base)
    else:
        audit.record_rejections(tmp_path, "seed", records, failures, route_base=route_base)
    assert records["C"].direct_mapping_reason == expected
    assert records["C"].candidate.parent_pose_id == "P"
    assert audit.blocked == {frozenset(("seed", "C"))}
