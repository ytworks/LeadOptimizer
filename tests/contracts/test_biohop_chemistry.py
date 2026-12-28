"""Pin the reaction, mapping and generation-only pose contracts to BioIsosterHopping."""

import json
from collections import Counter
from pathlib import Path

import pytest
from rdkit import Chem

from leadopt.chemistry import biohop
from leadopt.chemistry.generate import canonical, core_signature
from leadopt.chemistry.poses import Box, core_rmsd, fixed_core, seed_box
from leadopt.config import Config


@pytest.fixture
def parent():
    sdf = Path(__file__).parents[1] / "fixtures/tyk2/ligands.sdf"
    return Chem.SDMolSupplier(str(sdf), removeHs=False)[0]


@pytest.mark.parametrize(
    "extended,reverse,count",
    [(False, False, 239), (True, False, 266), (False, True, 474), (True, True, 528)],
)
def test_catalog_selection(extended, reverse, count):
    cfg = Config(biohop={"enabled": True, "extended": extended, "reverse": reverse})
    report = biohop.catalog_report(cfg)
    assert report["selected_rules"] == count
    assert report["rules"] == 528
    assert report["commit"] == "090a0ba2aac4fd64eddb711875aa22141a00845c"
    assert (
        report["source_sha256"]
        == "d6dbdbbdf5d4fdd003a5db5644c5fc5446c0c20c5ae24fe740685216516279f1"
    )
    assert json.loads(json.dumps(report)) == report


def test_disabled_catalog_and_digest_mismatch(tmp_path, monkeypatch, parent):
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"sha256": {"biohop": "0" * 64}}))
    monkeypatch.setattr(biohop, "_LOCK", lock)
    biohop._catalog.cache_clear()
    assert biohop.catalog_report(Config()) == {"enabled": False}
    assert biohop.enumerate_variants(parent, (), Config()) == ([], [])
    with pytest.raises(ValueError, match="digest mismatch"):
        biohop.catalog_report(Config(biohop={"enabled": True}))


def test_products_reproduce_upstream_routes_in_one_heavy_atom_order(parent):
    from biohop.catalog import Catalog
    from biohop.generate import enumerate_products, select

    heavy = Chem.RemoveHs(parent)
    expected, failed = enumerate_products(heavy, select(Catalog()))
    cfg = Config(
        biohop={"enabled": True},
        generation={"min_parent_tanimoto": 1, "max_heavy_atom_delta_from_parent": 0},
    )
    products, errors = biohop.enumerate_variants(parent, (), cfg)
    assert not failed and not errors
    assert len(products) == 72 and sum(len(v.routes) for v in products) == 74
    assert Counter(v.reason for v in products) == {
        "": 36,
        "undefined_stereo": 22,
        "predock_filtered": 14,
    }
    assert [v.smiles for v in products] == sorted(expected)
    for v in products:
        assert v.smiles == canonical(v.mol)
        assert not v.mol.GetNumConformers() and not v.fixed
        assert bool(v.filter_reasons) == (v.reason == "predock_filtered")
        assert {(r["rule_id"], tuple(r["atom_indices"])) for r in v.routes} == expected[v.smiles]
        for route in json.loads(json.dumps(v.routes)):
            assert route["reference_ids"]
            left, right = zip(*route["mapping"], strict=True)
            assert set(right).isdisjoint(route["atom_indices"])
            assert set(right).union(route["atom_indices"]) == set(range(heavy.GetNumAtoms()))
            assert core_signature(v.mol, left) == core_signature(heavy, right)
    assert parent.GetNumConformers() == 1 and parent.GetNumAtoms() > heavy.GetNumAtoms()


def test_fixed_site_preserves_other_symmetric_route(parent):
    cfg = Config(biohop={"enabled": True})
    products, _ = biohop.enumerate_variants(parent, (10,), cfg)
    v = next(v for v in products if v.routes[0]["rule_id"] == "FG010-F")
    valid, blocked = v.routes
    assert valid["atom_indices"] == [20] and not v.reason
    assert [v.fixed[0], 10] in valid["mapping"]
    assert blocked["atom_indices"] == [10] and blocked["reason"] == "fixed_core_mismatch"
    assert v.valid_routes == (valid,)
    fixed = tuple(range(parent.GetNumHeavyAtoms()))
    products, _ = biohop.enumerate_variants(parent, fixed, cfg)
    assert products and all(v.reason == "fixed_core_mismatch" for v in products)


def test_preserve_alternate_symmetric_mappings_from_one_site():
    parent = Chem.MolFromSmiles("Cc1ccc(C)cc1")
    products, _ = biohop.enumerate_variants(parent, (0,), Config(biohop={"enabled": True}))
    v = next(v for v in products if v.routes[0]["rule_id"] == "RG010-F")
    assert len(v.routes) == 2 and v.routes[0]["atom_indices"] == v.routes[1]["atom_indices"]
    assert {tuple(map(tuple, r["mapping"])) for r in v.routes} == {
        ((0, 0), (4, 5)),
        ((0, 5), (4, 0)),
    }
    assert len(v.valid_routes) == 1
    assert [v.fixed[0], 0] in v.valid_routes[0]["mapping"]


def test_optional_new_stereocenters_enumerated_with_canonical_atom_mapping(parent):
    cfg = Config(biohop={"enabled": True, "enumerate_new_stereocenters": True})
    products, errors = biohop.enumerate_variants(parent, (), cfg)
    assert not errors
    assert Counter(v.reason for v in products) == {"": 80, "predock_filtered": 18}
    enumerated = [v for v in products if "@" in v.smiles]
    assert len({v.smiles for v in enumerated}) == 48
    heavy = Chem.RemoveHs(parent)
    for v in enumerated:
        assert v.smiles == canonical(v.mol)
        assert all(
            s.specified == Chem.StereoSpecified.Specified for s in Chem.FindPotentialStereo(v.mol)
        )
        for route in v.valid_routes:
            left, right = zip(*route["mapping"], strict=True)
            assert core_signature(v.mol, left) == core_signature(heavy, right)


def _stereo_products(smiles, rule, fixed=()):
    cfg = Config(biohop={"enabled": True, "enumerate_new_stereocenters": True})
    parent = Chem.MolFromSmiles(smiles)
    products, _ = biohop.enumerate_variants(parent, fixed, cfg)
    return [v for v in products if v.routes[0]["rule_id"] == rule]


def test_enumeration_preserves_existing_stereo_and_fixed_indices():
    parent = "C[C@H](F)NC(=O)c1ccc(Cl)cc1"
    fixed = (0, 1, 2)
    expected = core_signature(Chem.MolFromSmiles(parent), fixed)
    products = _stereo_products(parent, "LK025-F", fixed)
    assert len(products) == 4
    for variant in products:
        assert len(variant.fixed) == 3
        assert expected == core_signature(variant.mol, variant.fixed)


@pytest.mark.parametrize(
    "smiles,rule,fixed",
    [
        ("CC(F)NC(=O)c1ccc(Cl)cc1", "LK024-F", ()),  # inherited unresolved center
        ("CCC=CC(=O)NC", "LK024-F", ()),  # double bond
        ("CC(F)(NC(=O)c1ccccc1)NC(=O)c1ccccc1", "LK025-F", ()),  # three new centers
        ("CC(F)(c1ccccc1Cl)c1ccccc1Cl", "FG010-F", (1,)),  # fixed prochiral atom
    ],
)
def test_unresolved_stereo_outside_opt_in_stays_excluded(smiles, rule, fixed):
    (v,) = _stereo_products(smiles, rule, fixed)
    assert v.reason == "undefined_stereo"


def test_catalog_failures_and_unsupported_products_are_recorded():
    cfg = Config(
        biohop={"enabled": True, "extended": True, "reverse": True},
        structural_filters={"forbidden_smarts": ["[nH]"]},
    )
    rejected, errors = biohop.enumerate_variants(Chem.MolFromSmiles("C[13C](=O)O"), (), cfg)
    assert not rejected and errors
    assert all(err["rule_id"] and "isotope" in err["reason"] for err in errors)
    products, _ = biohop.enumerate_variants(Chem.MolFromSmiles("CC(=O)O"), (), cfg)
    assert {"nonzero_charge", "unsupported_element", "forbidden_smarts"} <= {
        v.reason for v in products
    }


def test_fastmapper_builds_separate_generation_pose_and_checks_frame(tmp_path, parent):
    # One distant receptor atom supplies a frame without requiring the external PDB.
    receptor = tmp_path / "frame.pdb"
    receptor.write_text(
        "ATOM      1  CA  ALA A   1     -11.936  26.491 -33.209  1.00  0.00           C  \nEND\n"
    )
    cfg = Config(biohop={"enabled": True, "num_conformers": 1})
    fixed = fixed_core(parent, smarts="c1cccnc1", indices=[])
    variants, _ = biohop.enumerate_variants(parent, fixed, cfg)
    v = next(v for v in variants if v.routes[0]["rule_id"] == "LK033-F")
    box = seed_box(parent, padding=5, min_edge=20)
    pose = biohop.pose_for_variant(v, parent, receptor, box, parent, fixed, cfg, 42)
    assert not v.mol.GetNumConformers()
    assert canonical(pose) == v.smiles and box.contains(pose)
    assert core_rmsd(parent, pose, [list(zip(fixed, v.fixed, strict=True))]) <= 0.5
    with pytest.raises(ValueError, match="outside_box"):
        biohop.pose_for_variant(
            v, parent, receptor, Box((0, 0, 0), (1, 1, 1)), parent, fixed, cfg, 42
        )
