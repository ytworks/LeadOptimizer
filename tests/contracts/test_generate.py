"""CPU-only local edits of one seed, before any docking or FEP."""

from pathlib import Path

import pytest
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from leadopt.chemistry.generate import RULESET_VERSION, canonical, generate
from leadopt.config import Config

SDF = Path(__file__).parents[1] / "fixtures" / "tyk2" / "ligands.sdf"


def proposals(parent, *, fixed=(), seed=42, seen=None, limit=32, attempts=1024, config=None):
    return generate(
        parent,
        config=config or Config(),
        fixed=fixed,
        seed=seed,
        seen=set() if seen is None else seen,
        limit=limit,
        max_attempts=attempts,
    )


def test_tyk2_generation_is_deterministic_bounded_and_distinct():
    parent = Chem.SDMolSupplier(str(SDF), removeHs=False)[0]
    original = Chem.MolToMolBlock(parent)
    first = list(proposals(parent, limit=128))
    assert RULESET_VERSION == "rdkit-local/2"
    assert len({p.smiles for p in first}) == len(first) == 128
    assert canonical(parent) not in {p.smiles for p in first}
    assert [(p.smiles, p.site, p.attempt) for p in first] == [
        (p.smiles, p.site, p.attempt) for p in proposals(parent, limit=128)
    ]
    assert {p.smiles for p in first} != {p.smiles for p in proposals(parent, seed=43, limit=128)}
    assert [p.smiles for p in proposals(parent, limit=128, attempts=9)] == [
        p.smiles for p in first if p.attempt <= 9
    ]
    assert not list(proposals(parent, attempts=0))
    assert not list(proposals(parent, limit=0))
    assert Chem.MolToMolBlock(parent) == original
    assert {"grow", "replace", "ring", "linker"} <= {p.site.split(":")[0] for p in first}
    assert 0 < sum(p.site.startswith(("ring:", "linker:")) for p in first) <= 12


def test_iterator_observes_external_deduplication_without_owning_seen():
    parent = Chem.SDMolSupplier(str(SDF))[0]
    a, b, c, d = proposals(parent, limit=4)
    seen = {a.smiles}
    stream = proposals(parent, seen=seen, limit=2)
    assert next(stream).smiles == b.smiles
    seen.add(c.smiles)
    assert next(stream).smiles == d.smiles
    assert seen == {a.smiles, c.smiles}
    assert not list(stream)


def test_explicit_h_chiral_core_survives_index_shift_and_next_parent():
    parent = Chem.AddHs(Chem.MolFromSmiles("CC[C@H](F)COc1ccccc1"))
    original = Chem.RemoveHs(parent)
    fixed = (3, 2, 4, 5, 6)
    config = Config(generation={"min_parent_tanimoto": 0.0})
    first = list(proposals(parent, fixed=fixed, limit=64, config=config))
    shifted = next(p for p in first if p.fixed != fixed)
    second = list(proposals(shifted.mol, fixed=shifted.fixed, config=config))
    assert second
    for p in first + second:
        assert [p.mol.GetAtomWithIdx(i).GetSymbol() for i in p.fixed] == ["F", "C", "C", "O", "C"]
        assert (
            p.mol.GetAtomWithIdx(p.fixed[1]).GetChiralTag()
            == original.GetAtomWithIdx(2).GetChiralTag()
        )
        for a, b in zip(p.fixed, p.fixed[1:]):
            assert p.mol.GetBondBetweenAtoms(a, b).GetBondType() == Chem.BondType.SINGLE


def test_neighborhood_filters_check_raw_chemistry_without_final_constraints():
    parent = Chem.SDMolSupplier(str(SDF), removeHs=False)[0]
    config = Config(
        generation={
            "max_heavy_atom_delta_from_parent": 2,
            "min_parent_tanimoto": 0.55,
            "local_scaffold_hop_fraction": 0.0,
        },
        structural_filters={"forbidden_smarts": ["[F,Br]"], "required_final_smarts": ["[P]"]},
    )
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    reference = fp.GetFingerprint(Chem.RemoveHs(parent))
    batch = list(proposals(parent, config=config, limit=256))
    assert len(batch) == 256
    for p in batch:
        assert not p.site.startswith(("ring:", "linker:"))
        assert p.smiles == canonical(p.mol)
        assert not p.mol.HasProp("r_exp_dg")
        assert not p.mol.GetNumConformers()
        assert not Chem.GetFormalCharge(p.mol)
        assert not p.mol.HasSubstructMatch(Chem.MolFromSmarts("[F,Br,P]"))
        assert abs(p.mol.GetNumHeavyAtoms() - parent.GetNumHeavyAtoms()) <= 2
        assert DataStructs.TanimotoSimilarity(reference, fp.GetFingerprint(p.mol)) >= 0.55
        assert all(
            s.specified == Chem.StereoSpecified.Specified for s in Chem.FindPotentialStereo(p.mol)
        )
        Chem.SanitizeMol(p.mol)


def test_exhausted_fixed_ring_does_not_relax_constraints():
    parent = Chem.MolFromSmiles("c1ccccc1")
    config = Config(
        generation={
            "max_heavy_atom_delta_from_parent": 0,
            "min_parent_tanimoto": 0.0,
            "local_scaffold_hop_fraction": 1.0,
        }
    )
    assert not list(proposals(parent, fixed=tuple(range(6)), config=config))
    (hop,) = proposals(parent, config=config)
    assert hop.smiles == "c1ccncc1"


def test_structure_id_preserves_stereo_and_ignores_maps():
    left = Chem.MolFromSmiles("C[C@H](F)Br")
    mapped = Chem.AddHs(left)
    mapped.GetAtomWithIdx(2).SetAtomMapNum(5)
    assert canonical(left) == canonical(mapped)
    assert mapped.GetAtomWithIdx(2).GetAtomMapNum() == 5
    assert canonical(left) != canonical(Chem.MolFromSmiles("C[C@@H](F)Br"))


@pytest.mark.parametrize("smiles", ["C[NH3+]", "CC.Cl", "CC(F)Br", "C[SiH3]", "C[CH2]"])
def test_unsupported_parents_are_never_silently_edited(smiles):
    with pytest.raises(ValueError):
        list(proposals(Chem.MolFromSmiles(smiles)))


def test_duplicate_origins_and_attempts_are_observable_when_nothing_is_emitted():
    seed = Chem.SDMolSupplier(str(SDF))[0]
    initial = list(proposals(seed, limit=8))
    seen = {item.smiles for item in initial}
    duplicate, attempts = [], []
    rows = list(
        generate(
            seed,
            config=Config(),
            fixed=(),
            seed=42,
            seen=seen,
            limit=10,
            max_attempts=initial[-1].attempt,
            progress=attempts.append,
            on_duplicate=lambda smiles, site: duplicate.append((smiles, site)),
        )
    )
    assert rows == []
    assert attempts[-1] == initial[-1].attempt
    assert {smiles for smiles, _ in duplicate} == seen


def test_small_batch_samples_side_rings_and_chain_edits_near_the_seed():
    parent = Chem.SDMolSupplier(str(SDF))[0]
    batch = list(proposals(parent, limit=128))
    rings = parent.GetRingInfo().NumRings()
    assert any(p.mol.GetRingInfo().NumRings() > rings for p in batch[:12])
    assert any(sum(len(r) == 6 for r in p.mol.GetRingInfo().AtomRings()) >= 3 for p in batch)
    assert any(
        p.site.startswith("grow:") and p.mol.GetRingInfo().NumRings() == rings for p in batch
    )


def test_terminal_ring_edit_respects_fixed_atoms_and_filter_switches():
    parent = Chem.MolFromSmiles("Cc1ccccc1C1CC1")
    ring = (7, 8, 9)

    def draw(fixed, enabled):
        config = Config(
            generation={"min_parent_tanimoto": 0.0, "local_scaffold_hop_fraction": 0.0},
            predock_filter={"enabled": enabled},
        )
        return list(proposals(parent, fixed=fixed, config=config, limit=384))

    enabled = draw((), True)
    assert any(p.smiles == "Cc1ccccc1" for p in enabled)
    biaryl = Chem.MolFromSmarts("c1ccccc1-!@a1aaaaa1")
    assert any(p.site == "replace:6:7" and p.mol.HasSubstructMatch(biaryl) for p in enabled)
    assert not any("Br" in p.smiles for p in enabled)
    assert any("Br" in p.smiles for p in draw((), False))
    assert not any(p.site == "replace:6:7" for p in draw(ring, True))
