"""Whole-parent limits for BioHop waves and cross-seed duplicate handling."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from rdkit import Chem

from leadopt import generation_seeds
from leadopt.allocation import fep_limits, parent_quotas
from leadopt.chemistry import biohop
from leadopt.chemistry.generate import Proposal, canonical, core_signature
from leadopt.chemistry.poses import fixed_core
from leadopt.config import Config
from leadopt.generation_seeds import SeedPool
from leadopt.search import Parent
from leadopt.state import State, key


def _pool(tmp_path, cfg, fixed=False):
    sdf = Path(__file__).parents[1] / "fixtures/tyk2/ligands.sdf"
    mol = Chem.SDMolSupplier(str(sdf), removeHs=False)[0]
    core = fixed_core(mol, smarts="c1cccnc1" if fixed else None, indices=[])
    p = Parent("seed", mol, core, "")
    run = SimpleNamespace(emit=lambda *args, **kwargs: None, check=lambda: None)
    return SeedPool(p, 1, cfg, State(tmp_path / "state.sqlite", cfg), run, None, None, p)


def _draw(pool, count, *, offset=0, seen=None, origins=None, outside=None):
    used = []
    draws = pool.draw(
        count=count,
        resample=bool(offset),
        offset=offset,
        seen={canonical(pool.parent.mol)} if seen is None else seen,
        outside=(outside if outside is not None else lambda *args: None),
        origins=set() if origins is None else origins,
        progress=used.append,
        work=pool.db.path.parent / "generation",
    )
    assert used == sorted(used)
    return draws, used[-1] if used else 0


@pytest.mark.parametrize("fraction", [0.0, 0.5, 1.0])
def test_full_scale_slot_arithmetic_does_not_multiply_by_seeds(tmp_path, fraction):
    cfg = Config(biohop={"enabled": True, "template_fraction": fraction})
    pool = _pool(tmp_path, cfg)
    quotas = parent_quotas(cfg, ["A", "B", "C"])
    assert len(pool.eligible) == 36
    for parent in quotas.values():
        assert parent.initial + parent.resample == 10000
        for resample, n in enumerate((parent.initial, parent.resample)):
            shares = pool._quotas(n, resample=bool(resample))
            assert sum(shares.values()) == n
            assert shares.pop(pool.original.id, 0) == fraction * n
            if fraction < 1:
                assert len(shares) == 36 and max(shares.values()) - min(shares.values()) <= 1
                for sid in shares:
                    pool.seeds[sid].status = "selected"
    limits = fep_limits(cfg, remaining_edges=48)
    assert (limits.initial_endpoints, limits.held_endpoint) == (5, 1)
    assert limits.initial_edges + limits.held_edge == 8


def test_fixed_core_and_attempts_survive_resample_and_replay(tmp_path, monkeypatch):
    cfg = Config(
        biohop={"enabled": True, "max_seeds_per_parent": 2},
        generation={"proposals_per_parent": 24, "max_attempts_per_parent": 512},
    )
    pool = _pool(tmp_path, cfg, fixed=True)
    seen = {canonical(pool.parent.mol)}
    first, used = _draw(pool, 16, seen=seen)
    later, extra = _draw(pool, 8, seen=seen, offset=used)
    assert len(first) == 16 and len(later) == 8 and len(seen) == 25
    assert all(d.generator != "biohop" for d in later)
    assert sum(s.attempts for s in pool.seeds.values()) == used + extra <= 512
    assert sum(s.allocated for s in pool.seeds.values()) == 24
    for d in first + later:
        assert core_signature(d.mol, d.fixed) == pool.core
    monkeypatch.setattr(generation_seeds, "generate", lambda *a, **kw: pytest.fail("redraw"))
    replay = _pool(tmp_path, cfg, fixed=True)
    other = {canonical(pool.parent.mol)}
    a, before = _draw(replay, 16, seen=other)
    b, after = _draw(replay, 8, seen=other, offset=before)
    assert (before, after) == (used, extra)
    assert [(d.seed_id, d.smiles, d.attempt) for d in a + b] == [
        (d.seed_id, d.smiles, d.attempt) for d in first + later
    ]
    assert sum(s.attempts for s in replay.seeds.values()) == used + extra


def test_single_budget_across_filtered_sparse_waves(tmp_path, monkeypatch):
    cfg = Config(
        biohop={"enabled": True, "max_seeds_per_parent": 2},
        generation={"proposals_per_parent": 12, "max_attempts_per_parent": 12},
    )
    pool = _pool(tmp_path, cfg)
    calls = []

    def sparse(parent, *, max_attempts, progress, **kw):
        calls.append(max_attempts)
        progress(max_attempts)
        return []

    monkeypatch.setattr(generation_seeds, "generate", sparse)
    first, used = _draw(pool, 12)
    assert used == sum(calls) + len(first) == 12
    assert len(first) == 2 and len(calls) == 3
    assert _draw(pool, 5, offset=used) == ([], 0)
    assert len(calls) == 3


def test_equivalent_proposals_spend_one_slot_across_streams(tmp_path, monkeypatch):
    cfg = Config(
        biohop={"enabled": True, "max_seeds_per_parent": 2},
        generation={"min_parent_tanimoto": 0, "max_heavy_atom_delta_from_parent": 50},
    )
    pool = _pool(tmp_path, cfg)

    def same(*args, **kwargs):
        yield Proposal(Chem.MolFromSmiles("CCO"), "CCO", (), "grow:1", 1)

    monkeypatch.setattr(generation_seeds, "generate", same)
    origins = set()
    rows, _ = _draw(pool, 12, origins=origins)
    assert Counter(r.smiles for r in rows)["CCO"] == 1
    assert len(origins) == 2
    assert {r[:4] for r in origins} == {("S" + key("CCO")[:24], 1, "seed", "grow:1")}
    assert len({r[4] for r in origins}) == 2


def test_distant_seed_can_return_to_template_neighborhood(tmp_path, monkeypatch):
    cfg = Config(biohop={"enabled": True, "template_fraction": 0.0})
    product = Chem.MolFromSmiles("CCN")
    site = {"atom_indices": [1], "reason": "", "fixed": []}
    v = biohop.Variant(product, "CCN", (), (site,), "", ())
    monkeypatch.setattr(biohop, "enumerate_variants", lambda *a: ([v], []))
    pool = _pool(tmp_path, cfg)

    def back(molecule, *, template, **kwargs):
        assert canonical(molecule) == "CCN"
        alternative = Chem.Mol(template)
        next(a for a in alternative.GetAtoms() if a.GetSymbol() == "Cl").SetAtomicNum(9)
        yield Proposal(alternative, canonical(alternative), (), "grow:0", 1)

    monkeypatch.setattr(generation_seeds, "generate", back)
    rejected = []
    rows, _ = _draw(pool, 2, outside=lambda *args: rejected.append(args))
    assert len(rows) == 1 and rows[0].seed_id == pool.eligible[0].id
    assert rows[0].generator == "rdkit_local"
    assert rejected[0][3:5] == ("CCN", "heavy_atom_delta")
    assert rejected[0][-1] == rows[0].seed_id


def test_limited_slots_prefer_compatible_cores_but_keep_all_seeds(tmp_path):
    from rdkit.Chem import rdFMCS

    cfg = Config(biohop={"enabled": True, "max_seeds_per_parent": 2})
    pool = _pool(tmp_path, cfg)
    sizes = {
        s.id: rdFMCS.FindMCS([pool.heavy, s.variant.mol], ringMatchesRingOnly=True).numAtoms
        for s in pool.eligible
    }
    assert sum(size < 11 for size in sizes.values()) == 14
    selected = set(pool._quotas(24)) - {pool.original.id}
    assert len(selected) == 2 and all(sizes[sid] >= 11 for sid in selected)


def test_fixed_site_only_attributes_the_valid_symmetric_route(tmp_path):
    pool = _pool(tmp_path, Config(biohop={"enabled": True}))
    variants, _ = biohop.enumerate_variants(pool.parent.mol, (10,), pool.config)
    product = next(v for v in variants if v.routes[0]["rule_id"] == "FG010-F")
    seed = pool._seed(product)
    metadata = seed.origin(SimpleNamespace(generator="biohop", similarity=0.9))
    assert len(product.routes) == 2 and product.routes[1]["reason"] == "fixed_core_mismatch"
    assert metadata["biohop_atom_indices"] == ((20,),)
    assert metadata["biohop_rule_ids"] == ("FG010-F",)
    assert metadata["biohop_reference_ids"] == (tuple(product.routes[0]["reference_ids"]),)


def test_resample_can_be_first_wave_with_biohop_slots(tmp_path):
    cfg = Config(biohop={"enabled": True, "max_seeds_per_parent": 2})
    pool = _pool(tmp_path, cfg)
    seen = {canonical(pool.parent.mol)}
    first, used = _draw(pool, 1, seen=seen)
    assert [d.seed_id for d in first] == [pool.original.id]
    later, extra = _draw(pool, 10, seen=seen, offset=used)
    assert sum(d.generator == "biohop" for d in later) == 2
    assert sum(d.seed_id == pool.original.id for d in later) == 5
    assert sum(s.attempts for s in pool.seeds.values()) == used + extra


def test_reserve_an_attempt_for_the_original_after_rejected_products(tmp_path, monkeypatch):
    cfg = Config(
        biohop={"enabled": True, "template_fraction": 0.1, "max_seeds_per_parent": 2},
        generation={
            "proposals_per_parent": 6,
            "max_attempts_per_parent": 6,
            "min_parent_tanimoto": 1,
        },
    )
    pool = _pool(tmp_path, cfg)

    def empty(*args, max_attempts, progress, **kw):
        assert max_attempts > 0
        progress(max_attempts)
        return []

    monkeypatch.setattr(generation_seeds, "generate", empty)
    draws, used = _draw(pool, 6)
    assert not draws and used == 6
    assert pool.original.attempts == 1
    assert sum(s.attempts for s in pool.seeds.values()) == used
    assert sum(s.allocated for s in pool.seeds.values()) == 6


def test_last_attempt_does_not_reassign_unused_slots(tmp_path, monkeypatch):
    cfg = Config(
        biohop={"enabled": True, "max_seeds_per_parent": 1},
        generation={
            "proposals_per_parent": 10,
            "max_attempts_per_parent": 10,
            "min_parent_tanimoto": 0,
            "max_heavy_atom_delta_from_parent": 50,
        },
    )
    pool = _pool(tmp_path, cfg)

    def partial(mol, *, max_attempts, limit, progress, **kw):
        parent = canonical(mol) == pool.original.variant.smiles
        for i in range(1, 1 + (2 if parent else limit)):
            text = ("O" if parent else "N") + "C" * i
            child = Chem.MolFromSmiles(text)
            yield Proposal(child, canonical(child), (), "grow:1", i)
        progress(max_attempts)

    monkeypatch.setattr(generation_seeds, "generate", partial)
    draws, used = _draw(pool, 10)
    assert len(draws) == 7 and used == 10
    assert pool.original.allocated == 5
    assert sum(s.allocated for s in pool.seeds.values()) == 10


def test_direct_product_can_receive_unused_generation_slots(tmp_path, monkeypatch):
    cfg = Config(biohop={"enabled": True, "max_seeds_per_parent": 1})
    pool = _pool(tmp_path, cfg)
    real = generation_seeds.generate

    def sparse(mol, **kwargs):
        if canonical(mol) != pool.original.variant.smiles:
            yield from real(mol, **kwargs)

    monkeypatch.setattr(generation_seeds, "generate", sparse)
    draws, _ = _draw(pool, 2)
    assert [d.generator for d in draws] == ["biohop", "rdkit_local"]
    assert draws[0].seed_id == draws[1].seed_id
    assert pool.seeds[draws[0].seed_id].allocated == 2


def test_duplicate_keeps_another_site_and_omits_identity_and_self(tmp_path, monkeypatch):
    cfg = Config(
        biohop={"enabled": True, "template_fraction": 1},
        generation={"min_parent_tanimoto": 0, "max_heavy_atom_delta_from_parent": 50},
    )
    pool = _pool(tmp_path, cfg)

    def repeat(mol, *, seen, on_duplicate, **kw):
        on_duplicate(canonical(mol), "replace:1:0")
        if "CCO" not in seen:
            yield Proposal(Chem.MolFromSmiles("CCO"), "CCO", (), "grow:1", 1)
        on_duplicate("CCO", "grow:1")
        on_duplicate("CCO", "grow:2")

    monkeypatch.setattr(generation_seeds, "generate", repeat)
    seen, origins = {pool.original.variant.smiles}, set()
    draws, used = _draw(pool, 3, origins=origins, seen=seen)
    assert len(draws) == 1
    _draw(pool, 2, origins=origins, seen=seen, offset=used)
    assert origins == {("S" + key("CCO")[:24], 1, "seed", "grow:2", pool.original.id)}
