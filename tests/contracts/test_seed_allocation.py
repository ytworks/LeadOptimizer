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
    run = SimpleNamespace(emit=lambda *args, **kwargs: None)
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
        work=None,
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
    v = biohop.Variant(product, "CCN", (), ({"atom_indices": [1]},), "", ())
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
