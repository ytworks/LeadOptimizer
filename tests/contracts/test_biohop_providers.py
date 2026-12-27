"""Generation poses are local to each seed. The neighborhood belongs to the template."""

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom
from test_flowr import response

from leadopt.adapters import flowr
from leadopt.chemistry import biohop
from leadopt.chemistry.generate import canonical, generate
from leadopt.config import Config
from leadopt.generation_seeds import SeedPool
from leadopt.search import Parent
from leadopt.state import State


def _pose(text):
    mol = Chem.AddHs(Chem.MolFromSmiles(text))
    assert rdDistGeom.EmbedMolecule(mol, randomSeed=42) == 0
    return Chem.RemoveHs(mol)


def test_rdkit_fragment_size_and_similarity_use_comparison_template():
    seed = Chem.MolFromSmiles("NCC")
    template = Chem.AddHs(Chem.MolFromSmiles("OCCc1ccccc1"))
    cfg = Config(
        generation={"max_heavy_atom_delta_from_parent": 0, "local_scaffold_hop_fraction": 0}
    )
    # A six-atom extension is the right size for the template. Its similarity
    # is 0.52 to the template but only 0.16 to the molecule used for editing.
    draws = generate(
        seed,
        template=template,
        config=cfg,
        seed=42,
        limit=4,
        max_attempts=128,
        seen={canonical(template)},
        fixed=(),
    )
    smiles = {d.smiles for d in draws}
    assert "NCCc1ccccc1" in smiles
    assert all(Chem.MolFromSmiles(s).GetNumHeavyAtoms() == 9 for s in smiles)


def test_flowr_filters_against_template_but_masks_the_seed():
    seed = _pose("NCC")
    template = Chem.AddHs(Chem.MolFromSmiles("OCCc1ccccc1"))
    cfg = Config(generation={"provider": "flowr_root", "max_heavy_atom_delta_from_parent": 0})
    job = {"mode": "substructure_inpainting", "change_atoms": [2]}
    rejected = []

    def draw(child):
        return flowr.accept(
            seed, child, (0,), job, cfg, 1, lambda *row: rejected.append(row[3]), template=template
        )

    child = _pose("NCCc1ccccc1")
    for i in (0, 1):
        child.GetConformer().SetAtomPosition(i, seed.GetConformer().GetAtomPosition(i))
    assert draw(child).fixed == (0,)
    assert draw(_pose("NCO")) is None
    assert draw(_pose("NCCCCCCCC")) is None
    child.GetConformer().SetAtomPosition(0, (20.0, 0.0, 0.0))
    assert draw(child) is None
    assert rejected == ["heavy_atom_delta", "parent_similarity", "retained_core"]


@pytest.mark.parametrize("provider", ["flowr_root", "hybrid"])
@pytest.mark.parametrize("failed", [None, "CCS"])
def test_seed_poses_isolate_model_draws_and_replay(tmp_path, monkeypatch, provider, failed):
    cfg = Config(
        biohop={"enabled": True, "template_fraction": 1 / 3},
        generation={
            "provider": provider,
            "flowr_mode": "scaffold_hopping",
            "min_parent_tanimoto": 0,
            "proposals_per_parent": 9,
            "max_attempts_per_parent": 120,
        },
    )
    parent = Parent("P", _pose("CCO"), (), "A")
    initial = Parent("seed", _pose("CCC"), (), "")
    receptor = tmp_path / "protein.pdb"
    receptor.write_text("END\n")
    db = State(tmp_path / "state.sqlite", cfg)
    pose_calls, model_calls = {}, Counter()

    def variants(*args):
        route = {
            "rule_id": "R",
            "atom_indices": [2],
            "reference_ids": ["X"],
            "fixed": [],
            "reason": "",
        }
        return [
            biohop.Variant(Chem.MolFromSmiles(s), s, (), (route,), "", ()) for s in ("CCN", "CCS")
        ], []

    def pose(v, reference, protein, box, first, core, config, seed):
        assert reference is parent.mol and first is initial.mol
        assert not v.mol.GetNumConformers() and v.smiles not in pose_calls
        pose_calls[v.smiles] = seed
        if v.smiles == failed:
            raise ValueError("outside_box")
        return _pose(v.smiles)

    monkeypatch.setattr(biohop, "enumerate_variants", variants)
    monkeypatch.setattr(biohop, "pose_for_variant", pose)

    class Worker:
        analysis_only = False

        def emit(self, *args, **kwargs):
            pass

        def check(self):
            assert not self.analysis_only

        def __call__(self, argv, *, cwd, stage, gpus):
            assert not self.analysis_only and stage == "generation_flowr" and gpus == 1
            request = json.loads(Path(argv[2]).read_text())
            source = Chem.SDMolSupplier(request["ligand"])[0]
            text = canonical(source)
            assert source.GetConformer().Is3D() and text != failed
            (job,) = request["jobs"]
            with Chem.SDWriter(request["output"]) as writer:
                for i in range(job["count"]):
                    child = _pose("F" + "C" * model_calls[text] + text)
                    child.SetIntProp("job_index", 0)
                    child.SetIntProp("sample_index", i)
                    child.SetProp("mode", job["mode"])
                    writer.write(child)
                    model_calls[text] += 1
            report = dict(response(), attempts=job["count"], written=job["count"])
            return SimpleNamespace(stdout=json.dumps(report))

    run = Worker()
    work = tmp_path / "generation"

    def draw():
        pool = SeedPool(parent, 2, cfg, db, run, receptor, None, initial)
        draws = pool.draw(
            count=9,
            resample=False,
            offset=0,
            seen={"CCO"},
            outside=pytest.fail,
            origins=set(),
            progress=lambda n: None,
            work=work,
        )
        assert len({d.smiles for d in draws}) == len(draws) == 9
        assert sum(s.attempts for s in pool.seeds.values()) <= 120
        assert {d.smiles for d in draws if d.generator == "biohop"} == {"CCN", "CCS"}
        assert not any(d.mol.GetNumConformers() for d in draws if d.generator == "biohop")
        for s in pool.eligible:
            if s.variant.smiles == failed:
                assert (s.status, s.pose_status) == ("pose_failed", "outside_box")
                assert not (work / s.id).exists()
            else:
                assert s.pose_status == "verified"
                assert any(d.seed_id == s.id and d.generator == "flowr_root" for d in draws)
        assert any(d.generator == "rdkit_local" for d in draws) == (provider == "hybrid")
        return [(d.seed_id, d.smiles, d.generator, d.attempt) for d in draws], pool

    first, pool = draw()
    assert len(set(pose_calls.values())) == 2
    assert set(model_calls) == {"CCO", "CCN", "CCS"} - {failed}
    reports = list(work.glob("*/round-0000/draw-00000000/report.json"))
    assert {p.parents[2].name for p in reports} == {
        s.id for s in pool.seeds.values() if s.variant.smiles != failed
    }
    assert len({json.loads(p.read_text())["request"] for p in reports}) == len(reports)
    run.analysis_only = True
    monkeypatch.setattr(flowr, "generate", lambda *a, **kw: pytest.fail("repeated provider"))
    assert draw()[0] == first
    parent.mol.GetConformer().SetAtomPosition(0, (10, 10, 10))
    with pytest.raises(ValueError, match="Stale or damaged checkpoint"):
        draw()


@pytest.mark.parametrize("provider", ["flowr_root", "hybrid"])
@pytest.mark.parametrize("count,fraction", [(6, 0), (2, 0.5)])
def test_seed_with_failed_pose_is_replaced_before_model_inference(
    tmp_path, monkeypatch, provider, count, fraction
):
    cfg = Config(
        biohop={"enabled": True, "template_fraction": fraction, "max_seeds_per_parent": 1},
        generation={"provider": provider, "min_parent_tanimoto": 0},
    )
    parent = Parent("P", _pose("CCO"), (), "A")
    route = {"rule_id": "R", "atom_indices": [2], "reference_ids": [], "reason": "", "fixed": []}
    variants = [
        biohop.Variant(Chem.MolFromSmiles(s), s, (), (route,), "", ()) for s in ("CCN", "CCS")
    ]
    tried, sampled = [], []

    def pose(v, *args):
        tried.append(v.smiles)
        if len(tried) == 1:
            raise ValueError("receptor_clash")
        return _pose(v.smiles)

    def generate(mol, *, limit, **kwargs):
        if canonical(mol) == "CCO":
            return
        sampled.append(canonical(mol))
        for i in range(1, limit + 1):
            child = _pose("C" * i + "F")
            yield flowr.Proposal(child, canonical(child), (), "flowr:growing:", i)

    monkeypatch.setattr(biohop, "enumerate_variants", lambda *args: (variants, []))
    monkeypatch.setattr(biohop, "pose_for_variant", pose)
    monkeypatch.setattr(flowr, "generate", generate)
    run = SimpleNamespace(check=lambda: None, emit=lambda *args, **kw: None)
    pool = SeedPool(parent, 1, cfg, None, run, None, None, parent)
    draws = pool.draw(
        count=count,
        resample=False,
        offset=0,
        seen={"CCO"},
        outside=pytest.fail,
        origins=set(),
        progress=lambda _: None,
        work=tmp_path,
    )
    assert len(tried) == 2 and sampled == [tried[1]]
    assert len(draws) == count and len({row.seed_id for row in draws}) == 1
    assert draws[0].smiles == tried[1] and draws[0].generator == "biohop"
    failed = next(s for s in pool.eligible if s.variant.smiles == tried[0])
    assert failed.status == "pose_failed" and failed.pose_status == "receptor_clash"
    assert failed.allocated == failed.attempts == 0
