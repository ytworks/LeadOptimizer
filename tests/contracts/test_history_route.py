"""Extend a QC-connected pose instead of paying for the same prefix twice."""

from types import SimpleNamespace

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from leadopt.adapters import native
from leadopt.adapters.history import extension, prefix
from leadopt.adapters.results import QCReport
from leadopt.config import Config
from leadopt.generation_csv import GenerationRecord
from leadopt.network import Observation, fit_network
from leadopt.search import Parent, Search
from leadopt.selection import Candidate


def pose(smiles, shift):
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    conf = mol.GetConformer()
    conf.Set3D(True)
    conf.SetPositions(conf.GetPositions() + [shift, 0, 0.1])
    return mol


def test_reverse_prefix_and_invalid_edges():
    edges = [
        Observation("e", "seed", "P", -0.8, 0.2, "v"),
        Observation("bad", "P", "X", 1, 0.1, "old"),
    ]
    fit = fit_network("seed", edges, protocol="v")
    assert prefix("P", "seed", fit, edges) == (("P", "seed"), ("e",))
    assert prefix("P", "X", fit, edges) is None
    cycle = [
        *edges,
        Observation("f", "seed", "I", 0, 0.1, "v"),
        Observation("g", "I", "P", 8, 0.1, "v"),
    ]
    assert prefix("P", "seed", fit_network("seed", cycle, protocol="v"), cycle) is None


def test_previously_checked_parent_can_supply_one_edge_even_when_one_slot_is_left(tmp_path):
    p = pose("Fc1ccc(F)cc1", 0)
    c = pose("Clc1ccc(Cl)cc1", 1.8)
    old = pose("Fc1ccc(Cl)cc1", 0.9)
    pocket = tmp_path / "pocket.pdb"
    pocket.write_text(
        "ATOM      1  CA  ALA A   1       1.000   2.000   7.000  1.00  0.00           C  \nEND\n"
    )
    cfg = Config(mapping={"intermediates": "bridge"})
    route = extension(p, c, {"seed": old}, pocket, cfg)
    assert route == "seed" and extension(p, old, {"existing": c}, pocket, cfg) is None
    runner = SimpleNamespace(emit=lambda *a, **k: None, check_rbfe=lambda n: None)
    search = Search(tmp_path, cfg, runner, old, (), None, pocket, "v")
    search.poses = {"seed": old, "P": p}
    search.observations = [Observation("old", "seed", "P", -0.8, 0.2, "v")]
    search.repair_remaining = 0
    records = {"C": GenerationRecord(Candidate("S", "C", "P", 2, "L", c), "C", "b", -8.0)}

    def compute(job, n, rows):
        assert len(job.edges) == 1 and job.paths["C"] == ("seed", "C")
        search.db.reserve(n, job, "v")
        (calc,) = job.calculations
        search._record(
            job, n, rows, QCReport((Observation(calc, "seed", "C", -1.3, 0.1, "v"),), {})
        )
        return True

    search._compute = compute
    search._evaluate(2, {"P": Parent("P", p, (), "L")}, records, {"P": ["C"]}, "first", 1, 1)
    assert search.db.count() == 1
    assert records["C"].candidate.parent_pose_id == "P"
    assert records["C"].fep_path == ("P", "seed", "C")
    assert records["C"].fep_reused and records["C"].reused_ids == ("old",)
    assert len(records["C"].fep_attempt_ids) == 1
    assert search._fit().contrast("P", "C").ddg == pytest.approx(-0.5)
    assert search._fit().contrast("P", "C").se == pytest.approx(0.05**0.5)
    altered = pose("Fc1ccc(Cl)cc1", 1.2)
    wrong = native.NativePlan(
        tmp_path,
        ("C",),
        {"C": ("seed", "C")},
        (("seed", "C"),),
        {"seed": altered, "C": c},
        {},
        {"extra": ("seed", "C")},
        "hash",
    )
    with pytest.raises(ValueError, match="pose"):
        search._check_anchors(wrong, records)


@pytest.mark.parametrize(
    "seed_shift,docked_shift,bundle_shift,transfer_limit",
    [
        (0.20, 0.0, 0.0, 1.0),
        (0.0, 0.0, 0.20, 1.0),
        (0.0, 0.0, 0.00004, 0.00001),
        (0.0, 0.49998, 0.50002, 1.0),
    ],
)
def test_first_bundle_must_recheck_seed_endpoint_and_core_before_preflight(
    tmp_path, seed_shift, docked_shift, bundle_shift, transfer_limit
):
    cfg = Config(docking={"max_pose_transfer_rmsd_A": transfer_limit})
    core = tuple(range(1, 7))
    seed = pose("Fc1ccccc1", 0)
    search = Search(tmp_path, cfg, None, seed, core, None, None, "v")
    search.cores = {"C": core}
    candidate = Candidate("S", "C", "seed", 1, "L", pose("Clc1ccccc1", docked_shift))
    records = {"C": GenerationRecord(candidate, "C", "batch", -8.0)}
    job = SimpleNamespace(
        poses={"seed": pose("Fc1ccccc1", seed_shift), "C": pose("Clc1ccccc1", bundle_shift)},
        paths={"C": ("seed", "C")},
    )
    with pytest.raises(ValueError, match="pose|fixed core"):
        search._check_anchors(job, records)
