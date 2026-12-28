"""Out-of-range edits are auditable without becoming proposals or consuming GPU slots."""

import csv
from pathlib import Path
from unittest.mock import Mock

import pytest
from rdkit import Chem

from leadopt.adapters import flowr
from leadopt.config import Config
from leadopt.search import Search

DATA = Path(__file__).resolve().parents[1] / "fixtures/tyk2/ligands.sdf"


@pytest.mark.parametrize("provider", ["rdkit_local", "flowr_root", "hybrid"])
def test_outside_hops_written_once_on_replay_and_never_docked(tmp_path, provider, monkeypatch):
    seed = Chem.SDMolSupplier(str(DATA))[0]
    child = Chem.Mol(seed)
    next(a for a in child.GetAtoms() if a.GetSymbol() == "Cl").SetAtomicNum(35)
    monkeypatch.setattr(flowr, "_samples", lambda *args: {(0, 0): child})
    config = Config(
        generation={
            "provider": provider,
            "flowr_mode": "scaffold_hopping",
            "max_attempts_per_parent": 12,
            "proposals_per_generation": 4,
            "proposals_per_parent": 4,
            "min_parent_tanimoto": 1.0,
            "local_scaffold_hop_fraction": 1.0,
        }
    )
    path = tmp_path / "generations/0001/outside_neighborhood.csv"
    for replay in range(2):
        run = Mock()
        controller = Search(tmp_path, config, run, seed, (), None, tmp_path / "target.pdb", "test")
        controller.offsets = {"seed": 0}
        controller.attempts = controller.offsets.copy()
        controller.cores = {}
        records = {}
        assert controller._generate(1, {"seed": controller.seed}, False, records) == {"seed": []}
        assert not records and not controller.budget.counts().started
        run.assert_not_called()
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        assert rows and len({r["attempt"] for r in rows}) == len(rows)
        assert all(
            r["parent_pose_id"] == "seed"
            and r["reason"] == "parent_similarity"
            and float(r["parent_tanimoto"]) < 1
            and Chem.MolFromSmiles(r["smiles"])
            for r in rows
        )
        if provider != "rdkit_local":
            assert rows[0]["edit_site"].startswith("flowr:scaffold_hopping")
        if provider != "flowr_root":
            assert any(r["edit_site"].startswith(("ring:", "linker:")) for r in rows)
        if not replay:
            first = path.read_bytes()
        assert path.read_bytes() == first
