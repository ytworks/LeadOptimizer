"""Use real FastMapper preflight and publication with synthetic native cuFEP data."""

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastmapper.engines.cufep import Adapter
from fastmapper.fep import prepare
from rdkit import Chem

from leadopt.adapters.cufep import validate_preparation
from leadopt.adapters.fastmapper import export_direct_bundle

RESERVED = {("ejm_31", "ejm_46")}


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FakeAdapter(Adapter):
    """Stand in for native system creation only. Inherit Adapter.finalize unchanged."""

    def __init__(self, folder, protein, ligands, *, platform):
        self.folder, self.platform = folder, platform
        self.protein = shutil.copyfile(protein, folder / "protein.pdb")
        self.receptor = (
            SimpleNamespace(
                solvation=SimpleNamespace(box_shape="cube"),
                backend=SimpleNamespace(name="cupotential"),
            ),
        )
        self.prepared, self.charges, self.records = {}, {}, {}
        for name, ligand in ligands.items():
            mol = Chem.Mol(ligand)
            mol.SetProp("_Name", name)
            self.records[name] = (Chem.MolToMolBlock(mol) + "$$$$\n").encode()
            self.charges[name] = [0.0] * mol.GetNumAtoms()

    def prepare(self, tag, name_a, name_b, mapping, smoke):
        prep = self.folder / tag / "prep"
        prep.mkdir(parents=True)
        legs = {}
        for leg in ("complex", "solvent"):
            for side in ("a", "b"):
                for suffix in ("_system.xml", "_topology.json", ".npz", ".pdb"):
                    (prep / f"{leg}_{side}{suffix}").write_bytes(b"fixture")
            endpoints = [{"lambda": x, "potential_kj_mol": -12.0} for x in (0, 1)]
            if smoke:
                for endpoint in endpoints:
                    endpoint.update(md_steps=10, final_potential_kj_mol=-13.0)
            legs[leg] = {"particles": 1000, "endpoints": endpoints}
        for side in ("a", "b"):
            (prep / f"ligand_{side}.json").write_text("{}")
        info = {
            "ligand_a": name_a,
            "ligand_b": name_b,
            "box_shape": "cube",
            "box_built_for_backend": "cupotential",
            "mapping_kartograf": mapping,
            "legs": {leg: {"mapping": mapping} for leg in legs},
            "made_from": {"protein_sha256": _digest(self.protein)},
        }
        (prep / "prep.json").write_text(json.dumps(info))
        self.prepared[tag] = (name_a, name_b)
        return {
            "heavy_mapping_exact": True,
            "native_mapping": sorted(mapping.items()),
            "all_atom_pairs": sorted(mapping.items()),
            "legs": legs,
        }


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    work = tmp_path_factory.mktemp("preflight")
    path = Path(__file__).parents[1] / "fixtures" / "tyk2" / "ligands.sdf"
    records = Chem.SDMolSupplier(str(path), removeHs=False)
    receptor = work / "pocket.pdb"
    receptor.write_text(
        "ATOM      1  CA  ALA A   1      -4.000  26.000 -22.000  1.00  0.00           C  \nEND\n"
    )
    root = work / "map"
    export_direct_bundle(
        {"ejm_31": records[0], "ejm_46": records[1]},
        parent_id="ejm_31",
        receptor=receptor,
        destination=root,
    )
    report = prepare(root, "cufep", adapter_class=FakeAdapter, smoke=True, platform="cuda")
    assert report["connected"], report["failed"]
    return root


@pytest.fixture
def root(published, tmp_path):
    return shutil.copytree(published, tmp_path / "map")


def test_accepts_only_reserved_original_ids_in_order(root):
    assert validate_preparation(root, reserved=RESERVED) == root / "cufep" / "component-0001.yaml"
    with pytest.raises(ValueError):
        validate_preparation(root, reserved={("ejm_46", "ejm_31")})


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("connected", False),
        ("production_platform", "cpu"),
        ("smoke_requested", False),
        ("smoke_tested", []),
        ("failed", [{"tag": "unexpected"}]),
        ("pruned", ["unexpected"]),
        ("excluded_inputs", ["unexpected"]),
        ("prepared.0.tag", "R00001"),
        ("prepared.0.b", "unexpected"),
        ("prepared.0.smoke", False),
        ("prepared.0.result.heavy_mapping_exact", False),
        ("prepared.0.result.native_mapping", []),
        ("prepared.0.result.all_atom_pairs", []),
        ("prepared.0.result.legs.solvent.endpoints", []),
        ("prepared.0.result.legs.complex.endpoints.0.potential_kj_mol", None),
        ("prepared.0.result.legs.solvent.endpoints.1.md_steps", 0),
    ],
)
def test_rejects_failed_or_changed_preflight(root, key, bad):
    path = root / "cufep" / "report.json"
    report = json.loads(path.read_text())
    obj = report
    *parents, field = key.split(".")
    for part in parents:
        obj = obj[int(part) if part.isdigit() else part]
    obj[field] = bad
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        validate_preparation(root, reserved=RESERVED)


def test_duplicate_edge_cannot_hide_in_reserved_set(root):
    path = root / "cufep" / "report.json"
    report = json.loads(path.read_text())
    report["prepared"].append(report["prepared"][0])
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        validate_preparation(root, reserved=RESERVED)


@pytest.mark.parametrize("file", ["common/manifest.json", "cufep/validated.json"])
def test_missing_integrity_record(root, file):
    (root / file).unlink()
    with pytest.raises(ValueError):
        validate_preparation(root, reserved=RESERVED)


def test_changed_manifest_bytes(root):
    path = root / "common" / "manifest.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        validate_preparation(root, reserved=RESERVED)


@pytest.mark.parametrize("change", ["unlisted", "wrong_hash", "divergent_legs", "cpu"])
def test_audits_inventory_and_native_inputs_even_if_rehashed(root, change):
    folder = root / "cufep"
    path = folder / "validated.json"
    checks = json.loads(path.read_text())
    if change == "unlisted":
        del checks[next(name for name in checks if name.endswith("solvent_b_system.xml"))]
    elif change == "wrong_hash":
        checks["protein.pdb"] = "0" * 64
    else:
        name = next(
            k for k in checks if k.endswith("prep.json" if change == "divergent_legs" else ".yaml")
        )
        data = json.loads((folder / name).read_text())
        if change == "divergent_legs":
            data["legs"]["complex"]["mapping"].popitem()
        else:
            data["backend"]["platform"] = "CPU"
        (folder / name).write_text(json.dumps(data))
        checks[name] = _digest(folder / name)
    path.write_text(json.dumps(checks))
    with pytest.raises(ValueError):
        validate_preparation(root, reserved=RESERVED)


def test_rejects_non_neutral_charges_even_if_rehashed(root):
    path = root / "cufep" / "charges.json"
    data = json.loads(path.read_text())
    for charges in data["charges"].values():
        charges[0] = 1.0
    path.write_text(json.dumps(data))
    shutil.copyfile(path, root / "common" / "charges" / "cufep.json")
    report = root / "cufep" / "report.json"
    report.write_text(
        json.dumps(dict(json.loads(report.read_text()), charges_sha256=_digest(path)))
    )
    with pytest.raises(ValueError):
        validate_preparation(root, reserved=RESERVED)


@pytest.mark.parametrize("tag", ["r_exp_dg", "exp_dg", "dG_exp"])
def test_rejects_experimental_metadata_even_if_rehashed(root, tag):
    folder = root / "cufep"
    sdf = folder / "ligands.sdf"
    sdf.write_text(sdf.read_text().replace("$$$$", f">  <{tag}>\n-7.5\n\n$$$$", 1))
    path = folder / "validated.json"
    checks = json.loads(path.read_text())
    checks["ligands.sdf"] = _digest(sdf)
    path.write_text(json.dumps(checks))
    with pytest.raises(ValueError):
        validate_preparation(root, reserved=RESERVED)


@pytest.mark.parametrize("script", ["run.sh", "analyze.sh"])
def test_rejects_launchers_targeting_other_components(root, script):
    path = root / "cufep" / script
    path.write_text(path.read_text().replace("0001", "0002"))
    with pytest.raises(ValueError):
        validate_preparation(root, reserved=RESERVED)
