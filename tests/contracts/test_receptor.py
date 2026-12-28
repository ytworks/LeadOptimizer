"""Dry PDB checks and publication of a simulated native receptor preparation."""

import json
from pathlib import Path

import pytest
from rdkit import Chem

from leadopt.receptor import inspect_receptor, prepare_receptor


@pytest.fixture
def ligand():
    mol = Chem.MolFromSmiles("CCO")
    conf = Chem.Conformer(3)
    for i, xyz in enumerate([(0, 0, 0), (1.5, 0, 0), (2.7, 0.6, 0.3)]):
        conf.SetAtomPosition(i, xyz)
    mol.AddConformer(conf)
    return mol


def atom(serial=1, name="CA", residue="ALA", xyz=(0, 0, 5), *, element="C", number=1, alt=" "):
    record = "ATOM" if residue == "ALA" else "HETATM"
    x, y, z = xyz
    return (
        f"{record:6s}{serial:5d} {name:>4}{alt}{residue:3s} A{number:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2}\n"
    )


@pytest.mark.parametrize(
    ("pdb", "error"),
    [
        (atom(alt="B"), "alternate"),
        (atom() * 2, "Duplicate"),
        (atom() + atom(2).replace("  CA ", " CA  "), "Duplicate"),
        ("MODEL 1\n" + atom() + "ENDMDL\nMODEL 2\n" + atom(), "Multiple"),
        (atom(xyz=(0, 0, 50)), "coordinate frames"),
        (atom(xyz=(1, 0, 0)), "clashes"),
        (atom() + atom(2, "CA", xyz=(9, 0, 5), number=2), "chain break"),
        (atom() + atom(2, "ZN", "ZN", element="Zn", number=2), "metal"),
        (atom() + atom(2, "C1", "NAD", number=2), "cofactor"),
        (atom() + atom(2, "N1", "UNK", element="N", number=2), "UNK"),
        (atom() + atom(2, "O", "HOH", element="O", number=2), "water"),
        (atom().replace("1.00", "0.00"), "occupancy"),
    ],
)
def test_invalid_receptors_never_start_native_preparation(tmp_path, ligand, pdb, error):
    source = tmp_path / "protein.pdb"
    source.write_text(pdb)
    with pytest.raises(ValueError, match=error):
        prepare_receptor(source, tmp_path / "prepared.pdb", ligand, pytest.fail)


def test_duplicate_bound_ligand_is_not_implicitly_removed(tmp_path, ligand):
    path = tmp_path / "protein.pdb"
    path.write_text(
        atom()
        + "".join(
            atom(i + 2, f"{element}{i}", "LIG", xyz, number=2, element=element)
            for i, (element, xyz) in enumerate(
                zip("CCO", ligand.GetConformer().GetPositions(), strict=True)
            )
        )
    )
    with pytest.raises(ValueError, match="Duplicate bound ligand"):
        inspect_receptor(path, ligand)


@pytest.fixture
def capped(tmp_path):
    source = tmp_path / "source.pdb"
    source.write_text(
        atom(name="C")
        + atom(2, "N1", "UNK", (0, 1.3, 5), element="N", number=2)
        + atom(3, "C1", "UNK", (0, 2.7, 5), number=2)
        + "CONECT    2    1    3\nEND\n"
    )
    return source, tmp_path / "work" / "clean.pdb"


def native(cap="NME", **changes):
    def run(argv, *, cwd, stage, gpus):
        assert argv[:3] == ["cufep-python", "-I", "-c"]
        assert "prepare_protein(source, ph=7.4, keep_water=True)" in argv[3]
        assert (stage, gpus) == ("receptor_prepare", 0)
        original, destination, report = map(Path, argv[-3:])
        assert destination.parent.parent == cwd
        destination.write_text(original.read_text().replace("UNK", cap))
        details = {
            "chain_breaks": [],
            "caps_added": [],
            "warnings": [],
            "notes": [],
            "sequence": {"warnings": []},
            "protonation_assigned": [],
            **changes,
        }
        report.write_text(json.dumps(details))

    return run


def test_recognized_cap_and_hash_bound_preparation_are_reusable(capped, ligand):
    source, target = capped
    original = source.read_bytes()
    info = inspect_receptor(source, ligand)
    assert info["unknown_caps"] == {"NME": 1}
    assert any("native recognition" in warning for warning in info["warnings"])
    result = prepare_receptor(source, target, ligand, native())
    assert result["prepared"]["caps"] == {"NME": 1}
    assert source.read_bytes() == original
    assert prepare_receptor(source, target, ligand, pytest.fail) == result
    target.write_bytes(target.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed on resume"):
        prepare_receptor(source, target, ligand, pytest.fail)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"cap": "UNK"}, "caps"),
        ({"cap": "ACE"}, "caps"),
        ({"chain_breaks": ["A 1"]}, "chain changed"),
        ({"warnings": ["neutral COOH terminus made charged"]}, "charge"),
        ({"caps_added": None}, "caps_added"),
        ({"sequence": {}}, "sequence"),
    ],
)
def test_bad_native_preparation_is_never_published(capped, ligand, options, error):
    source, target = capped
    with pytest.raises(ValueError, match=error):
        prepare_receptor(source, target, ligand, native(**options))
    assert not target.exists()
    assert not target.with_suffix(".pdb.json").exists()
