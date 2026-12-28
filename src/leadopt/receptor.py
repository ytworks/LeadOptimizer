"""Inspect the raw PDB first. Only publish a checked cuFEP-prepared receptor."""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable
from math import dist
from pathlib import Path
from tempfile import TemporaryDirectory

from fastmapper.pose import assess_pose, read_pocket
from fastmapper.receptor import WATER, pdb_records
from rdkit import Chem

# Mirrors cuFEP prep.protein.AMINO_ACIDS. Unknown residues must not reach
# PDBFixer's automatic replacement of non-standard residues.
_AMINO = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "HID",
    "HIE",
    "HIP",
    "HSD",
    "HSE",
    "HSP",
    "CYX",
    "CYM",
    "ASH",
    "GLH",
    "LYN",
}
_CAPS = {"ACE": "ACE", "NME": "NME", "NMA": "NME"}


def _scan(path: Path) -> dict[str, set[str]]:
    """Catch records the ordinary first-model, highest-occupancy reader would discard."""
    bonds = defaultdict(set)
    seen, serials = set(), set()
    model = ended = False
    segment = 0
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        record = line[:6].strip()
        if record == "MODEL":
            if model or seen:
                raise ValueError("Multiple receptor models are unsupported")
            model = True
        elif record in {"ENDMDL", "END"}:
            ended = True
        elif record == "TER":
            segment += 1
        elif record == "CONECT":
            src = line[6:11].strip()
            for index in range(11, 31, 5):
                if dst := line[index : index + 5].strip():
                    bonds[src].add(dst)
                    bonds[dst].add(src)
        elif record in {"ATOM", "HETATM"}:
            if ended:
                raise ValueError("Receptor atom after end of model")
            if line[16:17] != " ":
                raise ValueError("Unresolved receptor alternate location")
            key = segment, line[12:16].strip(), line[21:27]
            serial = line[6:11].strip()
            if not serial or key in seen or serial in serials:
                raise ValueError("Duplicate or missing receptor atom identifier")
            seen.add(key)
            serials.add(serial)
            if line[17:20].strip().upper() in WATER:
                raise ValueError("Input water would be removed by FastMapper")
    if not seen:
        raise ValueError("No receptor atoms")
    return bonds


def inspect_receptor(path: Path, ligand: Chem.Mol) -> dict:
    """Run the dry input gate without OpenMM, cuFEP, a GPU or writes."""
    bonds = _scan(path)
    residues = defaultdict(dict)
    atoms = {}
    heavy = 0
    for _, segment, record, line, xyz, occupancy in pdb_records(path):
        if record not in {"ATOM", "HETATM"}:
            continue
        name, residue = line[12:16].strip(), line[17:20].strip().upper()
        element = line[76:78].strip().upper() or name.lstrip("0123456789")[:1]
        if element not in {"H", "C", "O", "S", "N"}:
            raise ValueError(f"Unsupported receptor metal or element {element} in {residue}")
        if occupancy == 0:
            raise ValueError("Zero-occupancy receptor atom would be omitted from pose scoring")
        heavy += element != "H"
        serial = line[6:11].strip()
        atoms[serial] = name, element, residue, xyz
        residues[segment, line[17:27]][name] = serial

    molecule = Chem.RemoveAllHs(ligand)
    pocket = read_pocket(path, molecule)
    if pocket.excluded_residues:
        raise ValueError("Duplicate bound ligand in receptor PDB")
    if assess_pose(molecule, pocket)["clashes"]:
        raise ValueError("Seed clashes with receptor heavy atoms")

    caps, unknown = Counter(), Counter()
    previous = {}
    incomplete = []
    count = 0
    for (segment, label), members in residues.items():
        residue = label[:3].strip().upper()
        if residue in _CAPS:
            caps[_CAPS[residue]] += 1
        elif residue == "UNK":
            # TYK2 uses CONECT-linked, unnamed terminal caps. Their definitive
            # recognition belongs to cuFEP, before FastMapper removes CONECT.
            own = set(members.values())
            elements = sorted(atoms[k][1] for k in own if atoms[k][1] != "H")
            links = [(i, j) for i in own for j in bonds[i] - own]
            if len(links) != 1 or links[0][1] not in atoms:
                raise ValueError("Unrecognized UNK residue connectivity")
            i, j = links[0]
            kind = {("CCO", "C", "N"): "ACE", ("CN", "N", "C"): "NME"}.get(
                ("".join(elements), atoms[i][1], atoms[j][0])
            )
            if not kind or atoms[j][2] not in _AMINO:
                raise ValueError("Unrecognized UNK cap")
            unknown[kind] += 1
        elif residue in _AMINO:
            count += 1
            if not {"N", "CA", "C", "O"} <= members.keys():
                incomplete.append(label.strip())
            if segment in previous:
                left = previous[segment]
                if "C" in left and "N" in members:
                    a, b, limit = "C", "N", 1.6
                else:
                    a, b, limit = "CA", "CA", 4.2
                if (
                    a in left
                    and b in members
                    and dist(atoms[left[a]][3], atoms[members[b]][3]) > limit + 1e-6
                ):
                    raise ValueError(f"Internal receptor chain break before {label.strip()}")
            previous[segment] = members
        else:
            raise ValueError(f"Unsupported receptor residue or cofactor {label.strip()}")
    if not count:
        raise ValueError("No protein residues in receptor")
    warnings = []
    if unknown:
        warnings.append("UNK terminal caps require native recognition by cuFEP")
    if incomplete:
        warnings.append(f"Incomplete backbone requires native preparation: {', '.join(incomplete)}")
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "atoms": len(atoms),
        "heavy_atoms": heavy,
        "residues": count,
        "chains": len(previous),
        "caps": dict(caps),
        "unknown_caps": dict(unknown),
        "warnings": warnings,
    }


_NATIVE = """\
import json, sys
from dataclasses import asdict
from pathlib import Path
from cufep.prep.protein import prepare_protein
from fastmapper.receptor import check_receptor

source, target, report = map(Path, sys.argv[1:])
sequence = check_receptor(source)
protein = prepare_protein(source, ph=7.4, keep_water=True)
protein.write_pdb(target)
info = asdict(protein.report)
info.update(input_chains=protein.input_chains, sequence=sequence)
report.write_text(json.dumps(info, allow_nan=False))
"""


def _audit(before: dict, after: dict, native: dict) -> dict:
    if (
        not isinstance(native, dict)
        or not isinstance(native.get("sequence"), dict)
        or not native["sequence"]
    ):
        raise ValueError("Missing native receptor sequence report")
    sequence = native["sequence"].get("warnings")
    if not isinstance(sequence, list) or not all(isinstance(x, str) for x in sequence):
        raise ValueError("Missing or invalid receptor sequence warnings")
    for key in ("warnings", "notes", "chain_breaks", "caps_added", "protonation_assigned"):
        if not isinstance(native.get(key), list) or not all(
            isinstance(x, str) for x in native[key]
        ):
            raise ValueError(f"Missing or invalid cuFEP preparation field {key}")
    if native["chain_breaks"] or any(before[k] != after[k] for k in ("residues", "chains")):
        raise ValueError("Receptor chain changed during preparation")
    if after["heavy_atoms"] < before["heavy_atoms"]:
        raise ValueError("Receptor lost heavy atoms during preparation")
    if any(
        "made charged" in w or "non-standard residues replaced" in w for w in native["warnings"]
    ):
        raise ValueError("Unsupported change to receptor charge or residue identity")
    expected = Counter(before["caps"]) + Counter(before["unknown_caps"])
    expected.update(entry.split(" ", 1)[0] for entry in native["caps_added"])
    if after["unknown_caps"] or expected != after["caps"]:
        raise ValueError("Native preparation did not preserve receptor caps")
    warnings = before["warnings"] + native["warnings"] + sequence
    return {"input": before, "native": native, "prepared": after, "warnings": warnings}


def prepare_receptor(path: Path, destination: Path, ligand: Chem.Mol, run: Callable) -> dict:
    """Prepare once, and recheck both PDBs before accepting an existing preparation."""
    path, destination = path.resolve(), destination.resolve()
    if path == destination:
        raise ValueError("Cannot replace the original receptor")
    before = inspect_receptor(path, ligand)
    sidecar = destination.with_suffix(destination.suffix + ".json")
    if destination.exists():
        if not sidecar.is_file():
            raise ValueError("Unverified prepared receptor")
        saved = json.loads(sidecar.read_text())
        after = inspect_receptor(destination, ligand)
        if saved.get("input") != before or saved.get("prepared") != after:
            raise ValueError("Receptor changed on resume")
        return _audit(before, after, saved["native"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        target, report = Path(tmp) / "prepared.pdb", Path(tmp) / "report.json"
        run(
            ["cufep-python", "-I", "-c", _NATIVE, str(path), str(target), str(report)],
            cwd=destination.parent,
            stage="receptor_prepare",
            gpus=0,
        )
        result = _audit(before, inspect_receptor(target, ligand), json.loads(report.read_text()))
        if hashlib.sha256(path.read_bytes()).hexdigest() != before["sha256"]:
            raise ValueError("Input receptor changed during preparation")
        report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        report.replace(sidecar)
        target.replace(destination)
        return result
