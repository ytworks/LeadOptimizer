"""Read-only audit of a single prepared FastMapper / cuFEP network.

No input is repaired in place. A change to the graph requires a new reservation
and a fresh preparation. A passing audit does not itself launch production MD.
"""

import json
from pathlib import Path

import networkx as nx
import yaml
from fastmapper.engines.cufep import _CHECK, _config, _effective, _validate_ligand
from fastmapper.fep import _validated, load_bundle
from fastmapper.publication import digest, engine_lock
from rdkit import Chem

_CONFIG = "component-0001.yaml"
_RUN = "runs/0001"
_PREP_FILES = {"prep.json", "ligand_a.json", "ligand_b.json"} | {
    f"{leg}_{end}{suffix}"
    for leg in ("complex", "solvent")
    for end in ("a", "b")
    for suffix in ("_system.xml", "_topology.json", ".npz", ".pdb")
}


def _read(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Invalid object in {path.name}")
    return data


def _inventory(folder: Path, pairs: list[list[str]]) -> None:
    files = {"protein.pdb", "ligands.sdf", _CONFIG}
    if set(folder.glob("component-*.yaml")) != {folder / _CONFIG}:
        raise ValueError("Expected one cuFEP component")
    # FastMapper hashes native inputs, but its two launchers are outside validated.json.
    header = '#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\n'
    scripts = {
        "run.sh": header + _CHECK + f"cufep rbfe run {_CONFIG}\n",
        "analyze.sh": header + f"cufep rbfe analyze {_RUN}\n",
    }
    for name, expected in scripts.items():
        path = folder / name
        if path.is_symlink() or path.read_bytes() != expected.encode():
            raise ValueError(f"Unexpected cuFEP launcher: {name}")
    for a, b in pairs:
        directory = f"{_RUN}/edges/{a}~{b}/prep"
        if {p.name for p in (folder / directory).iterdir()} != _PREP_FILES:
            raise ValueError(f"Incomplete or unexpected native files for {a} -> {b}")
        files.update(f"{directory}/{name}" for name in _PREP_FILES)
    checks = _read(folder / "validated.json")
    if checks.keys() != files:
        raise ValueError("validated.json does not cover the reserved inputs exactly")
    for name in sorted(files):
        path = folder / name
        if path.resolve() != path or not path.is_file() or digest(path) != checks[name]:
            raise ValueError(f"cuFEP input changed after validation: {name}")


def _check_component(folder: Path, pairs: list[list[str]], mols: dict) -> str:
    _inventory(folder, pairs)
    cfg = _read(folder / _CONFIG)
    shape = cfg["solvation"]["box_shape"]
    expected = _config("protein.pdb", "ligands.sdf", _RUN, pairs)
    expected["backend"] = {"name": "cupotential", "platform": "CUDA"}
    expected["solvation"] = {"box_shape": shape}
    if shape not in ("cube", "dodecahedron") or cfg != expected:
        raise ValueError("Unexpected cuFEP protocol, production backend or graph")
    # The cuFEP SDF can differ in formatting. Compare the indexed molecules.
    records = list(Chem.SDMolSupplier(str(folder / "ligands.sdf"), removeHs=False))
    if len(records) != len(mols):
        raise ValueError("Unexpected number of cuFEP ligands")
    for name, record in zip(sorted(mols), records, strict=True):
        if (
            record is None
            or record.GetProp("_Name") != name
            or any(record.HasProp(tag) for tag in ("r_exp_dg", "exp_dg", "dG_exp"))
        ):
            raise ValueError(f"Unexpected cuFEP ligand record for {name}")
        _validate_ligand(mols[name], record)
    return shape


def _check_edge(prep: dict, edge: dict, row: dict, mols: dict, charges: dict) -> None:
    a, b = edge["a"], edge["b"]
    result = row["result"]
    if (prep["ligand_a"], prep["ligand_b"]) != (a, b) or result["heavy_mapping_exact"] is not True:
        raise ValueError(f"Endpoint or heavy mapping mismatch for {a} -> {b}")
    if set(prep["legs"]) != {"complex", "solvent"} or type(row["smoke"]) is not bool:
        raise ValueError("Invalid native legs or smoke-test record")
    native = {int(i): j for i, j in prep["mapping_kartograf"].items()}
    kept = _effective(mols[a], mols[b], native, prep)
    for name, mapping in [("native_mapping", native), ("all_atom_pairs", kept)]:
        if result[name] != [list(pair) for pair in sorted(mapping.items())]:
            raise ValueError(f"{name} disagrees with native preparation")
    # Reuse the pinned engine's finite endpoint, effective map, charge and MD checks.
    _validated(edge, result, mols, charges, smoke=row["smoke"])


def audit_resolved(strict: Path, gpus: int) -> None:
    """Check cuFEP's actual run settings before importing any edge under the protocol ID."""
    path = strict.parent / _RUN / "resolved_config.yaml"
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or redirected cuFEP resolved configuration")
    try:
        resolved = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError("Malformed cuFEP resolved configuration") from exc
    expected = _read(strict)
    for name in ("protein", "ligands"):
        expected["system"][name] = str(strict.parent / expected["system"][name])
    # FastMapper supplies a partial config. Check that cuFEP resolved
    # these protocol defaults, leaving the final window counts adaptive.
    expected.update(
        resources={"gpus": list(range(gpus))},
        sampling={
            "equilibration_ns": 1.0,
            "production_ns": 5.0,
            "repeats": 1,
            "rest2": {"scale": 1.5},
            "gcmc": {"enabled": True},
            "terminal_flip": {"enabled": True},
            "gamd": {"enabled": False},
        },
        lambda_schedule={"mode": "adaptive", "adaptive": {"initial_windows": 12, "legs": "each"}},
        analysis={"estimator": "mbar", "lrc": "none"},
        alchemy={"dummy_bonded_terms": "separated"},
    )

    def check(actual, wanted, name):
        if isinstance(wanted, dict) and isinstance(actual, dict):
            for key, value in wanted.items():
                check(actual.get(key), value, f"{name}.{key}")
        elif type(actual) is not type(wanted) or actual != wanted:
            raise ValueError(f"Unexpected cuFEP resolved configuration: {name}")

    check(resolved, expected, "config")


def _audit(root: Path, reserved: set[tuple[str, str]]) -> Path:
    folder = root / "cufep"
    manifest, mols = load_bundle(root)
    report = _read(folder / "report.json")
    labels = manifest["ligands"]
    if any(Chem.GetFormalCharge(m) or labels[k]["undefined_stereo"] for k, m in mols.items()):
        raise ValueError("cuFEP requires neutral ligands with defined stereo")
    edges = sorted(manifest["edges"], key=lambda edge: edge["tag"])
    pairs = [[e["a"], e["b"]] for e in edges]
    ids = {name: meta["id"] for name, meta in labels.items()}
    if len(set(ids.values())) != len(ids) or {(ids[a], ids[b]) for a, b in pairs} != reserved:
        raise ValueError("FastMapper inputs differ from reserved directed edges")
    graph = nx.Graph()
    graph.add_nodes_from(mols)
    graph.add_edges_from(pairs)
    if not nx.is_connected(graph) or manifest["excluded_inputs"]:
        raise ValueError("Expected one complete reserved component")
    checks = {
        "engine": "cufep",
        "production_platform": "cuda",
        "connected": True,
        "components": [sorted(mols)],
        "smoke_requested": True,
        "pruned": [],
        "failed": [],
        "excluded_inputs": [],
        "budget": manifest["budget"],
        "input_sha256": manifest["sha256"],
        "manifest_sha256": digest(root / "common/manifest.json"),
        "charges_sha256": digest(root / "common/charges/cufep.json"),
    }
    for key, expected in checks.items():
        if type(report[key]) is not type(expected) or report[key] != expected:
            raise ValueError(f"Unexpected cuFEP report field: {key}")
    if digest(folder / "charges.json") != report["charges_sha256"]:
        raise ValueError("Shared and prepared charges disagree")
    data = _read(folder / "charges.json")
    if (data["method"], data["units"]) != ("AM1-BCC", "elementary_charge") or data[
        "charges"
    ].keys() != mols.keys():
        raise ValueError("Invalid cuFEP charge inventory")
    protein_hash = manifest["sha256"]["protein.pdb"]
    if digest(folder / "protein.pdb") != protein_hash:
        raise ValueError("Receptor changed during preparation")

    def identity(row):
        return row["tag"], row["a"], row["b"]

    prepared = report["prepared"]
    if list(map(identity, prepared)) != list(map(identity, edges)):
        raise ValueError("Substituted, missing or duplicate cuFEP edge")
    shape = _check_component(folder, pairs, mols)
    tested, categories = set(), set()
    for row, edge in zip(prepared, edges, strict=True):
        a, b = edge["a"], edge["b"]
        category = "intermediate" if any(labels[k]["intermediate"] for k in (a, b)) else "original"
        categories.add(category)
        if row["smoke"]:
            tested.add(category)
        info = _read(folder / _RUN / "edges" / f"{a}~{b}" / "prep/prep.json")
        if (
            info["box_built_for_backend"] != "cupotential"
            or info["box_shape"] != shape
            or info["made_from"]["protein_sha256"] != protein_hash
        ):
            raise ValueError(f"Prepared backend, box or receptor changed for {a} -> {b}")
        _check_edge(info, edge, row, mols, data["charges"])
    if tested != categories or report["smoke_tested"] != sorted(tested):
        raise ValueError("Missing representative smoke test")
    return folder / _CONFIG


def validate_preparation(root: Path, *, reserved: set[tuple[str, str]]) -> Path:
    """Return a checked component path. Reservation pairs use original, directed IDs."""
    root = root.resolve()
    with engine_lock(root, "cufep"):
        try:
            return _audit(root, reserved)
        except (OSError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ValueError(f"Invalid or incomplete cuFEP preparation: {exc}") from exc
