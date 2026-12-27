"""CPU-only Kartograf probe. Run with the isolated cuFEP interpreter."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from fastmapper.engines.cufep import Adapter, _check_mapping, _config, _heavy
from fastmapper.fep import load_bundle
from fastmapper.publication import digest


def difference(left, right, expected, actual):
    """Retain the precise locations of differences in the published SDF frame."""
    changed = []
    for i, j in sorted(set(actual.items()) ^ set(expected.items())):
        a, b = left.GetAtomWithIdx(i), right.GetAtomWithIdx(j)
        changed.append(
            {
                "source": "kartograf" if actual.get(i) == j else "fastmapper",
                "i": i,
                "j": j,
                "elements": [a.GetSymbol(), b.GetSymbol()],
                "isotopes": [a.GetIsotope(), b.GetIsotope()],
                "distance_A": math.dist(
                    left.GetConformer().GetAtomPosition(i), right.GetConformer().GetAtomPosition(j)
                ),
            }
        )
    return changed


def inspect(folder):
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.mapping import MappingError, kartograf_mapping

    manifest, mols = load_bundle(folder)
    rejected = []
    common = folder / "common"
    with TemporaryDirectory() as private:
        adapter = Adapter(Path(private), common / "protein.pdb", mols, platform="cpu")
        for edge in manifest["edges"]:
            x, y = edge["a"], edge["b"]
            a, b = mols[x], mols[y]
            name_a, name_b = manifest["ligands"][x]["id"], manifest["ligands"][y]["id"]
            requested = dict(edge["all_atom_pairs"])
            _heavy(a, b, requested)
            cfg = RbfeConfig.model_validate(
                _config(common / "protein.pdb", common / "ligands.sdf", Path(private), [(x, y)])
            )
            left, right = adapter._load(x), adapter._load(y)
            try:
                actual = kartograf_mapping(left, right, cfg.mapping.settings())
            except MappingError as exc:
                reason = "no_native_mapping"
                message = str(exc)
                actual = {}
            else:
                # A malformed native map is an engine error. In particular,
                # never dereference an invalid SDF index to describe a mismatch.
                if not isinstance(actual, dict) or any(
                    type(i) is not int
                    or type(j) is not int
                    or not 0 <= i < a.GetNumAtoms()
                    or not 0 <= j < b.GetNumAtoms()
                    for i, j in actual.items()
                ):
                    raise ValueError(f"Invalid Kartograf indices for {name_a} -> {name_b}")
                try:
                    _check_mapping(a, b, requested, actual)
                except ValueError as exc:
                    message = str(exc)
                    reason = (
                        "element_mismatch"
                        if "different elements or isotopes" in message
                        else "native_mapping_mismatch"
                    )
                else:
                    continue
            rejected.append(
                {
                    "a": name_a,
                    "b": name_b,
                    "reason": reason,
                    "message": message,
                    "differences": difference(a, b, requested, actual),
                }
            )
    return {
        "manifest": digest(common / "manifest.json"),
        "checked": len(manifest["edges"]),
        "rejected": rejected,
    }


if __name__ == "__main__":
    print(json.dumps(inspect(Path.cwd()), allow_nan=False))
