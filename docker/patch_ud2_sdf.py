"""Apply a single checked change to Uni-Dock2 0.6.3 inside the image only."""

import hashlib
import json
from pathlib import Path

from unidock_processing.unidocktools import unidock_ligand_topology_builder as reader

lock = json.loads(Path(__file__).with_name("dependencies.lock.json").read_text())["sha256"]
path = Path(reader.__file__)
source = path.read_bytes()
if hashlib.sha256(source).hexdigest() != lock["ud2_topology_original"]:
    raise ValueError("Review the Uni-Dock2 SDF reader before changing the package pin")

# list(supplier) asks for a length hint. RDKit 2025.09.5 then indexes a
# record incorrectly if its preceding $$$$ ends on a 64 KiB boundary.
supplier = b"Chem.SDMolSupplier(ligand_sdf_file_name, removeHs=False)"
patched = source.replace(
    b"list(" + supplier + b")",
    b"[mol for mol in "
    + supplier
    + b"]  # LeadOptimizer: bypass the RDKit SDF length hint at 64 KiB",
)
if hashlib.sha256(patched).hexdigest() != lock["ud2_topology_sequential"]:
    raise ValueError("Unexpected Uni-Dock2 SDF reader patch")
path.write_bytes(patched)
