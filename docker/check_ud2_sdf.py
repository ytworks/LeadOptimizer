"""Run the installed Uni-Dock2 reader on an SDF record boundary seen at scale."""

from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rdkit import Chem
from unidock_processing.unidocktools import unidock_ligand_topology_builder as reader


def record(name):
    mol = Chem.MolFromSmiles("CC")
    mol.SetProp("ud2_molecule_name", name)
    stream = StringIO()
    with Chem.SDWriter(stream) as writer:
        writer.write(mol)
    return stream.getvalue().encode()


with TemporaryDirectory() as tmp, patch.object(reader.BaseMolGraph, "create") as create:
    # Only isolate topology construction. Exercise the installed batch reader
    # and its real extraction of each molecule's name, including record two.
    create.return_value.build_graph.return_value = ([], [], [], [])
    batch = Path(tmp) / "boundary.sdf"
    first = record("A")
    padding = 65536 - first.index(b"$$$$") - 4
    batch.write_bytes(first.replace(b"\nA\n", b"\nA" + b"x" * padding + b"\n") + record("B"))
    assert batch.read_bytes()[65532:65537] == b"$$$$\n"
    rows = reader.batch_topology_builder_process(
        str(batch), False, False, "", [None] * 2, tmp, False
    )
    assert [r["ligand_name"] for r in rows] == ["A" + "x" * padding, "B"]
