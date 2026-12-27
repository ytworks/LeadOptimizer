"""Seed and heavy-atom geometry in the receptor's coordinate frame (Å)."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase


def read_seed(path: Path) -> Chem.Mol:
    """Read one posed ligand without propagating experimental SDF properties."""
    with path.open("rb") as stream:
        records = Chem.ForwardSDMolSupplier(stream, removeHs=False)
        batch = list(islice(records, 2))
        if len(batch) != 1 or batch[0] is None:
            raise ValueError("Expected exactly one readable seed SDF record")
        mol = batch[0]
    if Chem.GetFormalCharge(mol) != 0:
        raise ValueError("cuFEP requires a neutral seed")
    if len(Chem.GetMolFrags(mol)) != 1 or mol.GetNumHeavyAtoms() < 3:
        raise ValueError("Expected a single ligand with at least three heavy atoms")
    # Generation indexes RemoveHs atoms. Docking indexes heavy atoms only.
    if Chem.RemoveHs(mol).GetNumAtoms() != mol.GetNumHeavyAtoms():
        raise ValueError("Unsupported isotopic or nonremovable seed hydrogen")
    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in {"C", "H", "O", "N", "F", "P", "S", "Cl", "Br"}:
            raise ValueError(f"Unsupported ligand element {atom.GetSymbol()}")
        if atom.GetNumRadicalElectrons():
            raise ValueError("Seed contains a radical")
    if any(
        site.specified != Chem.StereoSpecified.Specified for site in Chem.FindPotentialStereo(mol)
    ):
        raise ValueError("Undefined seed stereochemistry")
    conf = mol.GetConformer()
    xyz = conf.GetPositions()
    if not conf.Is3D() or not np.isfinite(xyz).all() or np.ptp(xyz[:, 2]) == 0:
        raise ValueError("Expected finite 3D seed coordinates")
    for bond in mol.GetBonds():
        if np.linalg.norm(xyz[bond.GetBeginAtomIdx()] - xyz[bond.GetEndAtomIdx()]) < 0.5:
            raise ValueError("Coincident bonded atoms in seed")
    for prop in mol.GetPropNames():
        mol.ClearProp(prop)
    return mol


def _heavy_positions(mol: Chem.Mol) -> np.ndarray:
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    if not heavy or mol.GetNumConformers() != 1:
        raise ValueError("Expected one pose with heavy atoms")
    xyz = mol.GetConformer().GetPositions()[heavy]
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite heavy-atom coordinates")
    return xyz


@dataclass(frozen=True)
class Box:
    center: tuple[float, float, float]
    size: tuple[float, float, float]

    def contains(self, mol: Chem.Mol) -> bool:
        distance = np.abs(_heavy_positions(mol) - self.center)
        return bool(np.all(distance <= np.asarray(self.size) / 2 + 1e-12))


def seed_box(mol: Chem.Mol, *, padding: float, min_edge: float) -> Box:
    if not np.isfinite([padding, min_edge]).all() or padding < 0 or min_edge <= 0:
        raise ValueError("Expected nonnegative padding and a positive minimum box edge")
    xyz = _heavy_positions(mol)
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    return Box(
        tuple(map(float, (lo + hi) / 2)),
        tuple(map(float, np.maximum(min_edge, hi - lo + 2 * padding))),
    )


def _check_indices(indices: Sequence[int], count: int) -> None:
    if not indices or any(type(i) is not int or not 0 <= i < count for i in indices):
        raise ValueError("Invalid heavy-atom indices")
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate heavy-atom indices")


def fixed_core(mol: Chem.Mol, *, smarts: str | None, indices: list[int]) -> tuple[int, ...]:
    """Return zero-based indices in heavy-atom order, or () for automatic mode."""
    if smarts is None and not indices:
        return ()
    heavy = Chem.RemoveAllHs(mol)
    if smarts is not None:
        if indices:
            raise ValueError("Specify either SMARTS or heavy-atom indices")
        query = Chem.MolFromSmarts(smarts)
        if query is None or len(Chem.GetMolFrags(query)) != 1:
            raise ValueError("Expected valid connected fixed-core SMARTS")
        matches = heavy.GetSubstructMatches(query, useChirality=True, maxMatches=2)
        if len(matches) != 1:
            raise ValueError("Fixed-core SMARTS must match exactly one heavy-atom set")
        return matches[0]

    _check_indices(indices, heavy.GetNumAtoms())
    remaining = set(indices[1:])
    stack = [indices[0]]
    while stack:
        for atom in heavy.GetAtomWithIdx(stack.pop()).GetNeighbors():
            if atom.GetIdx() in remaining:
                remaining.remove(atom.GetIdx())
                stack.append(atom.GetIdx())
    if remaining:
        raise ValueError("Fixed-core indices must be connected")
    return tuple(indices)


def validate_docking_core(mol: Chem.Mol, core: tuple[int, ...]) -> None:
    """Mirror Uni-Dock2 get_mol_with_indices before accepting a manual mapping."""
    if not core:
        return
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    selected = {heavy[i] for i in core}
    fragment = Chem.RWMol()
    positions = {}
    for i in sorted(selected):
        original = mol.GetAtomWithIdx(i)
        # Uni-Dock2 recreates atoms from symbols. Aromaticity comes from
        # retained bonds, so a lone aromatic attachment atom can be valid.
        atom = Chem.Atom(original.GetSymbol())
        atom.SetChiralTag(original.GetChiralTag())
        atom.SetFormalCharge(original.GetFormalCharge())
        hydrogens = original.GetNumExplicitHs()
        if atom.GetSymbol() in ("N", "P"):
            hydrogens += sum(n.GetIdx() not in selected for n in original.GetNeighbors())
        atom.SetNumExplicitHs(hydrogens)
        positions[i] = fragment.AddAtom(atom)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in selected and j in selected:
            fragment.AddBond(positions[i], positions[j], bond.GetBondType())
    with rdBase.BlockLogs():
        error = Chem.SanitizeMol(fragment, catchErrors=True)
    if error:
        raise ValueError(
            f"Uni-Dock2 cannot sanitize the fixed core ({error}). "
            "Include complete aromatic rings or choose another connected core."
        )


def core_rmsd(
    reference: Chem.Mol,
    candidate: Chem.Mol,
    mappings: Iterable[Sequence[tuple[int, int]]],
) -> float:
    """Minimum no-fit RMSD over chemically permitted symmetry mappings.

    The caller supplies the alternatives as pairs of heavy-atom indices
    (reference, candidate). All must compare the same two atom sets.
    """
    a, b = _heavy_positions(reference), _heavy_positions(candidate)
    atom_sets = None
    best = float("inf")
    for mapping in mappings:
        if not mapping:
            raise ValueError("Empty core mapping")
        left, right = zip(*mapping, strict=True)
        _check_indices(left, len(a))
        _check_indices(right, len(b))
        current = (set(left), set(right))
        if atom_sets is not None and current != atom_sets:
            raise ValueError("Symmetry mappings must preserve both atom sets")
        atom_sets = current
        delta = a[list(left)] - b[list(right)]
        best = min(best, float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))))
    if atom_sets is None:
        raise ValueError("No core mappings")
    return best
