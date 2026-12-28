"""Join Uni-Dock2 pose records to ankyra's one-molecule input files."""

import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem


@dataclass(frozen=True)
class SelectedPose:
    input_id: str
    parent_id: str
    source_path: Path
    source_mol_idx: int
    pose_number: int
    dump_path: Path
    record_index: int
    score: float
    mol: Chem.Mol


@dataclass(frozen=True)
class DockingScore:
    """A unique source record. Rejected poses never supply a binding pose."""

    pose_number: int
    record_index: int
    score: float
    rejection: str | None


@dataclass(frozen=True)
class PoseResult:
    pose: SelectedPose | None
    reasons: tuple[str, ...]
    raw_docking: tuple[DockingScore, ...] = ()


def _identity(mol: Chem.Mol) -> str:
    # Atom maps and ordinary explicit H are transport details. Preserve isotopes,
    # formal charges, protonation, bond orders and stereochemistry.
    graph = Chem.RemoveHs(mol)
    for atom in graph.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(graph, isomericSmiles=True)


def _prepared_identity(path: Path, input_id: str) -> str:
    records = list(Chem.SDMolSupplier(str(path), removeHs=False))
    if len(records) != 1 or records[0] is None or records[0].GetProp("_Name") != input_id:
        raise ValueError(f"Expected exactly one prepared molecule named {input_id!r} in {path}")
    mol = records[0]
    if Chem.GetFormalCharge(mol) != 0:
        raise ValueError(f"Non-neutral prepared ligand {input_id!r}")
    return _identity(mol)


def _prop(mol: Chem.Mol, name: str) -> str:
    return mol.GetProp(name) if mol.HasProp(name) else ""


def select_poses(
    prepared: Mapping[str, Path],
    dumps: Iterable[Path],
    *,
    parent_id: str,
    validate: Callable[[str, Chem.Mol], str | None],
) -> dict[str, PoseResult]:
    """Select the lowest scoring passing pose per ID for one parent and attempt.

    Supply the actual absolute source paths seen by Uni-Dock2. The validator
    checks the parent core, fixed atoms, docking box and receptor clashes in
    the receptor frame. It returns a rejection reason or None. Record indices
    are zero-based. A duplicate pose number invalidates both copies.
    """
    sources = {path.resolve(): key for key, path in prepared.items()}
    if len(sources) != len(prepared):
        raise ValueError("Prepared ligand paths collide")
    expected = {key: _prepared_identity(path, key) for path, key in sources.items()}
    reasons: dict[str, list[str]] = {key: [] for key in prepared}
    poses: dict[str, dict[int, SelectedPose]] = {key: {} for key in prepared}
    scores: dict[str, dict[int, DockingScore]] = {key: {} for key in prepared}
    seen: set[tuple[str, int]] = set()

    # ankyra can return the same dump path for every input in a batch.
    for dump in sorted({path.resolve() for path in dumps}):
        for index, mol in enumerate(Chem.SDMolSupplier(str(dump), removeHs=False)):
            if mol is None:
                continue
            source = Path(_prop(mol, "source_sdf_file_name"))
            key = sources.get(source)
            title = _prop(mol, "_Name")
            if key is None:
                if title in reasons:
                    reasons[title].append("unknown_source")
                continue
            if title != key:
                reasons[key].append("id_mismatch")
                continue
            if _prop(mol, "source_mol_idx") != "0":
                reasons[key].append("invalid_source_index")
                continue
            match = re.fullmatch(
                r"MOL_[0-9]+_unidock2_pose_([0-9]+)", _prop(mol, "ud2_molecule_name")
            )
            if not match:
                reasons[key].append("invalid_pose_name")
                continue
            number = int(match[1])
            if (key, number) in seen:
                reasons[key].append("duplicate_pose")
                poses[key].pop(number, None)
                scores[key].pop(number, None)
                continue
            seen.add((key, number))
            try:
                score = float(_prop(mol, "vina_binding_free_energy"))
            except ValueError:
                score = math.nan
            if not math.isfinite(score):
                reasons[key].append("invalid_score")
                continue
            conf = mol.GetConformer()
            if not conf.Is3D() or not all(math.isfinite(v) for p in conf.GetPositions() for v in p):
                reasons[key].append("invalid_coordinates")
                continue
            if _identity(mol) != expected[key]:
                reasons[key].append("structure_mismatch")
                continue
            rejection = validate(key, Chem.Mol(mol))
            scores[key][number] = DockingScore(number, index, score, rejection)
            if rejection is not None:
                reasons[key].append(rejection)
                continue
            poses[key][number] = SelectedPose(
                key, parent_id, source, 0, number, dump, index, score, mol
            )

    results = {}
    for key, choices in poses.items():
        best = min(
            choices.values(),
            key=lambda pose: (pose.score, pose.pose_number),
            default=None,
        )
        if best is None and not reasons[key]:
            reasons[key].append("missing_pose")
        results[key] = PoseResult(best, tuple(reasons[key]), tuple(scores[key].values()))
    return results
