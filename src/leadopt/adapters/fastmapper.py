"""Export only the requested direct edges using fixed receptor-frame poses.

FastMapper 0.2.2 normally embeds and orients every non-reference ligand.
Construct its Plan at the point after placement instead. Keep the native
mapping, geometry gates, export and bundle validation.
"""

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import fastmapper
import numpy as np
from fastmapper import atoms, network, output
from fastmapper.fep import load_bundle
from fastmapper.inputs import Series, _validate
from fastmapper.mcs import Search
from fastmapper.planner import Plan, Settings, _assess
from fastmapper.pose import assess_pose, read_pocket
from rdkit import Chem


def _fixed_pose(name: str, pose: Chem.Mol) -> Chem.Mol:
    if pose is None or pose.GetNumConformers() != 1 or not pose.GetConformer().Is3D():
        raise ValueError(f"{name}: expected one 3D pose")
    mol = Chem.Mol(pose)
    Chem.SanitizeMol(mol)
    _validate(mol, name)
    if Chem.GetFormalCharge(mol):
        raise ValueError(f"{name}: cuFEP requires a neutral ligand")
    if any(s.specified != Chem.StereoSpecified.Specified for s in Chem.FindPotentialStereo(mol)):
        raise ValueError(f"{name}: undefined stereo")
    mol.SetProp("_Name", name)
    view = atoms.heavy_view(mol)
    full = atoms.full_molecule(view)
    xyz = full.GetConformer().GetPositions()
    if not np.isfinite(xyz).all() or np.linalg.matrix_rank(xyz - xyz.mean(axis=0)) < 2:
        raise ValueError(f"{name}: invalid coordinates")
    for bond in full.GetBonds():
        if np.linalg.norm(xyz[bond.GetBeginAtomIdx()] - xyz[bond.GetEndAtomIdx()]) < 0.5:
            raise ValueError(f"{name}: coincident bonded atoms")
    return view


def _direct_plan(series: Series, pocket, cfg: Settings, inputs: Mapping[str, Chem.Mol]) -> Plan:
    n = len(series.ids)
    metrics = {}
    for i, mol in enumerate(series.mols):
        info = assess_pose(mol, pocket)
        if info["clashes"] > cfg.max_clashes:
            raise ValueError(f"{series.ids[i]}: receptor_clash")
        # assess_pose's placeholder zero is not a measured core RMSD.
        info.pop("core_rmsd")
        # FastMapper writes heavy atoms first, then supplied H, then added H.
        source = inputs[series.ids[i]]
        order = sorted(
            range(source.GetNumAtoms()),
            key=lambda k: source.GetAtomWithIdx(k).GetAtomicNum() == 1,
        )
        added = atoms.full_molecule(mol).GetNumAtoms() - len(order)
        metrics[i] = dict(
            info,
            eligible=True,
            source="fixed",
            input_atom_indices=order + [None] * added,
        )

    pairs = [(0, j) for j in range(1, n)]
    scores = network.neighbors(series.mols, n - 1)
    xyz = [m.GetConformer().GetPositions() for m in series.mols]
    candidates = {}
    with (
        ThreadPoolExecutor(cfg.workers) as pool,
        closing(Search(series.mols, cfg.timeout, pool, backend=cfg.backend)) as search,
    ):
        search.evaluate(pairs)
        for pair in pairs:
            row = _assess(pair, scores[pair], search, cfg, metrics, xyz)
            if "quality" not in row:
                raise ValueError(f"{series.ids[0]} -> {series.ids[pair[1]]}: {row['reason']}")
            candidates[pair] = row
        stats = dict(search.stats, budget=len(pairs), selected=len(pairs), intermediates=0)
    return Plan(
        poses=dict(enumerate(series.mols)),
        metrics=metrics,
        candidates=candidates,
        selected=pairs,
        components=network.components(n, pairs),
        stats=stats,
        times={},
        series=series,
        intermediates={"original_count": n, "accepted": [], "skipped": "disabled"},
    )


def export_direct_bundle(
    poses: Mapping[str, Chem.Mol], *, parent_id: str, receptor: Path, destination: Path
) -> dict:
    """Publish a validated FastMapper v2 bundle or reject the whole selection.

    Keys identify already selected poses. SDF titles are not identifiers.
    The caller supplies a prepared receptor and preselected parent-child pairs.
    No additional edges may be substituted during native preparation.
    """
    if fastmapper.__version__ != "0.2.2":
        raise RuntimeError("Fixed poses require the pinned FastMapper 0.2.2 API")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if parent_id not in poses or len(poses) < 2:
        raise ValueError("Expected a parent and at least one child")
    for name in poses:
        if not name or name != name.strip() or any(c in name for c in "\r\n\0"):
            raise ValueError(f"Invalid ligand ID {name!r}")
    ids = [parent_id, *sorted(poses.keys() - {parent_id})]
    mols = [_fixed_pose(name, poses[name]) for name in ids]
    if len({atoms.identity(m) for m in mols}) != len(ids):
        raise ValueError("Duplicate ligand structure")

    series = Series(ids, mols, ref=0, aliases={}, undefined=set())
    cfg = Settings(backend="cpu", intermediates="off", budget=len(ids) - 1)
    pocket = read_pocket(receptor, mols[0])
    plan = _direct_plan(series, pocket, cfg, poses)

    # Check the same on-disk representation fastmapper-fep will consume. Only
    # expose the directory once the common and per-edge SDFs pass readback.
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        output.export(bundle, series, pocket, cfg, plan, receptor=receptor)
        manifest, restored = load_bundle(bundle)
        protein = manifest["protein"]
        if protein["water_residues_removed"] or protein["excluded_ligand_residues"]:
            raise ValueError("Expected a prepared receptor without water or co-crystal ligands")
        labels = {k: v["id"] for k, v in manifest["ligands"].items()}
        actual = [(labels[e["a"]], labels[e["b"]]) for e in manifest["edges"]]
        if (
            sorted(labels.values()) != sorted(ids)
            or manifest["alternatives"]
            or actual != [(parent_id, child) for child in ids[1:]]
        ):
            raise ValueError("FastMapper changed the requested edges")
        for key, mol in restored.items():
            original = mols[ids.index(labels[key])]
            atoms.validate_roundtrip(
                atoms.full_molecule(original), mol, engine="FastMapper", atol=1e-4
            )
        bundle.rename(destination)
        return manifest
