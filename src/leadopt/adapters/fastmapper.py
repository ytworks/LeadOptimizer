"""Export only requested routes using fixed receptor-frame poses.

FastMapper 0.2.2 normally embeds and orients every non-reference ligand.
Construct its Plan at the point after placement instead. Keep the native
mapping, geometry gates, export and bundle validation.
"""

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import pairwise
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


def assess_pairs(mols, pairs, pocket, cfg: Settings):
    """Assess fixed poses. Keep provisional cores only for intermediate suggestions."""
    metrics = {}
    for i, mol in enumerate(mols):
        info = assess_pose(mol, pocket)
        # assess_pose's placeholder zero is not a measured core RMSD.
        info.pop("core_rmsd")
        metrics[i] = dict(info, eligible=info["clashes"] <= cfg.max_clashes, source="fixed")
    scores = network.neighbors(mols, len(mols) - 1)
    xyz = [m.GetConformer().GetPositions() for m in mols]
    candidates = {}
    with (
        ThreadPoolExecutor(cfg.workers) as pool,
        closing(Search(mols, cfg.timeout, pool, backend=cfg.backend)) as search,
    ):
        search.evaluate(pairs)
        for pair in pairs:
            row = _assess(pair, scores[pair], search, cfg, metrics, xyz)
            options = search.results[pair].options
            if options and "quality" not in row:
                row["mapping"] = options[0]
            candidates[pair] = row
        return candidates, metrics, dict(search.stats)


def closure_targets(paths, a, b):
    """An independent check must reach the seed-side parent on another branch."""
    if a not in paths or b not in paths or not set(paths[a][1:]).isdisjoint(paths[b][1:]):
        return ()
    return tuple(k for k in (a, b) if len(paths[k]) >= 3)


def closure_quality(row, cfg: Settings) -> bool:
    # Kartograf's pinned atom_max_distance_A is tighter than FastMapper's
    # geometry gate. Avoid risking a good primary route for a difficult chord.
    return (
        "quality" in row
        and row["quality"] >= cfg.hard_quality
        and row["max_distance"] <= 0.95
        and not row["timeout"]
    )


def _fixed_plan(series, pocket, cfg, inputs, pairs, paths, original) -> Plan:
    n = len(series.ids)
    candidates, metrics, stats = assess_pairs(series.mols, pairs, pocket, cfg)
    for i, mol in enumerate(series.mols):
        if not metrics[i]["eligible"]:
            raise ValueError(f"{series.ids[i]}: receptor_clash")
        # FastMapper writes heavy atoms first, then supplied H, then added H.
        source = inputs[series.ids[i]]
        order = sorted(
            range(source.GetNumAtoms()),
            key=lambda k: source.GetAtomWithIdx(k).GetAtomicNum() == 1,
        )
        added = atoms.full_molecule(mol).GetNumAtoms() - len(order)
        metrics[i]["input_atom_indices"] = order + [None] * added
    for (i, j), row in candidates.items():
        if "quality" not in row:
            raise ValueError(f"{series.ids[i]} -> {series.ids[j]}: {row['reason']}")
    stats.update(budget=len(pairs), selected=len(pairs), intermediates=n - original)
    accepted = [
        {
            "id": name,
            "smiles": atoms.identity(series.mols[i]),
            "parents": [[route[0], route[-1]] for route in paths.values() if name in route],
        }
        for i, name in enumerate(series.ids)
        if i >= original
    ]
    return Plan(
        poses=dict(enumerate(series.mols)),
        metrics=metrics,
        candidates=candidates,
        selected=pairs,
        components=network.components(n, pairs),
        stats=stats,
        times={},
        series=series,
        intermediates={"original_count": original, "accepted": accepted},
    )


def export_direct_bundle(
    poses: Mapping[str, Chem.Mol], *, parent_id: str, receptor: Path, destination: Path
) -> dict:
    """Publish a validated FastMapper v2 bundle or reject the whole selection.

    Keys identify already selected poses. SDF titles are not identifiers.
    The caller supplies a prepared receptor and preselected parent-child pairs.
    No additional edges may be substituted during native preparation.
    """
    paths = {name: (parent_id, name) for name in sorted(poses) if name != parent_id}
    return export_routes(
        poses,
        parent_id=parent_id,
        receptor=receptor,
        destination=destination,
        paths=paths,
        cfg=Settings(backend="cpu", intermediates="off", budget=len(paths)),
    )


def export_routes(
    poses: Mapping[str, Chem.Mol],
    *,
    parent_id: str,
    receptor: Path,
    destination: Path,
    paths: Mapping[str, tuple[str, ...]],
    cfg: Settings,
    closures: tuple[tuple[str, str], ...] = (),
) -> dict:
    """Keep original ligands first, with shared virtual nodes and edges stored once."""
    if fastmapper.__version__ != "0.2.2":
        raise RuntimeError("Fixed poses require the pinned FastMapper 0.2.2 API")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if parent_id not in poses or len(poses) < 2:
        raise ValueError("Expected a parent and at least one child")
    for name in poses:
        if not name or name != name.strip() or any(c in name for c in "\r\n\0"):
            raise ValueError(f"Invalid ligand ID {name!r}")
    originals = [parent_id, *sorted(paths)]
    ids = originals + sorted(poses.keys() - set(originals))
    index = {name: i for i, name in enumerate(ids)}
    if (
        parent_id in paths
        or {name for route in paths.values() for name in route} != poses.keys()
        or any(
            not route
            or route[0] != parent_id
            or route[-1] != target
            or len(set(route)) != len(route)
            for target, route in paths.items()
        )
    ):
        raise ValueError("Invalid fixed-pose paths")
    required = {
        (min(index[a], index[b]), max(index[a], index[b]))
        for route in paths.values()
        for a, b in pairwise(route)
    }
    chords = set()
    for a, b in closures:
        if a >= b or not closure_targets(paths, a, b):
            raise ValueError("Invalid verification closure")
        pair = (index[a], index[b])
        if pair in required or pair in chords:
            raise ValueError("Duplicate closure")
        chords.add(pair)
    pairs = sorted(required | chords)
    if cfg.budget is None or len(pairs) > cfg.budget:
        raise ValueError("Fixed-pose network exceeds edge limit")
    mols = [_fixed_pose(name, poses[name]) for name in ids]
    if len({atoms.identity(m) for m in mols}) != len(ids):
        raise ValueError("Duplicate ligand structure")

    series = Series(ids, mols, ref=0, aliases={}, undefined=set())
    pocket = read_pocket(receptor, mols[0])
    plan = _fixed_plan(series, pocket, cfg, poses, pairs, paths, len(originals))
    if any(not closure_quality(plan.candidates[pair], cfg) for pair in chords):
        raise ValueError("Closure failed the fixed-pose mapping quality gate")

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
            or actual != [(ids[i], ids[j]) for i, j in pairs]
        ):
            raise ValueError("FastMapper changed the requested edges")
        for key, mol in restored.items():
            original = mols[ids.index(labels[key])]
            atoms.validate_roundtrip(
                atoms.full_molecule(original), mol, engine="FastMapper", atol=1e-4
            )
        bundle.rename(destination)
        return manifest
