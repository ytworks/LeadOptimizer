"""Template docking with pinned ankyra APIs in its isolated GPU environment.

The CLI deletes its per-ligand files. Keep them to map the actual SDF atom
indices before launching Uni-Dock2 and to audit every pose afterwards.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFMCS

if TYPE_CHECKING:
    from collections.abc import Callable

    from leadopt.adapters.ankyra import PoseResult
    from leadopt.chemistry.poses import Box
    from leadopt.config import Config


def _receptor_dms(request: dict) -> dict:
    """Only the owning run can populate this cache, under its existing output lock."""
    from ankyra.prep.cache import PrepCache, file_sha256
    from ankyra.prep.receptor import prepare_receptor

    cache = PrepCache(request["cache"]) if "cache" in request else None
    receptor = prepare_receptor(
        request["receptor"], fmt="dms", cache=cache, private_outdir=Path.cwd() / "receptor"
    )
    path = receptor.path.resolve()
    stamp = path.with_suffix(".dms.sha256")
    digest = file_sha256(path)
    if not path.stat().st_size:
        raise ValueError("Empty prepared DMS")
    if receptor.from_cache:
        if not stamp.is_file() or stamp.read_text().strip() != digest:
            raise ValueError("Unverified or damaged cached DMS")
    else:
        stamp.write_text(digest + "\n")
    return {
        "receptor": str(path),
        "receptor_cached": receptor.from_cache,
        "receptor_sha256": digest,
    }


def _prepare() -> None:
    """Use the same preparation and core gate as ankyra.engines.commands.run_dock."""
    from ankyra.io.box import Box
    from ankyra.prep.ligand import remove_error_compounds, write_sdf_files
    from ankyra.prep.template import (
        default_min_core_atoms,
        filter_by_common_core,
        load_reference,
    )

    request = json.loads(Path("request.json").read_text())
    reference = load_reference("parent.sdf", box=Box(**request["box"]))
    threshold = request["min_core_atoms"] or default_min_core_atoms(reference)
    with Path("candidates.csv").open(newline="") as stream:
        inputs = [(row["ID"], row["SMILES"]) for row in csv.DictReader(stream)]
    # RDKit's embed and MMFF routines release the GIL. Keep each molecule's
    # random seed unchanged and consume chunk results in input order.
    workers = min(16, int(os.getenv("OMP_NUM_THREADS", "1")), len(inputs) // 8)
    prepare = partial(remove_error_compounds, embed_seed=request["seed"])
    if workers > 1:
        with ThreadPoolExecutor(workers) as pool:
            batches = list(pool.map(prepare, (inputs[i : i + 8] for i in range(0, len(inputs), 8))))
    else:
        batches = [prepare(inputs)]
    ligands = [ligand for b in batches for ligand in b.prepared]
    errors = [item for b in batches for item in b.dropped]
    kept, dropped = filter_by_common_core(reference, ligands, min_core_atoms=threshold)
    files = write_sdf_files(kept, Path.cwd() / "ligands")
    report = {
        "threshold": threshold,
        "paths": {key: str(path) for key, path in files.paths.items()},
        "failed": [item.to_dict() for item in [*errors, *dropped, *files.failed]],
    }
    if files.paths:
        report.update(_receptor_dms(request))
    Path("prepared.json").write_text(json.dumps(report))


def _launch() -> None:
    """Keep the allocated UUID visible. Do not let automatic OOM retries spend new work."""
    from ankyra.engines.unidock2 import (
        UniDock2Settings,
        build_config,
        unidock2_binary,
        write_config,
        write_ligand_batch,
    )

    job = json.loads(Path("job.json").read_text())
    paths = job["paths"]
    mappings = job["mapping"]
    if mappings is not None and (set(paths) != set(mappings) or not all(mappings.values())):
        raise ValueError("Mixed automatic and explicit core mappings")
    write_ligand_batch(Path("batch.txt"), [Path(path) for path in paths.values()])
    Path("tmp").mkdir()
    settings = UniDock2Settings(
        template_docking=True, reference_sdf=job["reference"], core_atom_mapping=mappings
    )
    configuration = build_config(
        receptor=Path(job["receptor"]),
        ligand_batch=Path("batch.txt"),
        **job["box"],
        output_sdf=Path("poses.sdf"),
        temp_dir=Path("tmp"),
        settings=settings,
        gpu_device_id=0,
        seed=job["seed"],
        compound_ids=list(paths),
    )
    if job["cpu_workers"] != "auto":
        configuration["Hardware"]["n_cpu"] = job["cpu_workers"]
    write_config(Path("config.yaml"), configuration)
    binary = unidock2_binary()
    os.execv(binary, [binary, "docking", "-cf", str(Path("config.yaml").resolve())])


def _shards(job: dict, gpu_limit: int) -> list[dict]:
    """Partition one reserved batch, including its single control, by prepared ID."""
    keys = list(job["paths"])
    workers = job["cpu_workers"]
    if workers == "auto":
        workers = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1
        )
    # Keep small batches on one device. A full default batch can use four.
    count = min(gpu_limit, workers, max(1, len(keys) // 32))
    if count == 1:
        return [job]
    jobs = []
    width, extra = divmod(len(keys), count)
    offset = 0
    for i in range(count):
        size = width + (i < extra)
        group = keys[offset : offset + size]
        offset += size
        item = {**job, "cpu_workers": workers // count + (i < workers % count)}
        for field in ("paths", "mapping"):
            if job[field] is not None:
                item[field] = {k: job[field][k] for k in group}
        jobs.append(item)
    return jobs


def _launch_shards(count: int) -> None:
    """Stay in the runtime's process group so its deadline also stops every shard."""
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if (
        len(devices) != count
        or len(set(devices)) != count
        or not all(device.startswith("GPU-") for device in devices)
    ):
        raise ValueError("Expected one distinct allocated UUID per docking shard")
    processes = []
    try:
        for i, device in enumerate(devices):
            processes.append(
                subprocess.Popen(
                    [sys.executable, "-I", str(Path(__file__).resolve()), "dock"],
                    cwd=Path(f"batch-{i:06d}"),
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
                )
            )
        statuses = [p.wait() for p in processes]
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()
    for status in statuses:
        if status:
            raise SystemExit(128 - status if status < 0 else status)


def _heavy_indices(mol: Chem.Mol) -> list[int]:
    return [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]


def _order(original: Chem.Mol, observed: Chem.Mol) -> list[int]:
    """Map the original heavy order into the actual full-atom SDF."""
    from leadopt.adapters.ankyra import _identity

    if observed is None or _identity(original) != _identity(observed):
        raise ValueError("structure_mismatch")
    match = Chem.RemoveAllHs(observed).GetSubstructMatch(original, useChirality=True)
    if len(match) != original.GetNumAtoms():
        raise ValueError("atom_order_mismatch")
    heavy = _heavy_indices(observed)
    return [heavy[i] for i in match]


def _ordered_pose(original, observed, core, seed_xyz, permutations):
    order = _order(original, observed)
    if len(permutations) > 1:
        # Equivalent ring traversals can differ between the prepared SDF
        # and the pose dump. Keep the same fixed atom set and never move it.
        xyz = observed.GetConformer().GetPositions()[order]
        delta = xyz[permutations[:, core]] - seed_xyz
        best = np.argmin(np.sum(delta**2, axis=(1, 2)))
        order = [order[i] for i in permutations[best]]
    order.extend(a.GetIdx() for a in observed.GetAtoms() if a.GetAtomicNum() == 1)
    pose = Chem.RenumberAtoms(observed, order)
    for key in observed.GetPropNames(includePrivate=True):
        pose.SetProp(key, observed.GetProp(key))
    return pose


def _signature(mol: Chem.Mol, core: tuple[int, ...]):
    """Label the fixed subgraph in seed order, independent of the input atom order."""
    from leadopt.chemistry.generate import core_signature
    from leadopt.chemistry.poses import fixed_core

    fixed_core(mol, smarts=None, indices=list(core))
    return core_signature(Chem.RemoveAllHs(mol), core)


def _common(parent: Chem.Mol, child: Chem.Mol, threshold: int) -> tuple[np.ndarray, np.ndarray]:
    mcs = rdFMCS.FindMCS([parent, child], ringMatchesRingOnly=True, timeout=10)
    if mcs.canceled or mcs.numAtoms < threshold:
        raise ValueError("insufficient_common_core")
    query = Chem.MolFromSmarts(mcs.smartsString)
    # Keep symmetry-related orderings of the same subgraph. Never fit or move the poses.
    left, right = (
        np.asarray(mol.GetSubstructMatches(query, uniquify=False, maxMatches=128))
        for mol in (parent, child)
    )
    if not left.size or not right.size:
        raise ValueError("unmatched_common_core")
    return parent.GetConformer().GetPositions()[left], right


def dock_batch(
    work: Path,
    *,
    receptor: Path,
    parent_id: str,
    parent: Chem.Mol,
    candidates: dict[str, Chem.Mol],
    box: Box,
    config: Config,
    seed: int,
    cores: dict[str, tuple[int, ...]],
    run: Callable,
    seed_pose: Chem.Mol | None = None,
    seed_core: tuple[int, ...] = (),
) -> dict[str, PoseResult]:
    """Dock one parent and its children. Accepted poses follow input heavy-atom order."""
    from fastmapper.pose import assess_pose, read_pocket

    from leadopt.adapters.ankyra import PoseResult, _identity, select_poses
    from leadopt.chemistry.poses import core_rmsd

    if parent_id in candidates or not box.contains(parent):
        raise ValueError("Duplicate control ID or parent outside the fixed docking box")
    if len(candidates) > config.docking.max_candidates_per_parent:
        raise ValueError("Split candidates and reserve one control per batch before docking")
    inputs = {parent_id: parent, **candidates}
    molecules = {key: Chem.RemoveAllHs(mol) for key, mol in inputs.items()}
    reference = molecules[parent_id]
    pocket = read_pocket(receptor, reference)
    if pocket.excluded_residues:
        raise ValueError("Remove duplicate ligand from receptor before docking")
    fixed = cores.get(parent_id, ())
    gen = config.generation
    explicit = gen.fixed_core_smarts or gen.fixed_seed_heavy_atom_indices or any(cores.values())
    if (explicit or seed_core) and any(not cores.get(key) for key in inputs):
        raise ValueError("Missing explicit core for parent or candidate")
    if fixed:
        if seed_pose is None:
            seed_pose, seed_core = parent, fixed
        signature = _signature(parent, fixed)
        if not seed_core or _signature(seed_pose, seed_core) != signature:
            raise ValueError("Parent fixed core differs from the seed")
        pairs = list(zip(seed_core, fixed, strict=True))
        if core_rmsd(seed_pose, parent, [pairs]) > gen.max_fixed_core_rmsd_A:
            raise ValueError("Parent fixed core displaced from the seed")
    work = work.resolve() / "ankyra"
    work.mkdir(parents=True)
    bridge = ["ankyra-python", "-I", str(Path(__file__).resolve())]
    with Chem.SDWriter(str(work / "parent.sdf")) as writer:
        template = Chem.Mol(parent)
        template.SetProp("_Name", parent_id)
        writer.SetProps([])
        writer.write(template)
    with (work / "candidates.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("ID", "SMILES"))
        for key, mol in molecules.items():
            writer.writerow((key, Chem.MolToSmiles(mol, isomericSmiles=True)))
    request = {
        "receptor": str(receptor.resolve()),
        "box": {"center": box.center, "size": box.size},
        "seed": seed,
        "min_core_atoms": config.docking.min_core_atoms,
    }
    # The run manifest guards the image, preparation tools and receptor on resume.
    if isinstance(getattr(run, "out", None), Path) and work.is_relative_to(run.out):
        request["cache"] = str(run.out / "docking" / "receptor-cache")
    (work / "request.json").write_text(json.dumps(request))
    run([*bridge, "prepare"], cwd=work, stage="docking_prepare", gpus=0)
    report = json.loads((work / "prepared.json").read_text())
    results = {item["id"]: PoseResult(None, (item["reason"],)) for item in report["failed"]}
    if (
        len(results) != len(report["failed"])
        or results.keys() & report["paths"].keys()
        or results.keys() | report["paths"].keys() != inputs.keys()
    ):
        raise ValueError("Incomplete or conflicting ankyra preparation inventory")

    prepared, mappings, common, symmetries = {}, {}, {}, {}
    seed_xyz = (
        Chem.RemoveAllHs(seed_pose).GetConformer().GetPositions()[list(seed_core)]
        if fixed
        else None
    )
    parent_indices = _heavy_indices(parent)
    for key, path in report["paths"].items():
        try:
            (mol,) = Chem.SDMolSupplier(path, removeHs=False)
            if mol is None or not mol.HasProp("_Name") or mol.GetProp("_Name") != key:
                raise ValueError("prepared_id_mismatch")
            if Chem.GetFormalCharge(mol) or _identity(inputs[key]) != _identity(mol):
                raise ValueError("structure_mismatch")
            order = _order(molecules[key], mol)
            if fixed:
                if _signature(inputs[key], cores[key]) != signature:
                    raise ValueError("fixed_core_mismatch")
                # Uni-Dock2 maps reference SDF indices to query SDF indices, including H.
                mappings[key] = {
                    parent_indices[i]: order[j] for i, j in zip(fixed, cores[key], strict=True)
                }
                graph = molecules[key]
                core_set = set(cores[key])
                symmetries[key] = np.asarray(
                    [
                        m
                        for m in graph.GetSubstructMatches(
                            graph, useChirality=True, uniquify=False, maxMatches=128
                        )
                        if {m[i] for i in core_set} == core_set
                    ]
                )
            common[key] = _common(reference, molecules[key], report["threshold"])
        except ValueError as error:
            results[key] = PoseResult(None, (str(error),))
            continue
        prepared[key] = Path(path)

    def ordered(key, mol):
        return _ordered_pose(
            molecules[key], mol, cores.get(key, ()), seed_xyz, symmetries.get(key, ())
        )

    def validate(key, mol):
        pose = Chem.RemoveAllHs(ordered(key, mol))
        if not box.contains(pose):
            return "outside_box"
        if assess_pose(pose, pocket)["clashes"]:
            return "receptor_clash"
        positions = pose.GetConformer().GetPositions()
        for bond in pose.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if np.linalg.norm(positions[i] - positions[j]) < 0.5:
                return "coincident_bonded_atoms"
        if fixed:
            pairs = list(zip(seed_core, cores[key], strict=True))
            if core_rmsd(seed_pose, pose, [pairs]) > gen.max_fixed_core_rmsd_A:
                return "fixed_core_rmsd"
        left, right = common[key]
        xyz = positions[right]
        limit = config.docking.max_parent_core_rmsd_A
        if not any(
            np.any(np.mean(np.sum((xyz - ref) ** 2, axis=2), axis=1) <= limit**2) for ref in left
        ):
            return "parent_core_rmsd"
        return None

    keys = list(prepared)
    # Candidate capacity excludes the control. Each ID belongs to exactly one shard.
    if keys:
        job = {
            "paths": {key: str(prepared[key]) for key in keys},
            "mapping": {key: mappings[key] for key in keys} if fixed else None,
            "reference": str(work / "parent.sdf"),
            "receptor": report["receptor"],
            "box": request["box"],
            "cpu_workers": config.resources.cpu_workers,
            "seed": seed,
        }
        shards = _shards(job, config.resources.docking_gpu_limit)
        dumps = []
        for i, shard in enumerate(shards):
            folder = work / f"batch-{i:06d}"
            folder.mkdir()
            (folder / "job.json").write_text(json.dumps(shard))
            dumps.append(folder / "poses.sdf")
        if len(shards) == 1:
            run([*bridge, "dock"], cwd=folder, stage="docking", gpus=1)
        else:
            run([*bridge, "shards", str(len(shards))], cwd=work, stage="docking", gpus=len(shards))
        for shard, dump in zip(shards, dumps, strict=True):
            selected = select_poses(
                {key: prepared[key] for key in shard["paths"]},
                [dump],
                parent_id=parent_id,
                validate=validate,
            )
            for key, result in selected.items():
                pose = result.pose
                if pose is not None:
                    pose = replace(pose, mol=ordered(key, pose.mol))
                results[key] = replace(result, pose=pose)
    return {key: results[key] for key in inputs}


if __name__ == "__main__":
    if sys.argv[1] == "shards":
        _launch_shards(int(sys.argv[2]))
    else:
        {"prepare": _prepare, "dock": _launch}[sys.argv[1]]()
