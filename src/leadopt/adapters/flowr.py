"""Pocket-conditioned proposals with a verified, out-of-process model."""

import json
from dataclasses import replace
from math import ceil
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
from rdkit import Chem, DataStructs, rdBase

from leadopt.chemistry.generate import _ELEMENTS, _FP, Proposal, canonical, core_signature
from leadopt.chemistry.generate import generate as local
from leadopt.chemistry.poses import core_rmsd
from leadopt.runtime import DiagnosticError
from leadopt.state import digest, key, write_json


def verify(report):
    lock = json.loads(
        (Path(__file__).resolve().parents[3] / "docker/dependencies.lock.json").read_text()
    )
    expected = {
        "checkpoint_sha256": lock["flowr_checkpoint"]["sha256"],
        "revision": lock["repositories"]["jule-c/flowr_root"],
        "device": "cuda:0",
    }
    if not isinstance(report, dict) or any(report.get(k) != v for k, v in expected.items()):
        raise DiagnosticError("Unexpected FLOWR.ROOT revision, weights or CUDA device")
    return expected


def jobs(parent, fixed, settings, count, seed):
    """Use zero-based heavy atoms TO REPLACE, never the complement as a mask."""
    mode = settings.flowr_mode
    if mode != "substructure_inpainting":
        job = {"mode": mode, "change_atoms": [], "count": count}
        if mode == "fragment_growing":
            job["grow_size"] = Random(seed).randint(
                1, min(settings.max_heavy_atom_delta_from_parent, 5)
            )
        return [job]
    sites = set()
    for bond in parent.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        cut = Chem.FragmentOnBonds(parent, [bond.GetIdx()], addDummies=False)
        for part in Chem.GetMolFrags(cut):
            if len(part) * 2 < parent.GetNumAtoms() and not set(part).intersection(fixed):
                sites.add(tuple(sorted(part)))
    if not sites:
        return []
    ordered = sorted(sites)
    Random(seed).shuffle(ordered)
    n = min(len(ordered), count)
    return [
        {"mode": mode, "change_atoms": list(part), "count": count // n + int(i < count % n)}
        for i, part in enumerate(ordered[:n])
    ]


def _match(parent, child, retained, threshold):
    # Removing atoms in descending order preserves the original atom order in the query.
    ids = sorted(retained)
    query = Chem.RWMol(parent)
    for i in reversed(range(parent.GetNumAtoms())):
        if i not in retained:
            query.RemoveAtom(i)
    query.UpdatePropertyCache(strict=False)
    best = None
    for match in child.GetSubstructMatches(
        query, useChirality=True, uniquify=False, maxMatches=4096
    ):
        mapping = dict(zip(ids, match, strict=True))
        if any(
            parent.GetAtomWithIdx(i).GetFormalCharge() != child.GetAtomWithIdx(j).GetFormalCharge()
            or parent.GetAtomWithIdx(i).GetIsotope() != child.GetAtomWithIdx(j).GetIsotope()
            or parent.GetAtomWithIdx(i).GetIsAromatic() != child.GetAtomWithIdx(j).GetIsAromatic()
            for i, j in mapping.items()
        ):
            continue
        if (
            sum(
                b.GetBeginAtomIdx() in match and b.GetEndAtomIdx() in match
                for b in child.GetBonds()
            )
            != query.GetNumBonds()
        ):
            continue
        rms = core_rmsd(parent, child, [list(mapping.items())])
        if rms <= threshold and (best is None or rms < best[0]):
            best = rms, mapping
    return None if best is None else best[1]


def accept(parent, child, fixed, job, config, attempt, on_outside=None):
    """Reject invalid samples before reserving their ID as a new compound."""
    g = config.generation
    if child is None or child.GetNumConformers() != 1 or not child.GetConformer().Is3D():
        return None
    with rdBase.BlockLogs():
        if Chem.SanitizeMol(child, catchErrors=True):
            return None
        child = Chem.RemoveHs(child)
    if (
        not np.isfinite(child.GetConformer().GetPositions()).all()
        or Chem.GetFormalCharge(child)
        or len(Chem.GetMolFrags(child)) != 1
        or any(
            a.GetSymbol() not in _ELEMENTS or a.GetNumRadicalElectrons() for a in child.GetAtoms()
        )
        or any(
            s.specified != Chem.StereoSpecified.Specified for s in Chem.FindPotentialStereo(child)
        )
        or any(
            child.HasSubstructMatch(Chem.MolFromSmarts(s), useChirality=True)
            for s in config.structural_filters.forbidden_smarts
        )
    ):
        return None
    text = canonical(child)
    if text == canonical(parent):
        return None
    similarity = DataStructs.TanimotoSimilarity(
        _FP.GetFingerprint(child), _FP.GetFingerprint(parent)
    )
    site = "flowr:" + job["mode"] + ":" + ",".join(map(str, job["change_atoms"]))

    def outside(reason):
        if on_outside:
            on_outside(attempt, site, text, reason, similarity)

    if abs(child.GetNumAtoms() - parent.GetNumAtoms()) > g.max_heavy_atom_delta_from_parent:
        return outside("heavy_atom_delta")
    if similarity < g.min_parent_tanimoto:
        return outside("parent_similarity")
    retained = set(fixed)
    if job["change_atoms"]:
        retained.update(set(range(parent.GetNumAtoms())) - set(job["change_atoms"]))
    if job["mode"] == "fragment_growing":
        retained.update(range(parent.GetNumAtoms()))
    mapped = ()
    if retained:
        mapping = _match(parent, child, retained, config.docking.max_parent_core_rmsd_A)
        if not mapping:
            return outside("retained_core")
        mapped = tuple(mapping[i] for i in fixed)
        if fixed and core_signature(parent, fixed) != core_signature(child, mapped):
            return outside("fixed_core_mismatch")
        if (
            fixed
            and core_rmsd(parent, child, [list(zip(fixed, mapped, strict=True))])
            > g.max_fixed_core_rmsd_A
        ):
            return outside("fixed_core_rmsd")
    for prop in child.GetPropNames():
        child.ClearProp(prop)
    return Proposal(child, text, mapped, site, attempt)


def _samples(folder, run, parent, receptor, batch, seed):
    request = key([digest(receptor), Chem.MolToMolBlock(parent), batch, seed])
    if not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder.parent) as tmp:
            path = Path(tmp) / "request"
            path.mkdir()
            with Chem.SDWriter(str(path / "parent.sdf")) as writer:
                writer.SetProps([])
                writer.write(parent)
            data = {
                "protein": str(receptor.resolve()),
                "ligand": str(path / "parent.sdf"),
                "output": str(path / "samples.sdf"),
                "jobs": batch,
                "seed": seed,
            }
            write_json(path / "request.json", data)
            result = run(
                ["leadopt-flowr", "--request", str(path / "request.json")],
                cwd=path,
                stage="generation_flowr",
                gpus=1,
            )
            report = json.loads(result.stdout)
            verify(report)
            write_json(
                path / "report.json",
                {"request": request, "sha256": digest(path / "samples.sdf"), "report": report},
            )
            path.rename(folder)
    saved = json.loads((folder / "report.json").read_text())
    sdf = folder / "samples.sdf"
    if saved["request"] != request or digest(sdf) != saved["sha256"]:
        raise ValueError("Stale or damaged FLOWR.ROOT checkpoint")
    report = saved["report"]
    verify(report)
    if report["attempts"] != sum(job["count"] for job in batch):
        raise ValueError("Incorrect model attempt count")
    ordered = {}
    if sdf.stat().st_size:
        with sdf.open("rb") as stream:
            for mol in Chem.ForwardSDMolSupplier(stream, removeHs=False):
                if mol is None:
                    raise ValueError("Invalid model SDF record")
                i, k = int(mol.GetProp("job_index")), int(mol.GetProp("sample_index"))
                if (
                    not 0 <= i < len(batch)
                    or not 0 <= k < batch[i]["count"]
                    or (i, k) in ordered
                    or mol.GetProp("mode") != batch[i]["mode"]
                ):
                    raise ValueError("Invalid model sample identity")
                ordered[i, k] = mol
    if len(ordered) != report["written"]:
        raise ValueError("Incorrect model output count")
    return ordered


def generate(
    parent,
    *,
    config,
    run,
    work,
    receptor,
    fixed,
    seed,
    seen,
    limit,
    max_attempts,
    progress=None,
    on_duplicate=None,
    on_outside=None,
):
    """Each model draw consumes one attempt. Reuse verified SDFs on restart."""
    g = config.generation
    parent = Chem.RemoveHs(parent)
    hybrid = g.provider == "hybrid"
    target = ceil(limit * g.hybrid_flowr_fraction) if hybrid else limit
    used = 0
    emitted = set()
    while len(emitted) < target and used < max_attempts:
        # In hybrid mode the model gets one bounded wave before CPU top-up.
        needed = target - used if hybrid else target - len(emitted)
        n = min(needed, g.flowr_batch_size, max_attempts - used)
        if n <= 0:
            break
        number = int(key([seed, used])[:8], 16) % (2**31 - 1) or 1
        batch = jobs(parent, fixed, g, n, number)
        if not batch:
            break
        samples = _samples(
            work.resolve() / f"draw-{used:08d}", run, parent, receptor, batch, number
        )
        if progress:
            progress(used + n)
        for (i, k), mol in sorted(samples.items()):
            position = used + sum(item["count"] for item in batch[:i]) + k + 1
            item = accept(parent, mol, fixed, batch[i], config, position, on_outside)
            if item and item.smiles in seen and on_duplicate:
                on_duplicate(item.smiles, item.site)
            if item and item.smiles not in seen and item.smiles not in emitted:
                emitted.add(item.smiles)
                yield item
        used += n
    if hybrid and len(emitted) < limit and used < max_attempts:
        cfg = config.model_copy(
            update={"generation": g.model_copy(update={"provider": "rdkit_local"})}
        )
        for item in local(
            parent,
            config=cfg,
            fixed=fixed,
            seed=seed,
            seen=seen,
            # Overlap with existing model proposals consumes attempts, not output slots.
            limit=limit,
            max_attempts=max_attempts - used,
            progress=(lambda count: progress(count + used)) if progress else None,
            on_duplicate=on_duplicate,
            on_outside=(lambda count, *row: on_outside(count + used, *row)) if on_outside else None,
        ):
            if item.smiles not in emitted:
                emitted.add(item.smiles)
                yield replace(item, attempt=item.attempt + used)
                if len(emitted) >= limit:
                    return
