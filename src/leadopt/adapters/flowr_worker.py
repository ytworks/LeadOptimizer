"""FLOWR.ROOT subprocess. This file runs in the isolated, pinned model environment."""

import argparse
import hashlib
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path("/opt/flowr")
LOCK = Path("/opt/leadopt/docker/dependencies.lock.json")
MODES = {
    "substructure_inpainting",
    "fragment_growing",
    "scaffold_elaboration",
    "scaffold_hopping",
}


def verify_install(root: Path, lock: Path) -> tuple[Path, dict]:
    """Check the trusted image metadata before any Lightning checkpoint read."""
    metadata = json.loads(lock.read_text())
    revision = (root / "REVISION").read_text().strip()
    if revision != metadata["repositories"]["jule-c/flowr_root"]:
        raise ValueError("FLOWR.ROOT revision mismatch")
    weight = metadata["flowr_checkpoint"]
    path = root / weight["file"]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != weight["sha256"]:
        raise ValueError("FLOWR.ROOT checkpoint SHA-256 mismatch")
    return path, {"revision": revision, "checkpoint_sha256": digest}


def _flags(job: dict, heavy_atoms: int) -> list[str]:
    mode = job["mode"]
    count = job["count"]
    atoms = job.get("change_atoms", [])
    if mode not in MODES or type(count) is not int or count <= 0:
        raise ValueError("Invalid FLOWR.ROOT mode or sample count")
    if not isinstance(atoms, list) or any(
        type(index) is not int or not 0 <= index < heavy_atoms for index in atoms
    ):
        raise ValueError("Invalid FLOWR.ROOT heavy atom index")
    if mode == "substructure_inpainting":
        if not atoms or len(set(atoms)) != len(atoms) or len(atoms) >= heavy_atoms:
            raise ValueError("Expected distinct change atoms and a nonempty retained core")
    elif atoms:
        raise ValueError("Only substructure_inpainting accepts change_atoms")
    flags = ["--" + mode]
    if atoms:
        # Upstream inverts this mask. Passing the fixed atoms would target the core.
        flags.extend(["--substructure", *map(str, atoms)])
    if mode == "fragment_growing":
        size = job.get("grow_size")
        if type(size) is not int or size <= 0:
            raise ValueError("fragment_growing requires positive grow_size")
        flags.extend(["--grow_size", str(size)])
    elif "grow_size" in job:
        raise ValueError("Unexpected grow_size for this mode")
    return flags


def _args(checkpoint: Path, seed: int, count: int, flags: list[str]):
    from flowr.gen.generate_from_pdb import get_args

    # Use the pinned upstream parser for all model and sampler defaults.
    previous = sys.argv
    sys.argv = [
        "flowr.gen.generate_from_pdb",
        "--arch",
        "pocket",
        "--pocket_type",
        "holo",
        "--cut_pocket",
        "--pocket_cutoff",
        "7",
        "--gpus",
        "1",
        "--num_workers",
        "0",
        "--batch_cost",
        str(min(count, 20)),
        "--ckpt_path",
        str(checkpoint),
        "--sample_n_molecules_per_target",
        str(count),
        "--seed",
        str(seed),
        "--final_inpaint",
        *flags,
    ]
    try:
        return get_args()
    finally:
        sys.argv = previous


def _device(torch):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("FLOWR.ROOT requires one visible CUDA GPU")
    return torch.device("cuda:0")


def _load(args, device):
    import torch
    from flowr.scriptutil import load_model
    from flowr.util.device import resolve_device

    if resolve_device(args) != device:
        raise RuntimeError("FLOWR.ROOT selected an unexpected backend")
    torch.set_float32_matmul_precision("high")
    model, hparams, vocab, charges, hybridization, aromatic, _, _ = load_model(args)
    model = model.to(device).eval()
    if next(model.parameters()).device != device or not model.inpainting_mode:
        raise RuntimeError("FLOWR.ROOT conditional model failed placement check")
    if not hparams["remove_hs"]:
        raise RuntimeError("FLOWR.ROOT model must use heavy atoms")
    return model, hparams, vocab, charges, hybridization, aromatic


def _sample(args, device, loaded, parent):
    import numpy as np
    from flowr.gen import utils
    from flowr.gen.generate import generate_ligands_per_target
    from flowr.gen.generate_from_pdb import get_dataset

    model, hparams, vocab, *rest = loaded
    transform, interpolant = utils.load_util(args, hparams, vocab, *rest)
    system = utils.load_data_from_pdb(
        args,
        remove_hs=hparams["remove_hs"],
        remove_aromaticity=hparams["remove_aromaticity"],
        canonicalize_conformer=False,
    )
    # Detect a changed atom order or coordinate frame before applying an index mask.
    xyz = system.ligand.coords.cpu().numpy()
    reference = parent.GetConformer().GetPositions()
    if xyz.shape != reference.shape or not np.allclose(xyz, reference, atol=0.001, rtol=0):
        raise ValueError("FLOWR.ROOT changed the parent heavy atom order or coordinates")
    dataset = get_dataset(system, transform, vocab, interpolant, args, hparams)
    # One traversal, including failed decodes. Upstream evaluate() can draw extra samples.
    for prior, posterior, _, _ in utils.get_dataloader(args, dataset, interpolant):
        yield from generate_ligands_per_target(
            args,
            model,
            prior=prior,
            posterior=posterior,
            pocket_noise=args.pocket_noise,
            guidance_params=utils.get_guidance_params(args),
            device=device,
        )


def _write(output: Path, jobs: list[dict], samples) -> dict:
    import numpy as np
    from rdkit import Chem

    written = attempts = 0
    with TemporaryDirectory(dir=output.parent) as work:
        tmp = Path(work) / "samples.sdf"
        with Chem.SDWriter(str(tmp)) as writer:
            writer.SetProps(["mode", "job_index", "sample_index"])
            for job_index, job in enumerate(jobs):
                n = 0
                for sample_index, mol in enumerate(samples(job_index, job)):
                    n += 1
                    if n > job["count"]:
                        raise RuntimeError("FLOWR.ROOT exceeded the requested attempts")
                    if mol is None or mol.GetNumConformers() != 1 or not mol.GetConformer().Is3D():
                        continue
                    if not np.isfinite(mol.GetConformer().GetPositions()).all():
                        continue
                    mol.SetProp("_Name", f"flowr-{job_index}-{sample_index}")
                    mol.SetProp("mode", job["mode"])
                    mol.SetIntProp("job_index", job_index)
                    mol.SetIntProp("sample_index", sample_index)
                    writer.write(mol)
                    written += 1
                if n != job["count"]:
                    raise RuntimeError("Incomplete FLOWR.ROOT sampling batch")
                attempts += n
        # Publish only the complete result. Never overwrite a previous attempt.
        os.link(tmp, output)
    return {"attempts": attempts, "written": written}


def _generate(request: dict, checkpoint: Path, device) -> dict:
    from rdkit import Chem

    protein, ligand, output = (Path(request[key]) for key in ("protein", "ligand", "output"))
    if not protein.is_file() or not ligand.is_file() or output.exists():
        raise ValueError("FLOWR.ROOT requires a PDB, a parent SDF and a new output path")
    with Chem.SDMolSupplier(str(ligand), removeHs=False) as source:
        if len(source) != 1 or source[0] is None:
            raise ValueError("FLOWR.ROOT requires one parent molecule")
        parent = Chem.RemoveHs(source[0])
    if parent.GetNumAtoms() != parent.GetNumHeavyAtoms() or not parent.GetConformer().Is3D():
        raise ValueError("Expected a 3D parent with unambiguous heavy atom order")
    jobs = request["jobs"]
    if not jobs or type(request["seed"]) is not int:
        raise ValueError("Missing FLOWR.ROOT jobs or seed")
    flags = [_flags(job, parent.GetNumAtoms()) for job in jobs]
    loaded = None
    mode = None

    def sample(index, job):
        nonlocal loaded, mode
        seed = (request["seed"] + index) % (2**32)
        args = _args(checkpoint, seed, job["count"], flags[index])
        args.pdb_file, args.ligand_file = str(protein), str(ligand)
        args.data_path = args.save_dir = str(output.parent)
        # The model caches the mode. The interpolant takes the atom mask for each job.
        if mode != job["mode"]:
            loaded = None
            loaded = _load(args, device)
            mode = job["mode"]
        yield from _sample(args, device, loaded, parent)

    return _write(output, jobs, sample)


def main():
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--verify-install", action="store_true")
    options.add_argument("--check", action="store_true")
    options.add_argument("--request", type=Path)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        checkpoint, result = verify_install(ROOT, LOCK)
        import torch

        if not torch.version.cuda:
            raise RuntimeError("FLOWR.ROOT requires the CUDA wheel of PyTorch")
        if args.verify_install:
            # No GPU at image build time. Exercise the pinned imports and parser.
            _args(checkpoint, 0, 1, ["--fragment_growing", "--grow_size", "1"])
        else:
            device = _device(torch)
            result["device"] = str(device)
            if args.check:
                _load(_args(checkpoint, 0, 1, ["--fragment_growing", "--grow_size", "1"]), device)
            else:
                result.update(_generate(json.loads(args.request.read_text()), checkpoint, device))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
