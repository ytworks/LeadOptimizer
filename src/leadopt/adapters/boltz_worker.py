"""Standalone worker for the isolated Boltz-2 environment in the GPU image."""

import argparse
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

logger = logging.getLogger(__name__)

VERSION = "2.2.1"
STANDARDIZATION_CHANGED = "standardization_changed"
CACHE = Path("/opt/boltz-cache")
ASSETS = {
    "boltz2_conf.ckpt": "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1",
    "boltz2_aff.ckpt": "dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e",
    "mols.tar": "39e076d96dbec6b4e86982bbda16f3a53a2a60c9bdc17828d88f6f9a0c7d1fd7",
}


def verify_assets(cache: Path, *, prepare=False):
    for name, expected in ASSETS.items():
        with (cache / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Invalid Boltz-2 asset SHA-256 for {name}")
    if prepare:
        with tarfile.open(cache / "mols.tar") as archive:
            archive.extractall(cache, filter="data")
    if not any((cache / "mols").glob("*.pkl")):
        raise ValueError("Missing Boltz-2 molecule dictionary")


def _check():
    import torch
    from boltz.main import (
        Boltz2,
        Boltz2DiffusionParams,
        BoltzSteeringParams,
        MSAModuleArgs,
        PairformerArgsV2,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("Boltz-2 requires CUDA")
    with torch.no_grad():
        for filename in ("boltz2_conf.ckpt", "boltz2_aff.ckpt"):
            model = (
                Boltz2.load_from_checkpoint(
                    CACHE / filename,
                    strict=True,
                    map_location="cpu",
                    diffusion_process_args=asdict(Boltz2DiffusionParams()),
                    pairformer_args=asdict(PairformerArgsV2()),
                    msa_args=asdict(MSAModuleArgs()),
                    steering_args=asdict(BoltzSteeringParams()),
                    ema=False,
                )
                .eval()
                .cuda()
            )
            if not next(model.parameters()).is_cuda:
                raise RuntimeError(f"Boltz-2 failed to load {filename} on GPU")
            del model
    return {"boltz": VERSION, "torch": torch.__version__, "sha256": ASSETS, "cuda": True}


def _input(request, smiles):
    proteins = request["proteins"]
    ids = [p["id"] for p in proteins]
    return {
        "version": 1,
        "sequences": [
            *({"protein": p} for p in proteins),
            {"ligand": {"id": "L", "smiles": smiles}},
        ],
        "templates": [
            {"pdb": request["template"], "chain_id": ids, "template_id": [i + "1" for i in ids]}
        ],
        "properties": [{"affinity": {"binder": "L"}}],
    }


def _validate(request):
    jobs = request["jobs"]
    names = [job["id"] for job in jobs]
    if len(names) != len(set(names)) or not all(
        re.fullmatch("[a-z0-9][a-z0-9_-]*", k) for k in names
    ):
        raise ValueError("Invalid or duplicate Boltz-2 job ID")
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if not (1 <= len(devices) == request["gpus"] <= len(jobs)) or len(set(devices)) != len(devices):
        raise ValueError("Unexpected Boltz-2 GPU allocation")
    proteins = request["proteins"]
    ids = {p["id"] for p in proteins}
    if not ids or "L" in ids or len(ids) != len(proteins):
        raise ValueError("Invalid protein chain IDs")
    if not Path(request["template"]).is_file():
        raise ValueError("Missing Boltz-2 template")
    for protein in proteins:
        msa = Path(protein["msa"])
        if not msa.is_absolute() or msa.suffix not in (".a3m", ".csv") or not msa.is_file():
            raise ValueError("Boltz-2 requires a local MSA")
    return devices


def _same_molecule(smiles):
    # The upstream affinity path applies ChEMBL standardization before embedding.
    from boltz.data.parse.schema import standardize
    from rdkit import Chem

    def canonical(s):
        return Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=True)

    return canonical(smiles) == canonical(standardize(smiles))


def _result(root, job, protein_ids):
    name = job["id"]
    record = json.loads((root / "processed/records" / f"{name}.json").read_text())
    if record["id"] != name or not record["affinity"]:
        raise ValueError("Wrong Boltz-2 target")
    # Boltz can silently substitute a dummy MSA. The ligand normally has
    # msa_id=-1, and identical protein chains may share a processed MSA.
    aligned = {
        c["chain_name"]: c["msa_id"] for c in record["chains"] if c["chain_name"] in protein_ids
    }
    for chain in protein_ids:
        msa = aligned.get(chain)
        if not isinstance(msa, str) or msa.strip() in {"", "-1"}:
            raise ValueError(f"Missing processed Boltz-2 MSA for protein {chain}")
    if not protein_ids <= {t["query_chain"] for t in record["templates"]}:
        raise ValueError("Missing processed Boltz-2 protein template")
    folder = root / "predictions" / name
    confidence = json.loads((folder / f"confidence_{name}_model_0.json").read_text())
    affinity = json.loads((folder / f"affinity_{name}.json").read_text())
    result = {"id": name, "smiles": job["smiles"]}
    for key in (
        "affinity_pred_value",
        "affinity_probability_binary",
        "ligand_iptm",
        "confidence_score",
    ):
        value = (affinity if key.startswith("affinity_") else confidence)[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Invalid {key}")
        if key != "affinity_pred_value" and not 0 <= value <= 1:
            raise ValueError(f"Out of range {key}")
        result[key] = value
    return result


def _publish(output, result):
    # A stopped worker must leave either a complete record or a retryable gap.
    with TemporaryDirectory(dir=output.parent) as scratch:
        name = result["id"] + ".json"
        path = Path(scratch) / name
        path.write_text(json.dumps(result, allow_nan=False))
        path.replace(output / name)


def _batch(request, device, jobs, output):
    # A new directory per attempt prevents cached structures from crossing inputs.
    with TemporaryDirectory(dir=output.parent) as scratch:
        work = Path(scratch)
        inputs = work / "inputs"
        inputs.mkdir()
        for job in jobs:
            path = inputs / (job["id"] + ".yaml")
            path.write_text(json.dumps(_input(request, job["smiles"])))
        command = [
            "boltz",
            "predict",
            str(inputs),
            "--model",
            "boltz2",
            "--cache",
            str(CACHE),
            "--out_dir",
            str(work),
            "--devices",
            "1",
            "--accelerator",
            "gpu",
            "--seed",
            str(request["seed"]),
            "--num_workers",
            "0",
            "--preprocessing-threads",
            str(max(1, request["threads"] // request["gpus"])),
        ]
        proc = subprocess.run(
            command,
            check=False,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
            cwd=work,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        print(proc.stdout, file=sys.stderr)
        if "MSA does not match input sequence" in proc.stdout:
            raise ValueError("Boltz-2 substituted a dummy MSA")
        # The CLI skips individual failures even on exit 0. Publish each complete pair.
        root = work / "boltz_results_inputs"
        protein_ids = {p["id"] for p in request["proteins"]}
        for job in jobs:
            try:
                result = _result(root, job, protein_ids)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                print(f"Missing Boltz-2 result for {job['id']}: {exc}", file=sys.stderr)
                continue
            _publish(output, result)
        proc.check_returncode()


def predict(request):
    devices = _validate(request)
    output = Path.cwd() / "results"
    output.mkdir(exist_ok=True)
    valid = []
    for job in request["jobs"]:
        if (output / (job["id"] + ".json")).exists():
            raise ValueError("Stale Boltz-2 result")
        try:
            same = _same_molecule(job["smiles"])
        except Exception:
            # Third-party standardization failures do not prove a changed molecule.
            logger.exception("Cannot standardize Boltz-2 job %s", job["id"])
            continue
        if same is False:
            _publish(
                output,
                {"id": job["id"], "smiles": job["smiles"], "rejected": STANDARDIZATION_CHANGED},
            )
        elif same is True:
            valid.append(job)
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [
            pool.submit(_batch, request, device, valid[i :: len(devices)], output)
            for i, device in enumerate(devices[: len(valid)])
        ]
        for future in futures:
            future.result()


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-cache", action="store_true")
    mode.add_argument("--verify-install", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("request", type=Path, nargs="?")
    args = parser.parse_args()
    verify_assets(CACHE, prepare=args.prepare_cache)
    if args.prepare_cache:
        return
    if version("boltz") != VERSION:
        raise ValueError("Unexpected Boltz version")
    if args.check:
        with redirect_stdout(sys.stderr):
            report = _check()
        print(json.dumps(report))
    elif args.request:
        predict(json.loads(args.request.read_text()))


if __name__ == "__main__":
    main()
