"""Publish cross-generation views from the latest generation barrier."""

import csv
import json
from contextlib import ExitStack
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from rdkit import Chem

from leadopt.chemistry.generate import canonical
from leadopt.generation import GenerationResult
from leadopt.generation_csv import GenerationRecord, generation_columns
from leadopt.network import NetworkFit

_FILES = ("compounds.csv", "templates.csv", "final.csv", "final.sdf", "edges.csv", "lineage.json")
_EDGE = ("calculation_id", "generation", "a", "b", "ddg", "se", "reason", "protocol")
_LINEAGE = (
    "generation",
    "batch_id",
    "proposal_id",
    "structure_id",
    "pose_id",
    "parent_pose_id",
    "lineage",
    "is_template",
    "is_final",
    "fep_role",
    "fep_attempt_ids",
    "fep_path",
    "generator",
    "edit_site",
    "promotion_ddg_vs_parent",
    "promotion_se_vs_parent",
)
_ORIGIN = ("structure_id", "generation", "parent_pose_id", "edit_site")


def _edges(edges, fit):
    rows = []
    for edge in edges:
        row = {key: edge.get(key) for key in _EDGE}
        for key in ("ddg", "se"):
            if row[key] not in (None, "") and not isfinite(float(row[key])):
                row[key] = None
        row["reason"] = row["reason"] or fit.excluded.get(row["calculation_id"], "")
        rows.append(row)
    return sorted(rows, key=lambda r: (int(r["generation"] or 0), r["calculation_id"] or ""))


def _write_pose(writer, poses, row):
    key = row["pose_id"]
    mol = poses.get(key)
    if mol is None or mol.GetNumConformers() != 1 or not mol.GetConformer().Is3D():
        raise ValueError(f"Missing verified 3D pose {key}")
    if canonical(mol) != row["smiles"] or not np.isfinite(mol.GetConformer().GetPositions()).all():
        raise ValueError(f"Invalid pose or inconsistent structure for {key}")
    mol = Chem.Mol(mol)
    mol.SetProp("_Name", row["structure_id"])
    for name in mol.GetPropNames():
        mol.ClearProp(name)
    for name, value in row.items():
        if value != "":
            mol.SetProp(name, str(value))
    writer.write(mol)


def _check_sdf(path, poses, finals):
    # RDKit's standard SD writer rounds Cartesian coordinates to four decimal places.
    if not finals:
        if path.stat().st_size:
            raise ValueError("Expected an empty final SDF")
        return
    with path.open("rb") as stream:
        records = Chem.ForwardSDMolSupplier(stream, removeHs=False)
        for decision, saved in zip(finals, records, strict=True):
            key = decision.candidate.pose_id
            if (
                saved is None
                or saved.GetProp("pose_id") != key
                or canonical(saved) != canonical(poses[key])
                or not np.allclose(
                    saved.GetConformer().GetPositions(),
                    poses[key].GetConformer().GetPositions(),
                    rtol=0,
                    atol=5.1e-5,
                )
            ):
                raise ValueError(f"Final SDF round-trip failed for {key}")


def publish(
    out: Path,
    *,
    result: GenerationResult | None,
    history: dict[int, tuple[GenerationRecord, ...]],
    fit: NetworkFit,
    edges: list[dict],
    poses: dict[str, Chem.Mol],
    other_origins=(),
    biohop: bool = False,
) -> dict[str, str]:
    """Stage all views before replacement. Stream nonfinal rows to bound memory."""
    out.mkdir(parents=True, exist_ok=True)
    finals = result.finals if result else ()
    files = result.files if result else {}
    generations = dict(history)
    if files:
        generations.setdefault(max(files), result.records)
    if set(generations) != set(files):
        raise ValueError("Incomplete generation exports")
    graph = _edges(edges, fit)
    columns = generation_columns(biohop)
    final_columns = ("rank", "seed_bound_kcal_mol", *columns)
    origin_columns = (*_ORIGIN, "generation_seed_id") if biohop else _ORIGIN
    with TemporaryDirectory(dir=out) as tmp:
        directory = Path(tmp)
        with ExitStack() as stack:

            def table(filename, columns):
                handle = stack.enter_context(
                    (directory / filename).open("w", encoding="utf-8", newline="")
                )
                writer = csv.DictWriter(handle, columns, lineterminator="\n")
                writer.writeheader()
                return writer

            table("edges.csv", _EDGE).writerows(graph)
            compounds = table("compounds.csv", columns)
            templates = table("templates.csv", columns)
            selected = table("final.csv", final_columns)
            sdf = stack.enter_context(Chem.SDWriter(str(directory / "final.sdf")))
            sdf.SetProps(list(final_columns))
            lineage = stack.enter_context((directory / "lineage.json").open("w", encoding="utf-8"))
            meta = {
                "seed_pose_id": fit.nodes[0],
                "energy_unit": "kcal/mol",
                "cycles": [asdict(c) for c in fit.cycles],
                "other_origins": [
                    dict(zip(origin_columns, origin, strict=True)) for origin in other_origins
                ],
                "excluded": fit.excluded,
                "edges": graph,
                "final_pose_ids": [d.candidate.pose_id for d in finals],
            }
            lineage.write(
                json.dumps(meta, sort_keys=True, allow_nan=False)[:-1] + ', "proposals": ['
            )
            separator = ""
            final_rows = {}
            for generation, records in sorted(generations.items()):
                with files[generation]["all"].open(encoding="utf-8", newline="") as handle:
                    reader = csv.DictReader(handle)
                    if tuple(reader.fieldnames or ()) != columns:
                        raise ValueError("Unexpected generation CSV header")
                    expected = {
                        (r.candidate.parent_pose_id, r.batch_id, r.proposal_id): r for r in records
                    }
                    for row in reader:
                        origin = row["parent_pose_id"], row["batch_id"], row["proposal_id"]
                        record = expected.pop(origin, None)
                        if (
                            int(row["generation"]) != generation
                            or record is None
                            or row["structure_id"] != record.candidate.structure_id
                            or row["pose_id"] != record.candidate.pose_id
                        ):
                            raise ValueError("Generation CSV mismatch")
                        if biohop and (
                            any(row[k] != v for k, v in record.seed_csv().items())
                            or (record.generator and record.generator != row["generator"])
                        ):
                            raise ValueError("Generation seed mismatch")
                        compounds.writerow(row)
                        if row["is_template"] == "1":
                            templates.writerow(row)
                        if row["is_final"] == "1":
                            key = row["pose_id"]
                            if key in final_rows:
                                raise ValueError(f"Duplicate final pose {key}")
                            final_rows[key] = row
                        proposal = {k: row[k] for k in _LINEAGE}
                        if biohop:
                            proposal.update(record.seed_fields())
                        proposal["generation"] = generation
                        proposal["fep_attempt_ids"] = json.loads(row["fep_attempt_ids"] or "[]")
                        proposal["fep_path"] = json.loads(row["fep_path"] or "[]")
                        proposal["fep_reused_ids"] = json.loads(row["fep_reused_ids"] or "[]")
                        for field in ("promotion_ddg_vs_parent", "promotion_se_vs_parent"):
                            proposal[field] = float(row[field]) if row[field] else None
                        for flag in ("is_template", "is_final"):
                            proposal[flag] = row[flag] == "1"
                        lineage.write(separator + json.dumps(proposal, ensure_ascii=False))
                        separator = ",\n"
                    if expected:
                        raise ValueError("Incomplete generation CSV")
            lineage.write("]}\n")
            if set(final_rows) != set(meta["final_pose_ids"]):
                raise ValueError("Generation final flags do not match the latest ranking")
            for rank, decision in enumerate(finals, 1):
                candidate = decision.candidate
                row = final_rows[candidate.pose_id]
                if (
                    row["structure_id"] != candidate.structure_id
                    or row["parent_pose_id"] != candidate.parent_pose_id
                    or row["smiles"] != canonical(candidate.mol)
                    or decision.seed != fit.contrast(fit.nodes[0], candidate.pose_id)
                    or decision.parent != fit.contrast(candidate.parent_pose_id, candidate.pose_id)
                    or decision.final_failures
                    or any(
                        row[f"ddg_vs_{name}"] != ("" if diff.ddg is None else str(diff.ddg))
                        or row[f"se_vs_{name}"] != ("" if diff.se is None else str(diff.se))
                        or row[f"{name}_qc"] != diff.status
                        for name, diff in (("seed", decision.seed), ("parent", decision.parent))
                    )
                ):
                    raise ValueError("Final identity or RBFE evidence mismatch")
                row.update(rank=rank, seed_bound_kcal_mol=decision.seed_bound)
                selected.writerow(row)
                _write_pose(sdf, poses, row)
        _check_sdf(directory / "final.sdf", poses, finals)
        for name in _FILES:
            (directory / name).replace(out / name)
    return {name: name for name in _FILES}
