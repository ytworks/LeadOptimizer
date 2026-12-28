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
from leadopt.generation_csv import GenerationRecord, _array, generation_columns
from leadopt.network import NetworkFit
from leadopt.selection import selection_reason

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


def _check_provenance(row, record: GenerationRecord, fit: NetworkFit):
    """Bind generated CSV route fields to the actual attempts, including helper prefixes."""
    attempts = record.fep_attempt_ids or record.helper_attempt_ids
    endpoint = bool(record.fep_attempt_ids or record.fep_reused)
    role = "endpoint" if endpoint else "intermediate_only" if attempts else ""
    reason = record.fep_reason
    if not reason:
        if not role:
            reason = "not_run"
        else:
            seed = fit.contrast(fit.nodes[0], record.candidate.pose_id)
            if seed.ddg is None:
                reason = seed.status
    rescued = bool(
        record.direct_mapping_reason
        and len(record.fep_path) > 2
        and endpoint
        and not record.fep_reason
        and fit.contrast(record.candidate.parent_pose_id, record.candidate.pose_id).status
        in {"checked", "unchecked"}
    )
    if (
        row["fep_role"] != role
        or row["fep_attempt_ids"] != _array(attempts)
        or row["fep_path"] != _array(record.fep_path)
        or row["fep_reused_ids"] != _array(record.reused_ids)
        or row["fep_reused"] != str(int(record.fep_reused))
        or row["fep_executed"] != str(int(bool(attempts)))
        or row["fep_reason"] != reason
        or row["direct_mapping_reason"] != record.direct_mapping_reason
        or row["mapping_rescued"] != str(int(rescued))
    ):
        raise ValueError("Generation FEP provenance mismatch")


def _write_pose(writer, poses, row, selected):
    key = row["pose_id"]
    mol = poses.get(key)
    if mol is None or mol.GetNumConformers() != 1 or not mol.GetConformer().Is3D():
        raise ValueError(f"Missing verified 3D pose {key}")
    if canonical(mol) != row["smiles"] or not np.isfinite(mol.GetConformer().GetPositions()).all():
        raise ValueError(f"Invalid pose or inconsistent structure for {key}")
    # Both objects describe the same accepted input before any SDF rounding.
    # Matching SMILES alone would permit a different binding mode to inherit a score.
    if (
        selected.GetNumConformers() != 1
        or not selected.GetConformer().Is3D()
        or not np.array_equal(
            mol.GetConformer().GetPositions(), selected.GetConformer().GetPositions()
        )
    ):
        raise ValueError(f"Ranked pose coordinates differ from the accepted input for {key}")
    mol = Chem.Mol(mol)
    mol.SetProp("_Name", row["structure_id"])
    for name in mol.GetPropNames():
        mol.ClearProp(name)
    for name, value in row.items():
        if value is not None and value != "":
            mol.SetProp(name, str(value))
    writer.write(mol)


def _check_sdf(path, poses, decisions):
    # RDKit's standard SD writer rounds Cartesian coordinates to four decimal places.
    if not decisions:
        if path.stat().st_size:
            raise ValueError(f"Expected an empty {path.name}")
        return
    with path.open("rb") as stream:
        records = Chem.ForwardSDMolSupplier(stream, removeHs=False)
        for decision, saved in zip(decisions, records, strict=True):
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
                raise ValueError(f"{path.name} round-trip failed for {key}")


def _ranked(directory, name, columns, decisions, rows, fit, poses, docking_poses):
    """Build each ranking independently, including when the same pose appears in both."""
    recommended = name == "recommended"
    reason = ("recommendation_reason",) if recommended else ()
    fields = ("rank", "seed_bound_kcal_mol", *reason, *columns)
    sdf_path = directory / f"{name}.sdf"
    verified = {}
    with (
        (directory / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream,
        Chem.SDWriter(str(sdf_path)) as sdf,
    ):
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        sdf.SetProps(list(fields))
        for rank, decision in enumerate(decisions, 1):
            candidate = decision.candidate
            key = candidate.pose_id
            row = rows[key]
            endpoint = row["fep_role"] == "endpoint"
            if (
                key in verified
                or row["structure_id"] != candidate.structure_id
                or row["parent_pose_id"] != candidate.parent_pose_id
                or row["smiles"] != canonical(candidate.mol)
                or decision.seed != fit.contrast(fit.nodes[0], key)
                or decision.parent != fit.contrast(candidate.parent_pose_id, key)
                or (not recommended and (not endpoint or decision.final_failures))
                or any(
                    row[f"ddg_vs_{axis}"] != ("" if diff.ddg is None else str(diff.ddg))
                    or row[f"se_vs_{axis}"] != ("" if diff.se is None else str(diff.se))
                    or row[f"{axis}_qc"] != (diff.status if endpoint else "")
                    for axis, diff in (("seed", decision.seed), ("parent", decision.parent))
                )
            ):
                raise ValueError(f"{name} identity or RBFE evidence mismatch")
            ranked = dict(row, rank=rank, seed_bound_kcal_mol=decision.seed_bound)
            if recommended:
                ranked["recommendation_reason"] = selection_reason(decision.seed)
            # A docking-only recommendation has no cuFEP pose. For any admitted
            # endpoint the original, checked RBFE input must still be present.
            verified[key] = poses.get(key) if endpoint else docking_poses.get(key)
            writer.writerow(ranked)
            _write_pose(sdf, verified, ranked, candidate.mol)
    _check_sdf(sdf_path, verified, decisions)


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
    schema_version: int = 1,
    boltz2: bool = False,
) -> dict[str, str]:
    """Stage all views before replacement. Stream nonfinal rows to bound memory."""
    out.mkdir(parents=True, exist_ok=True)
    finals = result.finals if result else ()
    exploratory = schema_version == 2
    recommended = result.recommended if result and exploratory else ()
    recommendation_ids = {d.candidate.pose_id for d in recommended}
    exports = (*_FILES, "recommended.csv", "recommended.sdf") if exploratory else _FILES
    files = result.files if result else {}
    generations = dict(history)
    if files:
        generations.setdefault(max(files), result.records)
    if set(generations) != set(files):
        raise ValueError("Incomplete generation exports")
    graph = _edges(edges, fit)
    columns = generation_columns(biohop, schema_version, boltz2=boltz2)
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
            if exploratory:
                meta["recommended_pose_ids"] = [d.candidate.pose_id for d in recommended]
            lineage.write(
                json.dumps(meta, sort_keys=True, allow_nan=False)[:-1] + ', "proposals": ['
            )
            separator = ""
            final_rows = {}
            recommended_rows, docking_poses = {}, {}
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
                        _check_provenance(row, record, fit)
                        if boltz2 and any(row[k] != v for k, v in record.boltz2_csv().items()):
                            raise ValueError("Generation Boltz-2 prediction mismatch")
                        if biohop and (
                            any(row[k] != v for k, v in record.seed_csv().items())
                            or (record.generator and record.generator != row["generator"])
                        ):
                            raise ValueError("Generation seed mismatch")
                        if exploratory and (
                            row["is_template"] != str(int(record.is_template))
                            or any(row[k] != v for k, v in record.selection_csv().items())
                            or any(
                                row[k] != ("" if v is None else str(v))
                                for k, v in (
                                    ("promotion_ddg_vs_parent", record.promotion_ddg),
                                    ("promotion_se_vs_parent", record.promotion_se),
                                )
                            )
                        ):
                            raise ValueError("Generation selection mismatch")
                        compounds.writerow(row)
                        if row["is_template"] == "1":
                            templates.writerow(row)
                        if row["is_final"] == "1":
                            key = row["pose_id"]
                            if key in final_rows:
                                raise ValueError(f"Duplicate final pose {key}")
                            final_rows[key] = row
                        if row["pose_id"] in recommendation_ids:
                            key = row["pose_id"]
                            if (
                                not key
                                or key in recommended_rows
                                or record.helper_attempt_ids
                                or record.control_score is None
                                or record.docking_score is None
                                or record.docking_reason
                                or record.fep_reason == "invalid_control"
                                or row["docking_score"] != str(record.docking_score)
                            ):
                                raise ValueError("Recommendation provenance mismatch")
                            recommended_rows[key] = row
                            if not row["fep_role"]:
                                docking_poses[key] = record.candidate.mol
                        proposal = {k: row[k] for k in _LINEAGE}
                        if biohop:
                            proposal.update(record.seed_fields())
                        if exploratory:
                            proposal.update(record.selection_fields())
                        if boltz2:
                            proposal.update(record.boltz2_fields())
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
            if set(recommended_rows) != recommendation_ids:
                raise ValueError("Missing recommended pose in generation exports")
        _ranked(directory, "final", columns, finals, final_rows, fit, poses, {})
        if exploratory:
            _ranked(
                directory,
                "recommended",
                columns,
                recommended,
                recommended_rows,
                fit,
                poses,
                docking_poses,
            )
        for name in exports:
            (directory / name).replace(out / name)
    return {name: name for name in exports}
