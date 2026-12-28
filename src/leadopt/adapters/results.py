"""Read cuFEP RBFE edges in kcal/mol. Never import the run-local ligand fit."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, ValidationError

from leadopt.network import Observation


@dataclass(frozen=True)
class ExpectedEdge:
    """Identity reserved before launch. a and b are pose-state IDs, in engine order."""

    calculation_id: str
    a: str
    b: str


@dataclass(frozen=True)
class QCReport:
    observations: tuple[Observation, ...]
    rejected: dict[str, tuple[str, ...]]
    execution_error: str | None = None


# cuFEP rbfe.run.edge_result reports one scalar per leg in a repeat but
# lists of distinct backends and window counts in the enclosing edge.
class _Record(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)


Leg = Literal["complex", "solvent"]
Overlap = Annotated[float, Field(ge=0, le=1)]


class _Legs[T](_Record):
    complex: T
    solvent: T


class _WaterMoves(_Record):
    enabled: bool
    excess_chemical_potential_kcal_per_mol: float
    standard_volume_nm3: float
    velocities_of_an_inserted_water: str


class _Treatment(_Record):
    water_moves: _WaterMoves
    # cuFEP emits null when the edge has no dummy atoms.
    dummy_bonded_terms: Literal["separated"] | None


class _Conditions(_Treatment):
    temperature_K: float
    pressure_bar: float
    lrc_method: Literal["none"]


class _Result(_Record):
    ddg: float
    se: PositiveFloat
    complex_dg: float
    solvent_dg: float
    not_reliable: list[Leg]
    few_samples: list[Leg]
    lowest_overlap: _Legs[Overlap]
    lowest_overlap_used: _Legs[Overlap]
    fewest_independent_samples: _Legs[PositiveFloat]


class _Repeat(_Result, _Treatment):
    repeat: Annotated[int, Field(ge=0, le=0)]
    complex_se: PositiveFloat
    solvent_se: PositiveFloat
    windows: _Legs[Annotated[int, Field(ge=2)]]
    backend: _Legs[Literal["cupotential"]]


class _Edge(_Result):
    # The pinned protocol runs one repeat. A new independent calculation
    # receives its own ID and reservation, not a second repeat of this edge.
    repeats: list[_Repeat] = Field(min_length=1, max_length=1)
    windows: _Legs[list[int]]
    backend: _Legs[list[str]]
    conditions: _Conditions
    water_values_not_recorded: list[int] = Field(max_length=0)
    water_rule_not_recorded: list[int] = Field(max_length=0)


def _issues(edge: _Edge, require_samples: bool) -> list[str]:
    repeat = edge.repeats[0]
    issues = []
    # cuFEP checks consistency within one run. Also check the pinned
    # FastMapper/TIP3P protocol across independently launched networks.
    conditions = edge.conditions
    if conditions.temperature_K != 298.15:
        issues.append("protocol_mismatch:temperature_K")
    if conditions.pressure_bar != 1.0:
        issues.append("protocol_mismatch:pressure_bar")
    water = conditions.water_moves
    if (
        not water.enabled
        or water.excess_chemical_potential_kcal_per_mol != -6.09
        or water.standard_volume_nm3 != 0.030345
        or water.velocities_of_an_inserted_water != "turned with it"
    ):
        issues.append("protocol_mismatch:water_moves")
    for name in _Treatment.model_fields:
        if getattr(conditions, name) != getattr(repeat, name):
            issues.append(f"repeat_mismatch:{name}")
    if not math.isclose(repeat.ddg, repeat.complex_dg - repeat.solvent_dg, abs_tol=1e-10):
        issues.append("ddg_leg_mismatch")
    if not math.isclose(repeat.se, math.hypot(repeat.complex_se, repeat.solvent_se), abs_tol=1e-10):
        issues.append("se_leg_mismatch")
    for name in _Result.model_fields:
        if getattr(edge, name) != getattr(repeat, name):
            issues.append(f"repeat_mismatch:{name}")
    for leg in ("complex", "solvent"):
        for name in ("windows", "backend"):
            if getattr(getattr(edge, name), leg) != [getattr(getattr(repeat, name), leg)]:
                issues.append(f"repeat_mismatch:{name}.{leg}")
        # Cross-check both overlap matrices and the effective count against
        # the pinned cuFEP AnalysisConfig defaults, even if flags are stale.
        overlap = min(getattr(repeat.lowest_overlap, leg), getattr(repeat.lowest_overlap_used, leg))
        if leg in edge.not_reliable or leg in repeat.not_reliable or overlap < 0.03:
            issues.append(f"not_reliable:{leg}")
        if require_samples and (
            leg in edge.few_samples
            or leg in repeat.few_samples
            or getattr(repeat.fewest_independent_samples, leg) < 50
        ):
            issues.append(f"few_samples:{leg}")
    return issues


def _failure_reasons(row: dict) -> list[str]:
    # Failed repeats have a different shape. Keep cuFEP's explanation and
    # leg names instead of burying them under missing-field errors.
    reasons = []
    for key in ("not_combined", "not_run", "inconsistent_legs", "not_compared"):
        if row.get(key):
            reasons.append(f"{key}:{row[key]}")
    if isinstance(row.get("repeats"), list):
        for repeat in row["repeats"]:
            if isinstance(repeat, dict):
                for key in ("missing", "no_standard_error", "inconsistent_legs"):
                    if repeat.get(key):
                        reasons.append(f"{key}:{repeat[key]}")
    return reasons


def _unique_keys(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError(f"Duplicate JSON key {key}")
        obj[key] = value
    return obj


def _check_expected(expected: Mapping[tuple[str, str], ExpectedEdge]) -> None:
    ids = set()
    poses = {}
    for (left, right), edge in expected.items():
        if not edge.calculation_id or edge.calculation_id in ids:
            raise ValueError("Missing or duplicate calculation ID")
        ids.add(edge.calculation_id)
        if edge.a == edge.b or (right, left) in expected:
            raise ValueError("Self edge or reverse duplicate in expected edges")
        for label, pose in ((left, edge.a), (right, edge.b)):
            if not label or not pose or "~" in label or poses.setdefault(label, pose) != pose:
                raise ValueError(f"Invalid engine-to-pose mapping for {label!r}")
    if not ids or len(poses) != len(set(poses.values())):
        raise ValueError("Expected a nonempty, unambiguous engine-to-pose mapping")


def _failed_legs(summary, rows, expected) -> dict[tuple[str, str], list[str]]:
    """Cross-check cuFEP rbfe.run.failed_jobs against edge_result's missing legs."""
    failures = summary.get("failed_in_this_run", [])
    if not isinstance(failures, list) or not all(isinstance(line, str) for line in failures):
        raise ValueError("Malformed cuFEP failed_in_this_run")
    if not failures:
        return {}
    if rows.keys() != expected.keys() or "ligands" not in summary:
        raise ValueError("Partial summary does not cover the reserved network")
    errors = {}
    for line in failures:
        # The pinned protocol has a single repeat and tags failures as
        # L00001~L00002/r0/solvent: <reason>. Failed legs never supply ddG.
        tag, _, reason = line.partition(": ")
        unit, repeat, leg = tag.split("/")
        pair = tuple(unit.split("~"))
        if pair not in rows or repeat != "r0" or leg not in ("complex", "solvent") or not reason:
            raise ValueError(f"Unexpected cuFEP failure: {line}")
        row = rows[pair]
        repeats = row.get("repeats")
        if (
            "ddg" in row
            or not isinstance(repeats, list)
            or len(repeats) != 1
            or not isinstance(repeats[0], dict)
            or repeats[0].get("repeat") != 0
            or "ddg" in repeats[0]
            or not isinstance(repeats[0].get("missing"), list)
            or leg not in repeats[0]["missing"]
        ):
            raise ValueError(f"Failure conflicts with cuFEP edge {unit}")
        errors.setdefault(pair, []).append(line)
    return errors


def read_summary(
    path: Path,
    *,
    expected: Mapping[tuple[str, str], ExpectedEdge],
    protocol: str,
    require_sufficient_samples: bool = True,
) -> QCReport:
    """Read one isolated run using its ordered engine IDs and ledger protocol fingerprint.

    An ambiguous or unexpected identity invalidates the file. Incomplete or
    failed measurements are held individually, keyed by calculation ID.
    """
    _check_expected(expected)
    if not protocol or type(require_sufficient_samples) is not bool:
        raise ValueError("Expected a protocol fingerprint and boolean sample policy")
    summary = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    if not isinstance(summary, dict) or not isinstance(summary.get("edges"), list):
        raise TypeError("Expected cuFEP summary.json with an edges array")
    if "ligands" in summary:
        ligands = summary["ligands"]
        if (
            not isinstance(ligands, list)
            or not all(isinstance(name, str) for name in ligands)
            or sorted(ligands) != sorted({name for pair in expected for name in pair})
        ):
            raise ValueError("cuFEP ligand inventory differs from the reserved network")
    rows = {}
    for row in summary["edges"]:
        if not isinstance(row, dict):
            raise TypeError("Invalid cuFEP edge record")
        a, b = row.get("ligand_a"), row.get("ligand_b")
        if not isinstance(a, str) or not isinstance(b, str) or (a, b) not in expected:
            raise ValueError(f"Unplanned cuFEP edge {a}~{b}")
        if (a, b) in rows or row.get("edge") != f"{a}~{b}":
            raise ValueError(f"Duplicate or inconsistent cuFEP edge {a}~{b}")
        rows[a, b] = row

    failures = _failed_legs(summary, rows, expected)
    observations = []
    rejected = {}
    for pair, planned in sorted(expected.items()):
        key = planned.calculation_id
        if pair not in rows:
            rejected[key] = ("missing_edge",)
            continue
        row = rows[pair]
        reasons = _failure_reasons(row) + failures.get(pair, [])
        if summary.get("inconsistent_edges"):
            reasons.append(f"inconsistent_edges:{summary['inconsistent_edges']}")
        if reasons:
            rejected[key] = tuple(reasons)
            continue
        try:
            edge = _Edge.model_validate(row)
        except ValidationError as exc:
            rejected[key] = tuple(
                f"{e['type']}:{'.'.join(map(str, e['loc']))}" for e in exc.errors()
            )
            continue
        reasons = _issues(edge, require_sufficient_samples)
        if reasons:
            rejected[key] = tuple(reasons)
            continue
        observations.append(Observation(key, planned.a, planned.b, edge.ddg, edge.se, protocol))
    error = "cuFEP failed legs: " + "; ".join(summary["failed_in_this_run"]) if failures else None
    return QCReport(tuple(observations), rejected, error)
