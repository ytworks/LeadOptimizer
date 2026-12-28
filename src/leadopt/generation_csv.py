"""One generation of proposal-level CSVs, with the same columns in every view."""

import csv
import json
import multiprocessing as mp
import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from itertools import batched
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import get_args

from rdkit import Chem

from leadopt.adapters.ankyra import DockingScore
from leadopt.config import Config, PropertyName
from leadopt.network import Contrast, NetworkFit
from leadopt.selection import (
    Candidate,
    assess,
    chemical_rules,
    conservative_bound,
    improved,
    score_molecule,
    selection_reason,
)
from leadopt.workers import available_cpus


@contextmanager
def outside_neighborhood(out, generation, resample, *, biohop=False):
    """Stream rejected hops separately. Replaying a wave replaces its own file."""
    directory = out / "generations" / f"{generation:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    name = "outside_neighborhood_resample.csv" if resample else "outside_neighborhood.csv"
    with TemporaryDirectory(dir=directory) as tmp:
        temp = Path(tmp) / name
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            written = False

            def record(parent, attempt, site, smiles, reason, similarity, generation_seed_id=""):
                nonlocal written
                if not written:
                    header = (
                        "generation",
                        "parent_pose_id",
                        "attempt",
                        "edit_site",
                        "smiles",
                        "reason",
                        "parent_tanimoto",
                    )
                    writer.writerow((*header, "generation_seed_id") if biohop else header)
                    written = True
                row = generation, parent, attempt, site, smiles, reason, similarity
                writer.writerow((*row, generation_seed_id) if biohop else row)

            yield record
        path = directory / name
        if written:
            temp.replace(path)
        else:
            path.unlink(missing_ok=True)


_PROPERTIES = get_args(PropertyName)
_COLUMNS = (
    "generation",
    "batch_id",
    "proposal_id",
    "structure_id",
    "pose_id",
    "parent_pose_id",
    "lineage",
    "smiles",
    "generator",
    "edit_site",
    "generation_attempt",
    "predock_filtered",
    "filter_reasons",
    "fep_path",
    "fep_reused_ids",
    "promotion_ddg_vs_parent",
    "promotion_se_vs_parent",
    *_PROPERTIES,
    "docking_score",
    "docking_reason",
    "raw_best_docking_score",
    "docking_poses",
    "fep_executed",
    "fep_role",
    "fep_reused",
    "fep_attempt_ids",
    "fep_reason",
    "direct_mapping_reason",
    "mapping_rescued",
    "ddg_vs_parent",
    "se_vs_parent",
    "parent_qc",
    "ddg_vs_seed",
    "se_vs_seed",
    "seed_qc",
    "is_template",
    "is_final",
    "selected",
    "promotion_failures",
    "final_failures",
    "pains",
    "final_penalty",
    "target_penalty",
    *(f"{name}_{mode}_penalty" for mode in ("final", "target") for name in _PROPERTIES),
)
_SEED_COLUMNS = (
    "generation_seed_id",
    "generation_seed_smiles",
    "generation_seed_type",
    "is_biohop_product",
    "biohop_rule_ids",
    "biohop_atom_indices",
    "biohop_reference_ids",
    "parent_tanimoto",
)
_SELECTION_COLUMNS = (
    "control_score",
    "selection_rank",
    "selection_reason",
    "selection_evidence_origin",
    "selection_ddg",
    "selection_se",
    "rbfe_improvement_confirmed",
    "fep_origin",
    "selection_seed_ddg",
    "selection_seed_se",
    "selection_seed_bound_kcal_mol",
    "parent_improvement_confirmed",
    "seed_improvement_confirmed",
)
_BOLTZ2_COLUMNS = (
    "docking_rank",
    "boltz2_affinity",
    "boltz2_probability",
    "boltz2_ligand_iptm",
    "boltz2_confidence",
    "boltz2_rank",
    "boltz2_reason",
)


def generation_columns(biohop: bool, schema_version: int = 1, *, boltz2: bool = False):
    columns = _COLUMNS + _SEED_COLUMNS if biohop else _COLUMNS
    if schema_version == 2:
        columns += _SELECTION_COLUMNS
    return columns + _BOLTZ2_COLUMNS if boltz2 else columns


@dataclass(frozen=True)
class GenerationRecord:
    """One origin of a generated structure. Never join by SMILES or path alone.

    is_template records the historical selection, even if a later network
    overturns the evidence. fep_attempt_ids refers to admitted endpoint MD.
    helper_attempt_ids records a generated bridge's prefix separately so
    inclusion in the execution ledger cannot make it a selection candidate.
    """

    candidate: Candidate
    proposal_id: str
    batch_id: str
    docking_score: float | None
    docking_reason: str = ""
    fep_attempt_ids: tuple[str, ...] = ()
    fep_reused: bool = False
    fep_reason: str = ""
    direct_mapping_reason: str = ""
    is_template: bool = False
    raw_docking: tuple[DockingScore, ...] = ()
    edit_site: str = ""
    attempt: int | None = None
    fep_path: tuple[str, ...] = ()
    reused_ids: tuple[str, ...] = ()
    promotion_ddg: float | None = None
    promotion_se: float | None = None
    filter_reasons: tuple[str, ...] = ()
    generation_seed_id: str = ""
    generation_seed_smiles: str = ""
    generation_seed_type: str = ""
    is_biohop_product: bool = False
    biohop_rule_ids: tuple[str, ...] = ()
    biohop_atom_indices: tuple[tuple[int, ...], ...] = ()
    biohop_reference_ids: tuple[tuple[str, ...], ...] = ()
    generator: str = ""
    parent_tanimoto: float | None = None
    helper_attempt_ids: tuple[str, ...] = ()
    control_score: float | None = None
    selection_rank: int | None = None
    selection_reason: str = ""
    rbfe_improvement_confirmed: bool = False
    fep_origin: str = ""
    selection_evidence_origin: str = ""
    selection_ddg: float | None = None
    selection_se: float | None = None
    selection_seed_ddg: float | None = None
    selection_seed_se: float | None = None
    selection_seed_bound_kcal_mol: float | None = None
    seed_improvement_confirmed: bool = False
    docking_rank: int | None = None
    boltz2_affinity: float | None = None
    boltz2_probability: float | None = None
    boltz2_ligand_iptm: float | None = None
    boltz2_confidence: float | None = None
    boltz2_rank: int | None = None
    boltz2_reason: str = ""

    @property
    def parent_improvement_confirmed(self) -> bool:
        """The original improvement flag always refers to the generating parent."""
        return self.rbfe_improvement_confirmed

    def selection_fields(self):
        """Keep the selection-time evidence independent of the latest fit."""
        return {name: getattr(self, name) for name in _SELECTION_COLUMNS}

    def selection_csv(self):
        return {
            k: "" if v is None else str(int(v) if isinstance(v, bool) else v)
            for k, v in self.selection_fields().items()
        }

    def boltz2_fields(self):
        return {name: getattr(self, name) for name in _BOLTZ2_COLUMNS}

    def boltz2_csv(self):
        return {k: "" if v is None else str(v) for k, v in self.boltz2_fields().items()}

    def seed_fields(self):
        """Each rule, atom group and reference group at the same index describe one route."""
        n = len(self.biohop_rule_ids)
        if len(self.biohop_atom_indices) != n or len(self.biohop_reference_ids) != n:
            raise ValueError("Misaligned BioHop route provenance")
        if self.parent_tanimoto is not None and not 0 <= self.parent_tanimoto <= 1:
            raise ValueError("Invalid parent Tanimoto")
        return {name: getattr(self, name) for name in _SEED_COLUMNS}

    def seed_csv(self):
        fields = self.seed_fields()
        fields["is_biohop_product"] = str(int(self.is_biohop_product))
        fields["parent_tanimoto"] = (
            "" if self.parent_tanimoto is None else str(self.parent_tanimoto)
        )
        for name in ("biohop_rule_ids", "biohop_atom_indices", "biohop_reference_ids"):
            fields[name] = _array(fields[name])
        return fields


def _array(items: tuple) -> str:
    return json.dumps(items, ensure_ascii=False, separators=(",", ":")) if items else ""


def _historical_contrast(ddg: float | None, se: float | None, endpoint: bool) -> Contrast:
    if ddg is None and se is None:
        return Contrast(None, None, "pending")
    if (
        endpoint
        and ddg is not None
        and se is not None
        and isfinite(ddg)
        and isfinite(se)
        and se > 0
    ):
        return Contrast(ddg, se, "unchecked")
    raise ValueError("Invalid historical FEP evidence")


def _validate_selection(record: GenerationRecord, endpoint: bool, config: Config, seed: str):
    if record.control_score is not None and not isfinite(record.control_score):
        raise ValueError("Non-finite docking control")
    if record.fep_origin and (
        not (record.fep_attempt_ids or record.helper_attempt_ids)
        or len(record.fep_path) < len(record.reused_ids) + 2
        or record.fep_path[len(record.reused_ids)] != record.fep_origin
        or record.fep_path[-1] != record.candidate.pose_id
    ):
        raise ValueError("Invalid FEP origin for the recorded path")
    if record.is_template:
        if record.helper_attempt_ids:
            raise ValueError("Cannot select a calculation-only intermediate")
        if (
            record.docking_score is None
            or record.docking_reason
            or record.control_score is None
            or record.fep_reason == "invalid_control"
        ):
            raise ValueError("Template needs a valid docking pose and control")
        if not record.selection_reason or not record.selection_rank or record.selection_rank < 1:
            raise ValueError("Missing template selection rank or reason")
        # Later network revisions may change the comparison. Validate the
        # original decision only against the evidence retained at selection.
        parent = _historical_contrast(record.promotion_ddg, record.promotion_se, endpoint)
        evidence = _historical_contrast(record.selection_ddg, record.selection_se, endpoint)
        vs_seed = _historical_contrast(
            record.selection_seed_ddg, record.selection_seed_se, endpoint
        )
        # A measured zero against a connected parent still determines the tier.
        # Reconstruct the tier independently of the label being validated.
        origin, basis = ("parent", parent) if parent.ddg is not None else ("seed", vs_seed)
        reason = selection_reason(basis)
        if reason == "docking_rank":
            valid = record.selection_evidence_origin == "docking" and evidence.ddg is None
        else:
            valid = record.selection_evidence_origin == origin and evidence == basis
        rbfe = config.rbfe
        k = rbfe.uncertainty_multiplier
        ranked = reason != "docking_rank"
        bound = conservative_bound(vs_seed, k) if ranked else None
        parent_gain = improved(parent, k, rbfe.min_gain_vs_parent_kcal_mol)
        seed_gain = improved(vs_seed, k, rbfe.min_gain_vs_seed_kcal_mol)
        if (
            not valid
            or record.selection_reason != reason
            or (record.candidate.parent_pose_id == seed and vs_seed != parent)
            or (ranked and bound is None)
            or record.selection_seed_bound_kcal_mol != bound
            or record.parent_improvement_confirmed != parent_gain
            or record.seed_improvement_confirmed != seed_gain
        ):
            raise ValueError("Selection conflicts with historical FEP evidence")
    elif (
        record.selection_rank is not None
        or record.selection_reason
        or record.selection_evidence_origin
        or record.selection_ddg is not None
        or record.selection_se is not None
        or record.selection_seed_ddg is not None
        or record.selection_seed_se is not None
        or record.selection_seed_bound_kcal_mol is not None
        or record.seed_improvement_confirmed
        or record.rbfe_improvement_confirmed
        or record.promotion_ddg is not None
        or record.promotion_se is not None
    ):
        raise ValueError("Selection metadata without a template")


def _validate_boltz2(record: GenerationRecord, endpoint: bool, config: Config):
    """A partial snapshot can contain predictions before a wave has been ranked."""
    rank = record.boltz2_rank
    initial = record.docking_rank
    for position in (initial, rank):
        if position is not None and (
            type(position) is not int or not 1 <= position <= config.boltz2.candidates_per_parent
        ):
            raise ValueError("Invalid Boltz-2 screening rank")
    if initial is not None and (
        record.docking_score is None or record.control_score is None or record.docking_reason
    ):
        raise ValueError("Boltz-2 needs a valid docking pose and control")
    affinity = record.boltz2_affinity
    scores = (record.boltz2_probability, record.boltz2_ligand_iptm, record.boltz2_confidence)
    prediction = rank is not None or affinity is not None or any(s is not None for s in scores)
    if prediction and (
        initial is None
        or affinity is None
        or not isfinite(affinity)
        or any(s is None or not 0 <= s <= 1 for s in scores)
    ):
        raise ValueError("Invalid Boltz-2 prediction")
    if endpoint and (rank is None or rank > config.docking.shortlist_per_parent):
        raise ValueError("FEP endpoint outside Boltz-2 shortlist")


def _row(
    record: GenerationRecord, fit: NetworkFit, config: Config, final_pose_ids: set[str], rules
):
    c = record.candidate
    endpoint = bool(record.fep_attempt_ids or record.fep_reused)
    if endpoint and record.helper_attempt_ids:
        raise ValueError("Contradictory FEP roles")
    attempts = record.fep_attempt_ids or record.helper_attempt_ids
    executed = bool(attempts)
    has_fep = executed or record.fep_reused
    if bool(record.filter_reasons) != (record.docking_reason == "predock_filtered") or (
        record.filter_reasons and (record.raw_docking or record.docking_score is not None)
    ):
        raise ValueError("Inconsistent pre-docking filter record")
    if not record.proposal_id or not record.batch_id or not c.structure_id:
        raise ValueError("Missing generated proposal identity")
    if record.docking_score is None:
        if not record.docking_reason or has_fep or c.pose_id:
            raise ValueError("A failed docking needs a reason and cannot supply an FEP pose")
    elif not isfinite(record.docking_score) or not c.pose_id:
        raise ValueError("Expected a finite docking score and its pose ID")
    if any(not key for key in attempts):
        raise ValueError("Empty FEP attempt ID")
    if config.schema_version == 2:
        _validate_selection(record, endpoint, config, fit.nodes[0])
    if config.boltz2.enabled:
        _validate_boltz2(record, endpoint, config)

    decision = assess(c, fit, config, rules=rules)
    final = c.pose_id in final_pose_ids
    if (final or (record.is_template and config.schema_version == 1)) and not endpoint:
        raise ValueError("Cannot select a proposal without FEP evidence")
    if final and decision.final_failures:
        raise ValueError("Final flag conflicts with the latest network or constraints")
    if not has_fep and decision.seed.ddg is not None:
        raise ValueError("Missing FEP provenance for a connected pose")
    props = decision.properties
    reason = record.fep_reason
    if not has_fep:
        reason = reason or "not_run"
    elif decision.seed.ddg is None:
        reason = reason or decision.seed.status
    generator = record.generator
    if not generator and record.edit_site:
        generator = "flowr_root" if record.edit_site.startswith("flowr:") else "rdkit_local"
    return {
        "generation": c.generation,
        "batch_id": record.batch_id,
        "proposal_id": record.proposal_id,
        "structure_id": c.structure_id,
        "pose_id": c.pose_id,
        "parent_pose_id": c.parent_pose_id,
        "lineage": c.lineage,
        "smiles": decision.smiles,
        "generator": generator,
        "edit_site": record.edit_site,
        "generation_attempt": record.attempt,
        "predock_filtered": int(bool(record.filter_reasons)),
        "filter_reasons": _array(record.filter_reasons),
        "fep_path": _array(record.fep_path),
        "fep_reused_ids": _array(record.reused_ids),
        "promotion_ddg_vs_parent": record.promotion_ddg,
        "promotion_se_vs_parent": record.promotion_se,
        **decision.values,
        "docking_score": record.docking_score,
        "docking_reason": record.docking_reason,
        "raw_best_docking_score": min((r.score for r in record.raw_docking), default=None),
        "docking_poses": json.dumps(
            [asdict(r) for r in record.raw_docking], allow_nan=False, separators=(",", ":")
        ),
        "fep_executed": int(executed),
        "fep_role": "endpoint" if endpoint else "intermediate_only" if executed else "",
        "fep_reused": int(record.fep_reused),
        "fep_attempt_ids": _array(attempts),
        "fep_reason": reason,
        "direct_mapping_reason": record.direct_mapping_reason,
        "mapping_rescued": int(
            bool(
                record.direct_mapping_reason
                and len(record.fep_path) > 2
                and endpoint
                and not record.fep_reason
                and decision.parent.status in {"checked", "unchecked"}
            )
        ),
        "ddg_vs_parent": decision.parent.ddg,
        "se_vs_parent": decision.parent.se,
        "parent_qc": decision.parent.status if has_fep else "",
        "ddg_vs_seed": decision.seed.ddg,
        "se_vs_seed": decision.seed.se,
        "seed_qc": decision.seed.status if has_fep else "",
        "is_template": int(record.is_template),
        "is_final": int(final),
        "selected": int(record.is_template or final),
        "promotion_failures": _array(decision.promotion_failures),
        "final_failures": _array(decision.final_failures),
        "pains": _array(decision.pains),
        "final_penalty": props.final.total,
        "target_penalty": props.target.total,
        **{f"{name}_final_penalty": score for name, score in props.final.penalties.items()},
        **{f"{name}_target_penalty": score for name, score in props.target.penalties.items()},
        **(record.seed_csv() if config.biohop.enabled else {}),
        **(record.selection_csv() if config.schema_version == 2 else {}),
        **(record.boltz2_csv() if config.boltz2.enabled else {}),
    }


class _WorkerMol(Chem.Mol):
    """Preserve all RDKit properties without changing global pickle settings."""

    def __reduce__(self):
        flags = Chem.PropertyPickleOptions.AllProps | Chem.PropertyPickleOptions.CoordsAsDouble
        return Chem.Mol, (self.ToBinary(flags),)


def _worker_count(count, limit):
    # Avoid spawning from a child, a notebook or stdin without a replayable entry point.
    entry = getattr(sys.modules.get("__main__"), "__file__", None)
    if count < 512 or limit == 1 or mp.parent_process() or not entry or entry.startswith("<"):
        return 1
    cpus = available_cpus()
    # Limit resident copies of the Python, RDKit and filter catalog runtimes.
    return max(1, min(8, cpus, count // 256, 8 if limit == "auto" else limit))


def _batch_chemistry(config, batch):
    rules = chemical_rules(config)
    return [score_molecule(mol, rules) for mol in batch]


def prepare_chemistry(candidates, config):
    """Precompute expensive chemistry in bounded waves. Small batches stay lazy."""
    rules = chemical_rules(config)
    missing = [c for c in candidates if c.chemistry.rules is not rules]
    workers = _worker_count(len(missing), config.resources.cpu_workers)
    if workers <= 1:
        return rules
    evaluate = partial(_batch_chemistry, config)
    batch_size = 64
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        # Executor.map is eager in Python 3.12. Bound each wave to two batches per worker.
        for wave in batched(missing, 2 * workers * batch_size):
            copies = (_WorkerMol(c.mol) for c in wave)
            batches = pool.map(evaluate, batched(copies, batch_size))
            for candidate, data in zip(wave, (d for batch in batches for d in batch), strict=True):
                candidate.chemistry.store(rules, data)
    return rules


def write_generation_csv(
    out: Path,
    generation: int,
    records: Iterable[GenerationRecord],
    *,
    fit: NetworkFit,
    config: Config,
    final_pose_ids: set[str],
) -> dict[str, Path]:
    """Write all rows once, routing identical rows to both applicable subsets.

    Rebuild on resume. Prepare all three files before replacing any previous view.
    CSV units are Å-based RDKit descriptors and kcal/mol for RBFE values.
    """
    if generation < 1 or "" in final_pose_ids:
        raise ValueError("Expected positive generation and nonempty final pose IDs")
    directory = out / "generations" / f"{generation:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    files = {key: directory / f"{key}.csv" for key in ("all", "selected", "fep")}

    def identity(r):
        return r.candidate.parent_pose_id, r.batch_id, r.proposal_id

    seen, posed = set(), set()
    columns = generation_columns(
        config.biohop.enabled, config.schema_version, boltz2=config.boltz2.enabled
    )
    with TemporaryDirectory(dir=directory) as tmp:
        with ExitStack() as stack:
            writers = {}
            for key, path in files.items():
                handle = stack.enter_context(
                    (Path(tmp) / path.name).open("w", encoding="utf-8", newline="")
                )
                writers[key] = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
                writers[key].writeheader()
            ordered = sorted(records, key=identity)
            for record in ordered:
                c = record.candidate
                if c.generation != generation or c.role != "candidate":
                    raise ValueError("Only generated candidates from this generation are allowed")
                if identity(record) in seen or (c.pose_id and c.pose_id in posed):
                    raise ValueError("Duplicate proposal or ambiguous pose ID")
                seen.add(identity(record))
                if c.pose_id:
                    posed.add(c.pose_id)
            rules = prepare_chemistry((r.candidate for r in ordered), config)
            for record in ordered:
                row = _row(record, fit, config, final_pose_ids, rules)
                writers["all"].writerow(row)
                if row["selected"]:
                    writers["selected"].writerow(row)
                if row["fep_executed"]:
                    writers["fep"].writerow(row)
        for path in files.values():
            (Path(tmp) / path.name).replace(path)
    return files
