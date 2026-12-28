"""Apply the configured template count and regenerate comparable CSV views."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from leadopt.config import Config
from leadopt.generation_csv import GenerationRecord, write_generation_csv
from leadopt.network import NetworkFit
from leadopt.selection import (
    Decision,
    final_candidates,
    improved,
    next_templates,
    ranked_candidates,
    selection_evidence,
    selection_reason,
)


@dataclass(frozen=True)
class GenerationResult:
    records: tuple[GenerationRecord, ...]
    templates: tuple[Decision, ...]
    finals: tuple[Decision, ...]
    files: dict[int, dict[str, Path]]
    recommended: tuple[Decision, ...] = ()


def finish_generation(
    out: Path,
    generation: int,
    records: Iterable[GenerationRecord],
    *,
    previous: Mapping[int, Sequence[GenerationRecord]],
    fit: NetworkFit,
    config: Config,
    write_csv: bool = True,
) -> GenerationResult:
    """Run at a generation barrier, after any resampling and all result QC.

    Previous records carry immutable historical template flags. Only the
    current batch competes for the next generation. Final selection and
    contrasts reflect the latest fit across the whole history.
    """
    if not 1 <= generation <= config.search.max_generations or set(previous) != set(
        range(1, generation)
    ):
        raise ValueError("Expected contiguous generations within the search limit")
    current = tuple(records)
    if any(r.candidate.generation != generation for r in current):
        raise ValueError("Unexpected generation in current batch")

    def endpoints(rows):
        return (r.candidate for r in rows if r.fep_attempt_ids or r.fep_reused)

    exploratory = config.schema_version == 2
    templates = tuple(
        ranked_candidates(current, fit, config)
        if exploratory
        else next_templates(endpoints(current), fit, config)
    )
    chosen = {row.candidate.pose_id: (i, row) for i, row in enumerate(templates, 1)}

    def mark(record):
        selection = chosen.get(record.candidate.pose_id)
        if selection is None:
            if record.is_template:
                return replace(
                    record,
                    is_template=False,
                    promotion_ddg=None,
                    promotion_se=None,
                    selection_rank=None,
                    selection_reason="",
                    selection_evidence_origin="",
                    selection_ddg=None,
                    selection_se=None,
                    selection_seed_ddg=None,
                    selection_seed_se=None,
                    selection_seed_bound_kcal_mol=None,
                    rbfe_improvement_confirmed=False,
                    seed_improvement_confirmed=False,
                )
            return record
        rank, decision = selection
        origin, evidence = selection_evidence(decision, fit) if exploratory else ("", None)
        rbfe = config.rbfe
        return replace(
            record,
            is_template=True,
            promotion_ddg=decision.parent.ddg,
            promotion_se=decision.parent.se,
            selection_rank=rank if exploratory else None,
            selection_reason=selection_reason(evidence) if evidence else "",
            selection_evidence_origin=origin,
            selection_ddg=evidence.ddg if evidence else None,
            selection_se=evidence.se if evidence else None,
            selection_seed_ddg=decision.seed.ddg if exploratory else None,
            selection_seed_se=decision.seed.se if exploratory else None,
            selection_seed_bound_kcal_mol=(
                decision.seed_bound if origin in {"parent", "seed"} else None
            ),
            rbfe_improvement_confirmed=exploratory and not decision.promotion_failures,
            seed_improvement_confirmed=exploratory
            and improved(
                decision.seed, rbfe.uncertainty_multiplier, rbfe.min_gain_vs_seed_kcal_mol
            ),
        )

    marked = tuple(mark(r) for r in current)
    history = {**previous, generation: marked}
    eligible = (c for rows in history.values() for c in endpoints(rows))
    finals = tuple(final_candidates(eligible, fit, config))
    recommended = ()
    if exploratory:
        all_rows = (r for rows in history.values() for r in rows)
        recommended = tuple(ranked_candidates(all_rows, fit, config, recommend=True))
    if not write_csv:
        return GenerationResult(marked, templates, finals, {}, recommended)
    final_ids = {row.candidate.pose_id for row in finals}
    files = {
        n: write_generation_csv(out, n, rows, fit=fit, config=config, final_pose_ids=final_ids)
        for n, rows in sorted(history.items())
    }
    return GenerationResult(marked, templates, finals, files, recommended)
