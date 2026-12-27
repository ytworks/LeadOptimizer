"""Offline, opt-in comparison of benchmark checkpoints and generation CSVs."""

import csv
import json
import os
import shutil
from pathlib import Path

import pytest
from pydantic import Field

from leadopt.chemistry.poses import fixed_core, read_seed, seed_box
from leadopt.config import Config, PredockFilter
from leadopt.generation_csv import write_generation_csv
from leadopt.search import Search
from leadopt.state import digest, key


class _Offline:
    def emit(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        pytest.fail("Replaying a complete batch must never launch an engine")


class _LegacyConfig(Config):
    # Search hashes model_dump() into each draw request. Keep the exact old
    # identity while still making the old behavior explicit to the generator.
    predock_filter: PredockFilter = Field(default=PredockFilter(enabled=False), exclude=True)


def _replay_config(saved):
    model = Config if "predock_filter" in saved else _LegacyConfig
    return model.model_validate(saved)


def _legacy_csv(path):
    """Project only the two new fields out of the regenerated temporary file."""
    projected = path.with_suffix(".legacy.csv")
    with path.open(newline="") as stream, projected.open("w", newline="") as output:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames.copy()
        fields.remove("predock_filtered")
        fields.remove("filter_reasons")
        writer = csv.DictWriter(
            output, fieldnames=fields, lineterminator="\n", extrasaction="ignore"
        )
        writer.writeheader()
        for row in reader:
            assert row["predock_filtered"] == "0" and row["filter_reasons"] == ""
            writer.writerow(row)
    return projected


def replay(source, tmp_path):
    summary = json.loads((source / "summary.json").read_text())
    saved = json.loads((source / "resolved.json").read_text())
    config = _replay_config(saved)
    assert config.generation.provider == "rdkit_local"
    seed_file = source / "inputs/seed.sdf"
    receptor = source / "receptor.pdb"
    assert digest(seed_file) == summary["seed_sha256"]
    assert digest(receptor) == summary["receptor_sha256"]
    seed = read_seed(seed_file)
    core = fixed_core(
        seed,
        smarts=config.generation.fixed_core_smarts,
        indices=config.generation.fixed_seed_heavy_atom_indices,
    )
    box = seed_box(
        seed,
        padding=config.docking.box_padding_per_side_A,
        min_edge=config.docking.min_box_edge_A,
    )
    shutil.copyfile(source / "state.sqlite", tmp_path / "state.sqlite")
    engine = Search(tmp_path, config, _Offline(), seed, core, box, receptor, "docking-only")
    engine.attempts = {"seed": 0}
    engine.offsets = engine.attempts.copy()
    engine.cores = {}
    before = engine.budget.counts()
    assert before.started == summary["total_evaluations"]
    records = {}
    for resample in range(config.search.max_resamples_without_promotion + 1):
        engine._generate(1, {"seed": engine.seed}, bool(resample), records)
    assert engine.budget.counts() == before
    assert engine.db.count() == summary["rbfe_edges"] == 0
    assert len(records) == summary["requested"] == summary["generated"]
    assert (
        key([(name, row.candidate.structure_id) for name, row in records.items()])
        == summary["ordered_proposals_sha256"]
    )
    assert sum(bool(row.raw_docking) for row in records.values()) == summary["raw_scores"]
    assert sum(row.docking_score is not None for row in records.values()) == summary["accepted"]
    tables = write_generation_csv(
        tmp_path, 1, records.values(), fit=engine._fit(), config=config, final_pose_ids=set()
    )
    for name, path in tables.items():
        actual = _legacy_csv(path) if "predock_filter" not in saved else path
        if name == "all":
            assert digest(actual) == summary["all_csv_sha256"]
        assert digest(actual) == digest(source / "generations/0001" / path.name)


def test_only_legacy_docking_replays_use_the_unscreened_checkpoint_identity():
    saved = Config().model_dump(mode="json", exclude={"predock_filter"})
    old = _replay_config(saved)
    assert not old.predock_filter.enabled
    assert old.model_dump(mode="json") == saved
    for enabled in (False, True):
        current = Config(predock_filter={"enabled": enabled}).model_dump(mode="json")
        replayed = _replay_config(current)
        assert replayed.predock_filter.enabled is enabled
        assert replayed.model_dump(mode="json") == current


@pytest.mark.skipif(not os.getenv("LEADOPT_REPLAY_DOCKING"), reason="Needs completed GPU batches")
def test_offline_generation_and_export_match_docking_benchmark(tmp_path):
    replay(Path(os.environ["LEADOPT_REPLAY_DOCKING"]), tmp_path)
