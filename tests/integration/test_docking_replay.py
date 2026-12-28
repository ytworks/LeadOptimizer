"""Offline, opt-in comparison of benchmark checkpoints and generation CSVs."""

import csv
import json
import os
import shutil
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import model_serializer
from rdkit import Chem

from leadopt.chemistry import docking_core, generate
from leadopt.chemistry.poses import fixed_core, read_seed, seed_box
from leadopt.config import Config, PredockFilter
from leadopt.generation_csv import write_generation_csv
from leadopt.generation_seeds import SeedPool
from leadopt.search import Search, _number
from leadopt.state import digest, key

# Source digest of the b9bb5ce pilot. Before 5ee2ad0, docking-only
# shortlists did not distinguish unfunded poses from other exclusions.
_EARLY_PILOT = "224c8e64d7e056cfde14655e1144d952d3f513bc8eff70c3c55f76a8146dd5e9"


def _v1_fragment_groups(rng, max_size, rules):
    """The original stream exhausted one fragment size before starting the next."""
    links = [(s, Chem.MolFromSmiles(s).GetNumAtoms()) for s in generate._LINKERS]
    caps = [(s, Chem.MolFromSmiles(s).GetNumAtoms()) for s in generate._CAPS]
    rng.shuffle(links)
    rng.shuffle(caps)

    def compatible(previous, token):
        if previous.startswith(("N", "O", "S")) or previous in generate._BRANCHED:
            return (
                token.startswith(("C", "c")) and token != "Cl" and token not in generate._BRANCHED
            )
        return previous not in ("C(=O)", "C#C") or token not in ("F", "Cl", "Br")

    def build(size, depth=3, previous=""):
        for token, cost in caps:
            if cost == size and compatible(previous, token):
                yield token
        if depth:
            for token, cost in links:
                if cost < size and compatible(previous, token):
                    for tail in build(size - cost, depth - 1, token):
                        yield token + tail

    return ((text for size in range(1, max_size + 1) for text in build(size)),)


@contextmanager
def recorded_draws(source):
    """Select the historical draw order only for verified, read-only replay."""
    versions = json.loads((source / "versions.json").read_text())
    request = json.loads((source / "inputs.json").read_text())["request"]
    if key(versions) != request["versions"]:
        raise ValueError("Changed recorded versions")
    with ExitStack() as stack:
        if "settings" in request or (source / "resolved.json").is_file():
            settings = json.loads((source / "resolved.json").read_text())
            if key(settings) != request.get("settings"):
                raise ValueError("Changed recorded settings")
            if "enumerate_new_stereocenters" not in settings.get("biohop", {}):
                # These editions neither prioritized seeds by connected-core
                # size nor removed undersized candidates before docking.
                initialize = SeedPool.__init__

                def historical_pool(pool, *args, **kwargs):
                    initialize(pool, *args, **kwargs)
                    for seed in pool.eligible:
                        seed.core_issue = ""

                stack.enter_context(patch.object(SeedPool, "__init__", historical_pool))
                stack.enter_context(patch.object(docking_core, "rejections", return_value={}))
        with _recorded_rules(versions):
            yield versions.get("source")


@contextmanager
def _recorded_rules(versions):
    if versions["rules"] == generate.RULESET_VERSION:
        yield
        return
    if versions["rules"] != "rdkit-local/1":
        raise ValueError("Unknown recorded generator rules")
    sites = generate._sites

    def v1_sites(parent, fixed):
        # Single-bond cuts in /1 could never remove even a pendant ring.
        rings = len(Chem.GetSSSR(parent))
        for site in sites(parent, fixed):
            if len(Chem.GetSSSR(site.base)) == rings:
                yield site

    with (
        patch.object(generate, "_sites", v1_sites),
        patch.object(generate, "_fragment_groups", _v1_fragment_groups),
    ):
        yield


class _Offline:
    def emit(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        pytest.fail("Replaying a complete batch must never launch an engine")


class _RecordedConfig(Config):
    # Replay a resolved file without adding the defaults of newer opt-in features
    # to the hashed request. The real CLI still requires an exact source match.
    predock_filter: PredockFilter = PredockFilter(enabled=False)

    @model_serializer(mode="wrap")
    def preserve_recorded_sections(self, serialize):
        result = serialize(self)
        for name in ("predock_filter", "biohop", "boltz2"):
            if name not in self.model_fields_set:
                result.pop(name, None)
        for section in ("generation", "biohop", "search", "rbfe", "budget", "resources"):
            if section in result:
                fields = getattr(self, section).model_fields_set
                result[section] = {k: v for k, v in result[section].items() if k in fields}
        return result


def _replay_config(saved):
    return _RecordedConfig.model_validate(saved)


def _legacy_csv(path, source_hash, *, before_screening=True):
    """Write a temporary CSV using the historical columns and reason labels."""
    projected = path.with_suffix(".legacy.csv")
    with path.open(newline="") as stream, projected.open("w", newline="") as output:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames.copy()
        if before_screening:
            fields.remove("predock_filtered")
            fields.remove("filter_reasons")
        for field in ("direct_mapping_reason", "mapping_rescued", "fep_role"):
            if field in fields:
                fields.remove(field)
        writer = csv.DictWriter(
            output, fieldnames=fields, lineterminator="\n", extrasaction="ignore"
        )
        writer.writeheader()
        for row in reader:
            if before_screening:
                assert row["predock_filtered"] == "0" and row["filter_reasons"] == ""
            assert not row.get("direct_mapping_reason") and row.get("mapping_rescued", "0") == "0"
            assert not row.get("fep_role")
            if source_hash == _EARLY_PILOT and row["fep_reason"] == "shortlisted_not_run":
                row["fep_reason"] = "not_shortlisted"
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
    with recorded_draws(source) as source_hash:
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
        actual = path
        if "enumerate_new_stereocenters" not in saved.get("biohop", {}):
            actual = _legacy_csv(path, source_hash, before_screening="predock_filter" not in saved)
        if name == "all":
            assert digest(actual) == summary["all_csv_sha256"]
        assert digest(actual) == digest(source / "generations/0001" / path.name)


@pytest.mark.parametrize("screening", [True, False])
def test_recordings_before_biohop_preserve_exact_settings_hash(screening):
    omitted = {"biohop"} if screening else {"biohop", "predock_filter"}
    saved = Config().model_dump(mode="json", exclude=omitted)
    config = _replay_config(saved)
    assert not config.biohop.enabled and config.predock_filter.enabled is screening
    assert key(config.model_dump(mode="json")) == key(saved)


def test_recordings_before_boltz2_preserve_exact_settings_hash():
    saved = Config().model_dump(mode="json")
    del saved["boltz2"], saved["resources"]["boltz2_gpu_limit"]
    cfg = _replay_config(saved)
    assert not cfg.boltz2.enabled
    assert key(cfg.model_dump(mode="json")) == key(saved)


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


@pytest.mark.parametrize(
    ("source_hash", "expected"),
    [
        ("224c8e64d7e056cfde14655e1144d952d3f513bc8eff70c3c55f76a8146dd5e9", "not_shortlisted"),
        ("8605c55085c5be041c2678c90c7f826fce65d8e29fbbab48a62fdf32c3291efe", "shortlisted_not_run"),
    ],
)
def test_legacy_pilot_uses_its_original_unfunded_reason(tmp_path, source_hash, expected):
    path = tmp_path / "all.csv"
    data = (
        "proposal_id,predock_filtered,filter_reasons,fep_reason,direct_mapping_reason,mapping_rescued,fep_role\n"
        "A,0,,shortlisted_not_run,,0,\n"
        "B,0,,invalid_control,,0,\n"
    )
    path.write_text(data)
    projected = _legacy_csv(path, source_hash)
    assert (
        projected.read_bytes()
        == f"proposal_id,fep_reason\nA,{expected}\nB,invalid_control\n".encode()
    )
    assert path.read_text() == data


def test_original_tyk2_draw_order_is_scoped_to_recorded_rules(tmp_path):
    # Digest of the ordered SMILES from TYK2 two01/generations/0001/all.csv.
    expected = "73dc1ac383156dc9b14d1613209c8fdfce5e8d696bcbb91bc5d7063400aa72ae"
    sdf = Path(__file__).parents[1] / "fixtures/tyk2/ligands.sdf"
    seed = Chem.SDMolSupplier(str(sdf), removeHs=False)[0]
    cfg = Config(predock_filter={"enabled": False})

    def draw():
        proposals = generate.generate(
            seed,
            config=cfg,
            fixed=(),
            seed=_number(42, 1, "seed", False),
            seen={generate.canonical(seed)},
            limit=12,
            max_attempts=512,
        )
        return key([item.smiles for item in proposals])

    def record(rules):
        versions = {"rules": rules}
        (tmp_path / "versions.json").write_text(json.dumps(versions))
        (tmp_path / "inputs.json").write_text(json.dumps({"request": {"versions": key(versions)}}))

    current = draw()
    record("rdkit-local/1")
    with recorded_draws(tmp_path):
        assert draw() == expected
    assert draw() == current != expected
    record("unknown")
    with pytest.raises(ValueError, match="Unknown"), recorded_draws(tmp_path):
        pytest.fail("Unrecognized generation settings")
    (tmp_path / "versions.json").write_text('{"rules": "rdkit-local/1"}')
    with pytest.raises(ValueError, match="Changed"), recorded_draws(tmp_path):
        pytest.fail("Unverified generation settings")


@pytest.mark.skipif(not os.getenv("LEADOPT_REPLAY_DOCKING"), reason="Needs completed GPU batches")
def test_offline_generation_and_export_match_docking_benchmark(tmp_path):
    replay(Path(os.environ["LEADOPT_REPLAY_DOCKING"]), tmp_path)
