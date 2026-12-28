"""The example, generated schema, and strict YAML parser describe the same settings."""

import json
from pathlib import Path

import pytest
import yaml
from rdkit import Chem

from leadopt.chemistry.properties import calculate_properties
from leadopt.config import Config, load_config

EXAMPLE = Path(__file__).parents[2] / "examples" / "leadopt.example.yaml"


def test_example_lists_every_setting_and_enables_multi_gpu_boltz2():
    config = load_config(EXAMPLE)
    assert config == Config(boltz2={"enabled": True}, resources={"boltz2_gpu_limit": 8})
    assert yaml.safe_load(EXAMPLE.read_text(encoding="utf-8")) == config.model_dump()
    schema = json.loads(json.dumps(Config.model_json_schema(), allow_nan=False))
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == set(config.model_dump())
    assert set(schema["properties"]["properties"]["propertyNames"]["enum"]) == set(
        calculate_properties(Chem.MolFromSmiles("CC"))
    )


def parse(tmp_path, text):
    path = tmp_path / "constraints.yaml"
    path.write_text(text, encoding="utf-8")
    return load_config(path)


def test_biohop_is_opt_in_and_keeps_the_parent_and_generation_limits():
    ordinary = load_config(EXAMPLE.with_name("leadopt.smoke.yaml"))
    assert not ordinary.biohop.enabled
    enabled = load_config(EXAMPLE.with_name("leadopt.biohop.yaml"))
    assert enabled == Config(
        biohop={"enabled": True}, boltz2={"enabled": True}, resources={"boltz2_gpu_limit": 8}
    )
    assert not enabled.biohop.enumerate_new_stereocenters
    assert enabled.biohop.max_seeds_per_parent is None
    small = load_config(EXAMPLE.with_name("leadopt.biohop.smoke.yaml"))
    assert small.biohop.enabled and small.biohop.max_seeds_per_parent == 2
    assert small.biohop.template_fraction == 0.5
    assert small.search.max_generations == small.budget.max_rbfe_edges_total == 1
    assert small.generation.proposals_per_generation == small.generation.proposals_per_parent == 24
    assert small.docking.max_candidates_per_parent == 24
    assert small.resources.gpu_count == 8


@pytest.mark.parametrize("text", ["seed: 1", "schema_version: 1", "schema_version: 2"])
def test_existing_yaml_keeps_the_original_docking_shortlist(tmp_path, text):
    cfg = parse(tmp_path, text + "\ndocking: {shortlist_per_parent: 36}")
    assert not cfg.boltz2.enabled and cfg.resources.boltz2_gpu_limit == 1
    assert cfg.docking.shortlist_per_parent == 36


def test_boltz2_accepts_equal_pool_and_shortlist_sizes(tmp_path):
    cfg = parse(
        tmp_path,
        "schema_version: 2\nboltz2: {enabled: true}\ndocking: {shortlist_per_parent: 24}",
    )
    assert cfg.boltz2.candidates_per_parent == cfg.docking.shortlist_per_parent == 24
    assert cfg.boltz2.msa_database_dir == "/data/colabfold"


@pytest.mark.parametrize(("fraction", "conformers"), [(0, 1), (1, 64)])
def test_biohop_accepts_boundary_values(tmp_path, fraction, conformers):
    cfg = parse(
        tmp_path,
        f"biohop: {{template_fraction: {fraction}, num_conformers: {conformers}}}",
    )
    assert cfg.biohop.template_fraction == fraction and cfg.biohop.num_conformers == conformers


def test_explicit_property_mapping_does_not_restore_omitted_rows(tmp_path):
    config = parse(
        tmp_path,
        "properties:\n  mw: {final: [null, 450], target: [250, 400], scale: 50, weight: 1}",
    )
    assert list(config.properties) == ["mw"]
    assert config.properties["mw"].final == [None, 450]
    assert parse(tmp_path, "properties: {}").properties == {}


def test_off_is_a_string_and_scientific_notation_is_numeric(tmp_path):
    config = parse(
        tmp_path,
        "mapping: {intermediates: off}\nstructural_filters: {pains: off}\nbudget: {max_wall_hours: 1e-1}",
    )
    assert config.mapping.intermediates == config.structural_filters.pains == "off"
    assert config.budget.max_wall_hours == 0.1


@pytest.mark.parametrize(
    "text",
    [
        "seed: 0\nseed: 1",
        "generation: {provider: hybrid, provider: rdkit_local}",
        "seed: 1\n---\nseed: 2",
        "unsupported: 2",
        "search: {generations: 2}",
        "schema_version: 3",
        "schema_version: 2\nsearch: {recommended_count: 0}",
        "schema_version: 2\nrbfe: {endpoints_per_parent: true}",
        "schema_version: 2\nrbfe: {initial_edges: 0}",
        "schema_version: 2\nrbfe: {edges_per_parent: 0}",
        "schema_version: 2\nbudget: {max_rbfe_edges_total: 0}",
        "schema_version: 1\nbudget: {max_rbfe_edges_total: auto}",
        "schema_version: true",
        "seed: 0.0",
        "seed: '42'",
        "seed: !!int 012",
        "rbfe: {require_sufficient_samples: !!bool yes}",
        "seed: -1",
        "seed: 2147483648",
        "search: {parents_per_generation: 0}",
        "search: {max_resamples_without_promotion: 2}",
        "search: {target_vs_seed_kcal_mol: 0.1}",
        "generation: {provider: rdkit}",
        "generation: {max_attempts_per_parent: 511}",
        "generation: {edit_sites_per_proposal: 2}",
        "generation: {local_scaffold_hop_fraction: 1.1}",
        "generation: {fixed_core_smarts: CC, fixed_seed_heavy_atom_indices: [1, 2]}",
        "generation: {fixed_seed_heavy_atom_indices: [0, 0]}",
        "generation: {fixed_seed_heavy_atom_indices: [-1]}",
        "generation: {fixed_core_smarts: C.C}",
        "structural_filters: {forbidden_smarts: ['C[']}",
        "structural_filters: {required_final_smarts: ['']}",
        "docking: {engine: vina}",
        "docking: {shortlist_per_parent: 0}",
        "docking: {max_candidates_per_parent: 0}",
        "boltz2: {enabled: true}",
        "schema_version: 1\nboltz2: {enabled: true}",
        "schema_version: 2\nboltz2: {enabled: true, candidates_per_parent: 11}",
        "schema_version: 2\nboltz2: {candidates_per_parent: 0}",
        "schema_version: 2\nboltz2: {enabled: 1}",
        "schema_version: 2\nboltz2: {msa_database_dir: relative}",
        "schema_version: 2\nresources: {boltz2_gpu_limit: 0}",
        "schema_version: 2\nresources: {boltz2_gpu_limit: 9}",
        "generation: {proposals_per_generation: 0}",
        "generation: {resample_proposals_per_parent: 0}",
        "biohop: {enabled: 1}",
        "biohop: {extended: 'true'}",
        "biohop: {reverse: yes}",
        "biohop: {enumerate_new_stereocenters: 1}",
        "biohop: {template_fraction: -0.01}",
        "biohop: {template_fraction: 1.01}",
        "biohop: {max_seeds_per_parent: 0}",
        "biohop: {max_seeds_per_parent: 1.5}",
        "biohop: {num_conformers: 0}",
        "biohop: {num_conformers: 65}",
        "biohop: {enabled: true, enabled: false}",
        "biohop: {unknown: true}",
        "mapping: {max_intermediates_per_path: 3}",
        "mapping: {min_improvement: 0}",
        "mapping: {hard_quality: .nan}",
        "rbfe: {require_reliable: false}",
        "rbfe: {require_reliable: 1}",
        "rbfe: {require_sufficient_samples: on}",
        "rbfe: {uncertainty_multiplier: -0.1}",
        "rbfe: {reserved_repair_edges_per_generation: 9}",
        "budget: {max_gpu_hours: .inf}",
        "budget: {max_wall_hours: 1e999}",
        "resources: {gpu_count: 4}",
        "resources: {cpu_workers: 1025}",
        "resources: {generation_gpu_limit: 0}\ngeneration: {provider: hybrid}",
    ],
)
def test_invalid_yaml_and_settings_are_rejected(tmp_path, text):
    with pytest.raises(ValueError):
        parse(tmp_path, text)


@pytest.mark.parametrize(
    "name, overrides",
    [
        ("unknown", {}),
        ("clogp", {"final": [0]}),
        ("clogp", {"final": [3, 0]}),
        ("clogp", {"target": [3, 1]}),
        ("mw", {"final": [-1, 4]}),
        ("mw", {"target": [None, 1]}),
        ("mw", {"target": [0, 3]}),
        ("mw", {"scale": 0}),
        ("mw", {"weight": -1}),
        ("mw", {"weight": float("inf")}),
        ("mw", {"target": [float("nan"), 1]}),
        ("mw", {"enabled": True}),
        ("qed", {"final": [0, 1.1]}),
        ("fraction_csp3", {"target": [-0.1, 1]}),
        ("formal_charge", {"final": [0.0, 1]}),
        ("hbd", {"target": [0, 0.5]}),
    ],
)
def test_invalid_property_rules_are_rejected(name, overrides):
    rule = {"final": [0, 2], "target": [0, 1], "scale": 1, "weight": 1}
    with pytest.raises(ValueError):
        Config.model_validate({"properties": {name: rule | overrides}})


def test_documented_settings_and_bounds_are_generated_from_schema():
    import runpy

    spec = runpy.run_path(str(EXAMPLE.parents[1] / "scripts/config_reference.py"))
    assert spec["DOCUMENT"].read_text().endswith(spec["tables"]())


def test_version_two_defaults_and_larger_parent_pool(tmp_path):
    cfg = parse(tmp_path, "schema_version: 2")
    assert cfg.search.parents_per_generation == cfg.search.recommended_count == 10
    assert cfg.search.max_children_per_lineage == 2
    assert cfg.rbfe.max_new_endpoints_per_generation == "auto"
    larger = parse(
        tmp_path,
        "schema_version: 2\nsearch: {parents_per_generation: 30, "
        "max_children_per_lineage: 5, recommended_count: 4}",
    )
    assert larger.search.parents_per_generation == 30
    assert larger.search.max_children_per_lineage == 5
    assert larger.search.recommended_count == 4


@pytest.mark.parametrize(
    "prefix,default", [("", 2), ("schema_version: 1\n", 2), ("schema_version: 2\n", 6)]
)
def test_stopping_window_depends_on_yaml_version_only_when_omitted(tmp_path, prefix, default):
    for settings, expected in (
        ("seed: 1", default),
        ("search: {parents_per_generation: 4}", default),
        ("search: {stop_after_stale_generations: 2}", 2),
        ("search: {stop_after_stale_generations: 6}", 6),
    ):
        cfg = parse(tmp_path, prefix + settings)
        assert cfg.search.stop_after_stale_generations == expected
        assert Config.model_validate_json(cfg.model_dump_json()) == cfg


@pytest.mark.parametrize("prefix", ["", "schema_version: 1\n"])
def test_legacy_settings_reject_changes_to_v2_recommendations(tmp_path, prefix):
    with pytest.raises(ValueError, match="recommended_count.*schema_version"):
        parse(tmp_path, prefix + "search: {recommended_count: 5}")
    original = parse(tmp_path, prefix + "seed: 1")
    explicit = parse(tmp_path, prefix + "seed: 1\nsearch: {recommended_count: 10}")
    assert original == explicit
    assert Config.model_validate_json(explicit.model_dump_json()) == original
    current = parse(tmp_path, "schema_version: 2\nsearch: {recommended_count: 5}")
    assert current.search.recommended_count == 5
