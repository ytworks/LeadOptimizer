"""Replay the field layout of cuFEP rbfe.run.edge_result without importing cuFEP."""

import json
from copy import deepcopy

import pytest

from leadopt.adapters.results import ExpectedEdge, read_summary
from leadopt.network import Observation

EXPECTED = {("L1", "L2"): ExpectedEdge("calc-1", "pose:parent", "pose:child")}
PASSED = Observation("calc-1", "pose:parent", "pose:child", -0.8, 0.2, "protocol-1")


def edge(a="L1", b="L2"):
    water = {
        "enabled": True,
        "excess_chemical_potential_kcal_per_mol": -6.09,
        "standard_volume_nm3": 0.030345,
        "velocities_of_an_inserted_water": "turned with it",
    }
    shared = {
        "ddg": -0.8,
        "se": 0.2,
        "complex_dg": -2.0,
        "solvent_dg": -1.2,
        "not_reliable": [],
        "few_samples": [],
        "lowest_overlap": {"complex": 0.03, "solvent": 0.1},
        "lowest_overlap_used": {"complex": 0.04, "solvent": 0.1},
        "fewest_independent_samples": {"complex": 50.0, "solvent": 128.0},
    }
    repeat = {
        **deepcopy(shared),
        "repeat": 0,
        "complex_se": 0.12,
        "solvent_se": 0.16,
        "windows": {"complex": 13, "solvent": 11},
        "backend": {"complex": "cupotential", "solvent": "cupotential"},
        "water_moves": deepcopy(water),
        "dummy_bonded_terms": "separated",
    }
    return {
        **shared,
        "edge": f"{a}~{b}",
        "ligand_a": a,
        "ligand_b": b,
        "windows": {"complex": [13], "solvent": [11]},
        "backend": {"complex": ["cupotential"], "solvent": ["cupotential"]},
        "repeats": [repeat],
        "conditions": {
            "temperature_K": 298.15,
            "pressure_bar": 1.0,
            "lrc_method": "none",
            "water_moves": water,
            "dummy_bonded_terms": "separated",
        },
        "water_values_not_recorded": [],
        "water_rule_not_recorded": [],
    }


def read(tmp_path, *rows, expected=EXPECTED, require_samples=True, **other):
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"edges": rows, **other}))
    return read_summary(
        path, expected=expected, protocol="protocol-1", require_sufficient_samples=require_samples
    )


def test_only_passing_edges_use_the_preassigned_pose_ids_and_signed_ddg(tmp_path):
    expected = {
        **EXPECTED,
        ("L2", "L3"): ExpectedEdge("calc-2", "pose:child", "pose:other"),
        ("L1", "L3"): ExpectedEdge("calc-3", "pose:parent", "pose:other"),
    }
    partial = edge("L2", "L3")
    partial["repeats"] = [{"repeat": 0, "missing": ["solvent"]}]
    result = read(tmp_path, partial, edge(), expected=expected, dg={"values": {"L3": {"dg": -90}}})
    assert result.observations == (PASSED,)
    assert result.rejected == {"calc-2": ("missing:['solvent']",), "calc-3": ("missing_edge",)}


@pytest.mark.parametrize(
    "key,value",
    [
        ("ddg", None),
        ("ddg", float("nan")),
        ("ddg", False),
        ("se", float("inf")),
        ("se", 0),
        ("se", -1.0),
        ("se", "0.2"),
        ("few_samples", False),
        ("not_reliable", None),
    ],
)
def test_invalid_edge_values_are_held(tmp_path, key, value):
    row = edge()
    row[key] = value
    result = read(tmp_path, row)
    assert not result.observations
    assert any(key in reason for reason in result.rejected["calc-1"])


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"solvent_se": None}, "solvent_se"),
        ({"complex_se": 0.1}, "se_leg_mismatch"),
        ({"complex_dg": 0.0}, "ddg_leg_mismatch"),
        ({"not_reliable": ["complex"]}, "not_reliable:complex"),
        ({"lowest_overlap_used": {"complex": 0.1, "solvent": 0.01}}, "not_reliable:solvent"),
        ({"fewest_independent_samples": {"complex": 100}}, "fewest_independent_samples.solvent"),
        ({"backend": {"complex": "cupotential", "solvent": "openmm"}}, "backend.solvent"),
        ({"windows": {"complex": 12, "solvent": 11}}, "repeat_mismatch:windows.complex"),
        ({"inconsistent_legs": ["different temperatures"]}, "different temperatures"),
    ],
)
def test_repeat_must_have_two_valid_consistent_legs(tmp_path, change, reason):
    row = edge()
    row["repeats"][0].update(change)
    result = read(tmp_path, row, require_samples=False)
    assert not result.observations
    assert any(reason in item for item in result.rejected["calc-1"])


def test_few_samples_can_be_allowed_but_unreliable_overlap_cannot(tmp_path):
    row = edge()
    for record in (row, row["repeats"][0]):
        record["few_samples"] = ["complex"]
        record["fewest_independent_samples"]["complex"] = 49.9
    assert read(tmp_path, row).rejected == {"calc-1": ("few_samples:complex",)}
    assert read(tmp_path, row, require_samples=False).observations == (PASSED,)
    row["not_reliable"] = ["solvent"]
    assert not read(tmp_path, row, require_samples=False).observations


def test_incompatible_conditions_are_never_assigned_the_requested_protocol(tmp_path):
    result = read(tmp_path, edge(), inconsistent_edges=["temperature mismatch"])
    assert not result.observations
    assert "temperature mismatch" in result.rejected["calc-1"][0]


@pytest.mark.parametrize(
    "key,value",
    [
        ("temperature_K", 310),
        ("pressure_bar", 0.5),
        ("lrc_method", "analytical"),
        ("dummy_bonded_terms", "all"),
        ("water_moves", {"enabled": False}),
    ],
)
def test_single_edge_cannot_silently_replace_pinned_conditions(tmp_path, key, value):
    row = edge()
    row["conditions"][key] = value
    if key in row["repeats"][0]:
        row["repeats"][0][key] = value
    report = read(tmp_path, row)
    assert not report.observations
    assert any(key in reason for reason in report.rejected["calc-1"])


@pytest.mark.parametrize("change", ["water", "missing", "unrecorded", "dummy"])
def test_repeat_must_confirm_gcmc_and_dummy_treatment(tmp_path, change):
    row = edge()
    if change == "water":
        row["repeats"][0]["water_moves"]["standard_volume_nm3"] = 0.01
    elif change == "missing":
        del row["conditions"]
    elif change == "unrecorded":
        row["water_rule_not_recorded"] = [0]
    else:
        row["repeats"][0]["dummy_bonded_terms"] = None
    assert not read(tmp_path, row).observations


def test_edge_without_dummy_atoms_is_valid(tmp_path):
    row = edge()
    row["conditions"]["dummy_bonded_terms"] = row["repeats"][0]["dummy_bonded_terms"] = None
    assert read(tmp_path, row).observations == (PASSED,)


def test_conflicting_ligand_inventory_invalidates_even_a_successful_run(tmp_path):
    with pytest.raises(ValueError, match="ligand"):
        read(tmp_path, edge(), ligands=["L1", "L3"])


@pytest.mark.parametrize("unexpected", [edge("L2", "L1"), edge("L1", "L4"), edge()])
def test_extra_reverse_or_duplicate_edge_invalidates_summary(tmp_path, unexpected):
    with pytest.raises(ValueError, match="cuFEP edge"):
        read(tmp_path, edge(), unexpected)


def test_ambiguous_preassigned_pose_is_rejected(tmp_path):
    expected = {**EXPECTED, ("L1", "L3"): ExpectedEdge("calc-2", "wrong-pose", "pose:other")}
    with pytest.raises(ValueError, match="engine-to-pose"):
        read(tmp_path, edge(), expected=expected)


def test_duplicate_json_key_cannot_replace_a_failed_measurement(tmp_path):
    path = tmp_path / "summary.json"
    path.write_text('{"edges": [], "edges": [' + json.dumps(edge()) + "]}")
    with pytest.raises(ValueError, match="Duplicate JSON key edges"):
        read_summary(path, expected=EXPECTED, protocol="protocol-1")


def test_rejects_aggregates_covering_an_extra_repeat(tmp_path):
    row = edge()
    row["repeats"].append(dict(row["repeats"][0], repeat=1))
    assert not read(tmp_path, row).observations
