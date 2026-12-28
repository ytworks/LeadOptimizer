"""CPU-only contracts for real mapping and the guarded native launch boundary."""

import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from fastmapper.fep import prepare
from rdkit import Chem
from rdkit.Chem import AllChem
from test_preparation import FakeAdapter
from test_results import edge

from leadopt.adapters import native
from leadopt.config import Config
from leadopt.search import Parent, Search


def posed(smiles):
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    conf = mol.GetConformer()
    conf.Set3D(True)
    for i, (x, y, _) in enumerate(conf.GetPositions()):
        conf.SetAtomPosition(i, (x, y, 0.1))
    return mol


def resolved_config(folder, gpus):
    """Write the subset of cuFEP's resolved configuration used in the protocol audit."""
    data = json.loads((folder / "leadopt-strict.yaml").read_text())
    for name in ("protein", "ligands"):
        data["system"][name] = str(folder / data["system"][name])
    data.update(
        resources={"gpus": list(range(gpus))},
        sampling={
            "equilibration_ns": 1.0,
            "production_ns": 5.0,
            "repeats": 1,
            "rest2": {"scale": 1.5},
            "gcmc": {"enabled": True},
            "terminal_flip": {"enabled": True},
            "gamd": {"enabled": False},
        },
        lambda_schedule={"mode": "adaptive", "adaptive": {"initial_windows": 12, "legs": "each"}},
        analysis={"estimator": "mbar", "lrc": "none"},
        alchemy={"dummy_bonded_terms": "separated"},
    )
    path = folder / "runs/0001/resolved_config.yaml"
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def inputs(tmp_path):
    receptor = tmp_path / "pocket.pdb"
    receptor.write_text(
        "ATOM      1  CA  ALA A   1       1.000   2.000   7.000  1.00  0.00           C  \nEND\n"
    )
    return {
        "work": tmp_path / "wave",
        "parent_id": "P",
        "parent": posed("Fc1ccc(F)cc1"),
        "candidates": {"C": posed("Clc1ccc(Cl)cc1")},
        "receptor": receptor,
        "max_edges": 1,
        "intermediate_pose": lambda *args: pytest.fail("unexpected docking"),
        "config": Config(mapping={"hard_quality": 1.0, "min_improvement": 0.01}),
    }


def test_real_intermediate_is_redocked_and_retained_as_helper_on_resume(inputs):
    called = []

    def dock(name, mol):
        called.append(name)
        smiles = Chem.MolToSmiles(mol)
        return posed(smiles) if smiles == "Fc1ccc(Cl)cc1" else None

    job = native.plan(**dict(inputs, max_edges=2, intermediate_pose=dock))
    parent, helper, child = job.paths["C"]
    assert helper in called
    assert (parent, child) == ("P", "C")
    assert job.endpoints == ("C",)
    assert set(job.edges) == {("P", helper), ("C", helper)}
    assert len(job.calculations) == 2
    manifest = json.loads((job.work / "map/common/manifest.json").read_text())
    assert [v["id"] for v in manifest["ligands"].values() if v["intermediate"]] == [helper]
    assert manifest["alternatives"] == []
    assert manifest["budget"] == 2
    replay = native.plan(**dict(inputs, max_edges=0))
    assert replay.calculations == job.calculations
    assert replay.paths == job.paths
    for name, mol in job.poses.items():
        np.testing.assert_array_equal(
            mol.GetConformer().GetPositions(), replay.poses[name].GetConformer().GetPositions()
        )


def test_direct_limit_and_changed_pose_on_resume(inputs):
    inputs["candidates"]["D"] = posed("Brc1ccc(Br)cc1")
    job = native.plan(**inputs)
    assert job.edges == (("P", "C"),)
    assert job.rejected == {"D": "allocation_limit"}
    inputs["candidates"]["C"].GetConformer().SetAtomPosition(0, (8, 8, 8))
    with pytest.raises(ValueError, match="inputs changed"):
        native.plan(**inputs)


def test_helper_identity_is_independent_of_output_directory(inputs):
    def dock(_name, mol):
        return posed(Chem.MolToSmiles(mol))

    args = dict(inputs, max_edges=2, intermediate_pose=dock)
    first = native.plan(**args)
    second = native.plan(**dict(args, work=inputs["work"].parent / "other"))
    assert len(first.paths["C"]) == 3
    assert first.paths == second.paths


def test_helper_docking_is_shared_when_the_candidate_list_changes(inputs, monkeypatch):
    from leadopt.adapters import docking

    root = inputs["work"].parent
    parent = Parent("P", inputs["parent"], (), "P")
    runner = SimpleNamespace(emit=lambda *a, **k: None)
    search = Search(root, inputs["config"], runner, parent.mol, (), None, inputs["receptor"], "v")
    bridge = "Fc1ccc(Cl)cc1"
    monkeypatch.setattr(native.intermediates, "suggest", lambda *args: {bridge: None})
    launches = []

    def run(work, *, parent_id, candidates, **kwargs):
        (name,) = candidates
        launches.append(name)
        return {
            k: SimpleNamespace(
                raw_docking=(),
                pose=SimpleNamespace(
                    score=-7.0,
                    mol=m,
                    source_path=work,
                    record_index=0,
                    pose_number=0,
                    dump_path=work,
                ),
            )
            for k, m in [(name, posed(bridge)), (parent_id, parent.mol)]
        }

    monkeypatch.setattr(docking, "dock_batch", run)
    inputs.update(
        max_edges=2, intermediate_pose=lambda name, mol: search._bridge(parent, name, mol)
    )
    initial = native.plan(**inputs)
    inputs["candidates"]["D"] = posed("Brc1ccc(Br)cc1")
    again = native.plan(**dict(inputs, work=root / "later"))
    assert initial.paths["C"] == again.paths["C"]
    assert launches == [initial.paths["C"][1]]
    assert search.budget.counts().started == 2


@pytest.mark.parametrize("direct,link", [(0.35, 0.45), (0.40, 0.5)])
def test_auto_uses_an_adequate_paid_anchor_before_docking_a_new_helper(
    inputs, monkeypatch, direct, link
):
    def assess(mols, pairs, pocket, cfg):
        scores = {("P", "A"): 0.8, ("P", "C"): direct, ("A", "C"): link}
        return (
            {
                pair: {"quality": scores[tuple(mols[i].GetProp("_Name") for i in pair)]}
                for pair in pairs
            },
            {},
            {},
        )

    monkeypatch.setattr(native, "assess_pairs", assess)
    monkeypatch.setattr(native.intermediates, "suggest", lambda *args: {"Brc1ccc(Br)cc1": None})
    inputs.update(
        candidates={"A": posed("Fc1ccc(Cl)cc1"), **inputs["candidates"]},
        max_edges=3,
        config=Config(),
    )
    job = native.plan(**inputs)
    assert job.paths == {"A": ("P", "A"), "C": ("P", "A", "C")}
    assert len(job.edges) == 2


def test_helper_rejections_never_substitute_an_arbitrary_docked_molecule(inputs):
    inputs.update(max_edges=2, intermediate_pose=lambda *_: posed("C1CCCCC1"))
    job = native.plan(**inputs)
    assert job.paths == {"C": ("P", "C")}
    assert len(job.calculations) == 1


@pytest.mark.parametrize("blocked,expected_calls", [("C[C@H](F)Cl", 0), ("C[C@@H](F)Cl", 1)])
def test_forbidden_smarts_respects_helper_stereo(inputs, monkeypatch, blocked, expected_calls):
    proposed = "C[C@H](F)Cl"
    monkeypatch.setattr(native.intermediates, "suggest", lambda *_: {proposed: None})
    called = []
    config = Config(
        mapping={"hard_quality": 1.0},
        structural_filters={"forbidden_smarts": [blocked]},
    )
    inputs.update(max_edges=2, config=config, intermediate_pose=lambda name, _: called.append(name))
    native.plan(**inputs)
    assert len(called) == expected_calls


def test_existing_endpoint_supplies_one_shared_route_before_helper_docking(inputs):
    a = posed("Fc1ccc(Cl)cc1")
    c = inputs["candidates"]["C"]
    for mol, offset in ((a, 0.9), (c, 1.8)):
        conf = mol.GetConformer()
        conf.SetPositions(conf.GetPositions() + [offset, 0, 0])
    inputs.update(
        candidates={"A": a, "C": c}, max_edges=2, config=Config(mapping={"intermediates": "bridge"})
    )
    job = native.plan(**inputs)
    assert job.paths == {"A": ("P", "A"), "C": ("P", "A", "C")}
    assert len(job.calculations) == 2


@pytest.fixture
def surviving_route(inputs):
    inputs["candidates"]["I"] = posed("Fc1ccc(Cl)cc1")
    return dict(
        inputs,
        config=Config(mapping={"intermediates": "off"}),
        excluded={("P", "C")},
        helper_only=frozenset({"I"}),
        max_edges=2,
        max_endpoints=2,
    )


def test_recovery_reuses_shortlisted_bridge_without_promoting_paid_prefix(surviving_route):
    job = native.plan(**surviving_route)
    assert job.paths == {"C": ("P", "I", "C")}
    assert job.endpoints == ("C",)
    assert job.rejected == {"I": "intermediate_only"}
    assert len(job.calculations) == 2


def test_unaffordable_recovery_never_substitutes_bridge_as_endpoint(surviving_route):
    assert native.plan(**dict(surviving_route, max_edges=1, max_endpoints=1)) is None


def test_recovery_requires_a_pose_for_each_shortlisted_bridge(surviving_route):
    del surviving_route["candidates"]["I"]
    with pytest.raises(ValueError, match="Missing pose"):
        native.plan(**surviving_route)


def test_recovery_resume_checks_bridge_role_even_when_poses_match(surviving_route):
    job = native.plan(**surviving_route)
    assert native.plan(**surviving_route).calculations == job.calculations
    with pytest.raises(ValueError, match="inputs changed"):
        native.plan(**dict(surviving_route, helper_only=frozenset()))


def test_disconnected_endpoints_need_budget_for_the_whole_bridge(inputs):
    target = inputs["candidates"]["C"].GetConformer()
    target.SetPositions(target.GetPositions() + [1.8, 0, 0])
    inputs.update(config=Config(mapping={"intermediates": "bridge"}))
    assert native.plan(**inputs) is None

    def intermediate(_name, molecule):
        if Chem.MolToSmiles(molecule) != "Fc1ccc(Cl)cc1":
            return None
        mol = posed("Fc1ccc(Cl)cc1")
        conf = mol.GetConformer()
        conf.SetPositions(conf.GetPositions() + [0.9, 0, 0])
        return mol

    inputs.update(
        work=inputs["work"].parent / "second", max_edges=2, intermediate_pose=intermediate
    )
    job = native.plan(**inputs)
    assert job.endpoints == ("C",)
    assert len(job.paths["C"]) == 3
    assert len(job.edges) == 2


def test_preflight_error_never_reserves_edges(inputs):
    job = native.plan(**inputs)

    def fail(argv, *, cwd, stage, gpus):
        assert stage == "prepare"
        raise subprocess.CalledProcessError(3, argv)

    with pytest.raises(native.PreparationError, match="failed"):
        native.execute(
            job,
            config=inputs["config"],
            protocol="v1",
            run=fail,
            reserve=lambda *_: pytest.fail("unprepared reservation"),
        )


def test_guarded_production_resumes_analysis_without_repeating_md(inputs, monkeypatch):
    job = native.plan(**inputs)
    calls = []
    folder = job.work / "map/cufep"
    summary = folder / "runs/0001/summary.json"

    def verify(path, expected):
        assert list(expected) == [("L00001", "L00002")]
        cfg = json.loads((folder / "component-0001.yaml").read_text())
        assert "fallback" not in cfg["backend"]
        cfg["backend"]["fallback"] = "none"
        assert json.loads(path.read_text()) == cfg

    monkeypatch.setattr(native, "_verify_native", verify)

    def run(argv, *, cwd, stage, gpus):
        calls.append(stage)
        if stage == "prepare":
            assert gpus == 8 and cwd == job.work
            assert argv == [
                "fastmapper-fep",
                "prepare",
                "--input",
                str(job.work / "map"),
                "--engine",
                "cufep",
                "--platform",
                "cuda",
                "--preflight",
                "all",
                "--smoke-test",
                "representative",
            ]
            prepare(job.work / "map", "cufep", adapter_class=FakeAdapter, smoke=True)
        elif stage == "rbfe":
            assert gpus == 8 and cwd == folder
            assert calls[-2] == "reserve"
            assert argv == [
                "cufep",
                "rbfe",
                "run",
                "leadopt-strict.yaml",
                "--gpus",
                "0,1,2,3,4,5,6,7",
            ]
            resolved_config(folder, gpus)
            summary.write_text(json.dumps({"edges": [edge("L00001", "L00002")]}))
        else:
            assert stage == "analyze" and gpus == 0 and cwd == folder
            assert argv == ["./analyze.sh"]
            if calls.count("analyze") == 1:
                raise subprocess.CalledProcessError(1, argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    def reserve(planned):
        assert planned.calculations == job.calculations
        calls.append("reserve")

    kwargs = {"config": inputs["config"], "protocol": "v1", "run": run, "reserve": reserve}
    with pytest.raises(subprocess.CalledProcessError):
        native.execute(job, **kwargs)
    result = native.execute(native.plan(**inputs), **kwargs)
    (observation,) = result.observations
    assert (observation.a, observation.b, observation.ddg) == ("P", "C", -0.8)
    assert observation.calculation_id in job.calculations
    assert native.execute(job, **kwargs) == result
    assert calls == ["prepare", "reserve", "rbfe", "analyze", "analyze"]
    with pytest.raises(ValueError, match="protocol"):
        native.execute(job, **dict(kwargs, protocol="different"))
    summary.write_text("{}")
    with pytest.raises(ValueError, match="summary changed"):
        native.execute(job, **kwargs)


def test_changed_validated_input_is_rejected_before_reservation(inputs):
    job = native.plan(**inputs)
    root = job.work / "map"
    prepare(root, "cufep", adapter_class=FakeAdapter, smoke=True)
    (root / "cufep/protein.pdb").write_text("changed")
    with pytest.raises(native.PreparationError, match="changed"):
        native.execute(
            job,
            config=inputs["config"],
            protocol="v1",
            run=lambda *args, **kwargs: pytest.fail("unverified launch"),
            reserve=lambda *_: pytest.fail("unverified reservation"),
        )


@pytest.mark.parametrize("status", [0, 1])
def test_readback_runs_in_isolated_cufep_environment(tmp_path, monkeypatch, status):
    config = tmp_path / "leadopt-strict.yaml"
    expected = {
        ("L00001", "L00003"): native.ExpectedEdge("first", "parent", "helper"),
        ("L00002", "L00003"): native.ExpectedEdge("second", "child", "helper"),
    }

    def verify_invocation(argv, *, cwd, env, input, text, capture_output, check):
        assert argv[:2] == ["cufep-python", "-I"]
        assert argv[2].endswith("/_native_check.py")
        assert argv[3] == str(config)
        assert cwd == tmp_path
        assert env["RDK_USE_LEGACY_STEREO_PERCEPTION"] == "1"
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        assert json.loads(input) == [["L00001", "L00003"], ["L00002", "L00003"]]
        assert text and capture_output and not check
        return subprocess.CompletedProcess(argv, status, "", "native fingerprint mismatch")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1234")
    monkeypatch.setattr(subprocess, "run", verify_invocation)
    if status:
        with pytest.raises(ValueError, match="native fingerprint mismatch"):
            native._verify_native(config, expected)
    else:
        native._verify_native(config, expected)


@pytest.fixture
def partial_run(inputs, monkeypatch):
    inputs["candidates"]["D"] = posed("Brc1ccc(Br)cc1")
    inputs.update(max_edges=2, config=Config(mapping={"intermediates": "off"}))
    job = native.plan(**inputs)
    assert job.edges == (("P", "C"), ("P", "D"))
    root = job.work / "map"
    prepare(root, "cufep", adapter_class=FakeAdapter, smoke=True)
    monkeypatch.setattr(native, "_verify_native", lambda *_: None)
    data = {
        "ligands": ["L00001", "L00002", "L00003"],
        "edges": [
            edge("L00001", "L00002"),
            {
                "edge": "L00001~L00003",
                "ligand_a": "L00001",
                "ligand_b": "L00003",
                "repeats": [{"repeat": 0, "missing": ["solvent"]}],
            },
        ],
        "failed_in_this_run": ["L00001~L00003/r0/solvent: worker stopped"],
    }
    return job, inputs["config"], data


def test_partial_network_is_replayed_without_replacing_its_successful_sibling(partial_run):
    job, config, data = partial_run
    summary = job.work / "map/cufep/runs/0001/summary.json"
    charged = []
    calls = []

    def run(argv, *, stage, **_):
        calls.append(stage)
        if stage == "rbfe":
            resolved_config(job.work / "map/cufep", 8)
            pending = summary.with_suffix(".tmp")
            pending.write_text(json.dumps(data))
            pending.replace(summary)
            if data["failed_in_this_run"]:
                raise subprocess.CalledProcessError(1, argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    def reserve(active):
        charged.extend(active.calculations)

    kwargs = {"config": config, "protocol": "v1", "run": run, "reserve": reserve}
    report = native.execute(job, **kwargs)
    assert report.execution_error and "worker stopped" in report.execution_error
    (good,) = report.observations
    assert (good.a, good.b) == ("P", "C")
    failed = next(k for k, pair in job.calculations.items() if pair == ("P", "D"))
    assert "solvent" in " ".join(report.rejected[failed])
    assert not (job.work / "production.json").exists()
    assert not (job.work / "analysis.json").exists()
    assert native.execute(job, **kwargs) == report
    assert len(charged) == 2
    assert calls == ["rbfe"]
    data["edges"][1] = edge("L00001", "L00003")
    data["failed_in_this_run"] = []
    summary.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="partial"):
        native.execute(job, **kwargs)
    assert calls == ["rbfe"]


@pytest.mark.parametrize("exit_code", [0, 1])
def test_fatal_exit_requires_fresh_summary_on_retry(partial_run, exit_code):
    job, config, data = partial_run
    summary = job.work / "map/cufep/runs/0001/summary.json"

    def run(argv, *, stage, **_):
        if stage == "rbfe" and not summary.exists():
            resolved_config(job.work / "map/cufep", 8)
            summary.write_text(json.dumps(data))
            raise subprocess.CalledProcessError(2, argv)
        if exit_code:
            raise subprocess.CalledProcessError(exit_code, argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    kwargs = {"config": config, "protocol": "v1", "run": run, "reserve": lambda _: None}
    with pytest.raises(subprocess.CalledProcessError):
        native.execute(job, **kwargs)
    with pytest.raises(subprocess.CalledProcessError if exit_code else ValueError):
        native.execute(job, **kwargs)
    assert not (job.work / "production.json").exists()
    assert not (job.work / "partial.json").exists()


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("sampling", "production_ns", 0.1),
        ("sampling", "rest2", {"scale": 1.0}),
        ("sampling", "gcmc", {"enabled": False}),
        ("sampling", "terminal_flip", {"enabled": False}),
        ("sampling", "gamd", {"enabled": True}),
        ("lambda_schedule", "mode", "fixed"),
        ("mapping", "allow_partial_fused_rings", True),
        ("resources", "gpus", [0]),
        ("backend", "fallback", "openmm"),
        ("network", "edges", [["L00001", "L00003"]]),
        ("forcefield", "water", "other"),
        ("system", "protein", "other.pdb"),
    ],
)
def test_resolved_protocol_must_match_before_accepting_results(partial_run, section, key, value):
    job, config, data = partial_run
    data["edges"][1] = edge("L00001", "L00003")
    data["failed_in_this_run"] = []

    def run(argv, *, cwd, stage, gpus):
        if stage == "rbfe":
            path = resolved_config(cwd, gpus)
            changed = json.loads(path.read_text())
            changed[section][key] = value
            path.write_text(json.dumps(changed))
            (cwd / "runs/0001/summary.json").write_text(json.dumps(data))

    with pytest.raises(ValueError, match=section):
        native.execute(job, config=config, protocol="v1", run=run, reserve=lambda _: None)
    assert not (job.work / "analysis.json").exists()


@pytest.mark.parametrize(
    "invalid",
    ["empty", "wrong_leg", "unplanned", "stale_value", "ligands", "missing_edge", "exit2"],
)
def test_rejects_inconsistent_or_non_leg_failure_summary(partial_run, invalid):
    job, config, data = partial_run
    if invalid == "empty":
        data["failed_in_this_run"] = []
    elif invalid == "wrong_leg":
        data["failed_in_this_run"] = ["L00001~L00003/r0/complex: error"]
    elif invalid == "unplanned":
        data["failed_in_this_run"] = ["L00002~L00003/r0/solvent: error"]
    elif invalid == "stale_value":
        data["edges"][1] = edge("L00001", "L00003")
    elif invalid == "ligands":
        data["ligands"].append("L00004")
    elif invalid == "missing_edge":
        data["edges"].pop(0)

    def run(argv, *, stage, cwd, **_):
        assert stage == "rbfe"
        resolved_config(cwd, 8)
        (cwd / "runs/0001/summary.json").write_text(json.dumps(data))
        raise subprocess.CalledProcessError(2 if invalid == "exit2" else 1, argv)

    with pytest.raises(subprocess.CalledProcessError):
        native.execute(job, config=config, protocol="v1", run=run, reserve=lambda _: None)
    assert not (job.work / "production.json").exists()


def _shifted(smiles, x):
    mol = posed(smiles)
    conf = mol.GetConformer()
    conf.SetPositions(conf.GetPositions() + [x, 0, 0])
    return mol


def _branch(inputs, **options):
    # C is too far from P, so A supplies its second step. B is independent
    # of this branch and has a good fixed-pose mapping to C.
    return {
        **inputs,
        "candidates": {
            "A": _shifted("Fc1ccc(Cl)cc1", 0.65),
            "C": _shifted("Clc1ccc(Cl)cc1", 1.3),
            "B": _shifted("Brc1ccc(Cl)cc1", 0.8),
        },
        "max_edges": 5,
        "config": Config(mapping={"intermediates": "off"}),
        **options,
    }


def test_shared_virtual_intermediate_can_connect_one_more_target_for_one_edge(inputs):
    # C and B are outside the direct mapping gate to P and each other.
    # The shared helper is within 1 A of all three.
    helper = _shifted("Fc1ccc(Cl)cc1", 0.65)
    child = posed("Brc1ccc(Cl)cc1")
    for mol, shift in ((helper, 0.65), (child, 1.3)):
        conf = mol.GetConformer()
        conf.SetPositions(conf.GetPositions() + [0, shift, 0])
    args = _branch(
        inputs,
        candidates={"C": _shifted("Clc1ccc(Cl)cc1", 1.3), "B": child},
        config=Config(mapping={"intermediates": "bridge"}),
        max_edges=3,
        intermediate_pose=lambda _, m: helper if Chem.MolToSmiles(m) == "Fc1ccc(Cl)cc1" else None,
    )
    job = native.plan(**args)
    assert job.endpoints == ("C", "B")
    assert len(job.edges) == 3
    assert job.paths["B"][:-1] == job.paths["C"][:-1]


def test_one_independent_closure_verifies_long_path_and_is_charged_once(inputs, monkeypatch):
    args = _branch(inputs)
    job = native.plan(**args)
    assert job.paths == {"A": ("P", "A"), "C": ("P", "A", "C"), "B": ("P", "B")}
    assert job.closures == (("B", "C"),)
    assert set(job.edges) == {("P", "A"), ("P", "B"), ("A", "C"), ("B", "C")}
    assert len(job.calculations) == 4
    assert set(job.calculations.values()) == set(job.edges)
    root = job.work / "map"
    units = json.loads((root / "leadopt-plan.json").read_text())
    assert units["closures"][0]["targets"] == ["C"]
    assert units["closures"][0]["reason"] == "independent_path"
    manifest = json.loads((root / "common/manifest.json").read_text())
    assert manifest["budget"] == 4 and manifest["alternatives"] == []
    replay = native.plan(**dict(args, max_edges=0, max_closures=0))
    assert replay.calculations == job.calculations and replay.closures == job.closures
    prepare(root, "cufep", adapter_class=FakeAdapter, smoke=True)
    monkeypatch.setattr(native, "_verify_native", lambda *_: None)
    _, expected = native._guard(replay)
    assert {(edge.a, edge.b) for edge in expected.values()} == set(job.edges)


@pytest.mark.parametrize("reason", ["star", "no_edges", "no_repair", "low_quality"])
def test_no_gratuitous_or_low_quality_closure(inputs, reason):
    args = _branch(inputs)
    if reason == "star":
        args["candidates"]["C"] = posed("Clc1ccc(Cl)cc1")
    elif reason == "no_edges":
        args["max_edges"] = 3
    elif reason == "no_repair":
        args["max_closures"] = 0
    elif reason == "low_quality":
        args["config"] = Config(mapping={"intermediates": "off", "hard_quality": 0.99})
    job = native.plan(**args)
    assert job.closures == ()
    assert len(job.edges) == len(job.endpoints) == 3


@pytest.mark.parametrize("allowance,count", [(1, 0), (2, 1)])
def test_intermediate_consumes_repair_allowance_before_closure(inputs, allowance, count):
    args = _branch(
        inputs, max_closures=allowance, config=Config(mapping={"intermediates": "bridge"})
    )
    # Lock the virtual branch here. Unconstrained planning can now connect
    # C via shortlisted B and skip the virtual transformation altogether.
    routes = {"C": ("P", "virtual", "C"), "B": ("P", "B")}
    pocket = native.read_pocket(inputs["receptor"], native._fixed_pose("P", inputs["parent"]))
    cfg = native.Settings(budget=args["max_edges"], intermediates="bridge")
    closures = native._closures(routes, args["candidates"], pocket, cfg, allowance)
    assert len(closures) == count
    assert len(native._primary_edges(routes)) + len(closures) == 3 + count


@pytest.mark.parametrize("change", ["duplicate", "unplanned", "missing"])
def test_replay_requires_the_declared_closures_exactly_once(inputs, change):
    args = _branch(inputs)
    job = native.plan(**args)
    path = job.work / "map/leadopt-plan.json"
    data = json.loads(path.read_text())
    closures = data["closures"]
    if change == "duplicate":
        closures.append(closures[0])
    elif change == "unplanned":
        closures[0]["a"] = "A"
    else:
        closures.clear()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="closure|routes"):
        native.plan(**args)


@pytest.mark.parametrize(
    "mode,expected", [("off", "no_mapping"), ("auto", "insufficient_path_budget")]
)
def test_mixed_plan_distinguishes_unfunded_repairs_from_rejections(
    inputs, monkeypatch, mode, expected
):
    settings = native.Settings(budget=2, intermediates=mode)

    def pairs(mols, pairs, pocket, cfg):
        data = {"quality": 0.9} if len(mols) == 2 else {"reason": "no_mapping"}
        return dict.fromkeys(pairs, data), {}, {}

    monkeypatch.setattr(native, "assess_pairs", pairs)
    candidates = {**inputs["candidates"], "D": posed("Cc1ccc(C)cc1")}
    result = native._select(
        "P",
        inputs["parent"],
        candidates,
        native.read_pocket(inputs["receptor"], native._fixed_pose("P", inputs["parent"])),
        settings,
        2,
        inputs["config"],
        inputs["intermediate_pose"],
        "namespace",
    )
    assert result[2] == {"D": expected}


def test_same_fep_anchor_does_not_share_docking_between_distinct_templates(inputs):
    def dock(_name, mol):
        return posed(Chem.MolToSmiles(mol))

    args = dict(inputs, max_edges=2, intermediate_pose=dock)
    first = native.plan(**args, docking_parent_id="unmeasured_A")
    second = native.plan(
        **dict(args, work=inputs["work"].parent / "other"),
        docking_parent_id="unmeasured_B",
    )
    assert first.paths["C"][1] != second.paths["C"][1]
    with pytest.raises(ValueError, match="inputs changed"):
        native.plan(**args, docking_parent_id="unmeasured_B")
