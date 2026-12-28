"""Exercise the screening launcher without contacting a Docker daemon or a registry."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from leadopt.cli import main

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def launch(tmp_path, monkeypatch):
    # The launcher can invoke two builds. Replace both builders and the daemon.
    script = tmp_path / "scripts/run-screening.sh"
    script.parent.mkdir()
    shutil.copy2(ROOT / "scripts/run-screening.sh", script)
    for builder in ("scripts/build-docker.sh", "docker/boltz2/build.sh"):
        path = tmp_path / builder
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('#!/bin/sh\ndocker build "$IMAGE" "${BASE_IMAGE:-$TARGET}"\n')
        path.chmod(0o755)
    tools = tmp_path / "bin"
    tools.mkdir()
    git = tools / "git"
    git.write_text("#!/bin/sh\necho 001122334455\n")
    git.chmod(0o755)
    docker = tools / "docker"
    docker.write_text(
        f"#!{sys.executable}\n"
        r"""
import json, os, sys
args = sys.argv[1:]
with open("calls.jsonl", "a") as calls:
    print(json.dumps(args), file=calls)
if args[:2] == ["image", "inspect"]:
    sys.exit(int(os.environ["BUILD"]))
if args[0] == "run" and "-c" in args:
    if "/input/constraints.yaml" in args[-1]:
        if os.environ.get("PREFLIGHT_ERROR"):
            print("docker could not start the image", file=sys.stderr)
            sys.exit(125)
        if os.path.getsize("settings.yaml"):
            # Exercise the launcher's actual Python preflight against the local fixture.
            code = args[-1].replace("/input/constraints.yaml", "settings.yaml")
            os.execv(sys.executable, [sys.executable, "-c", code])
        print(os.environ["MOUNT"])
    else:
        sys.exit(int(os.environ["PROBE"]))
if "--protein" in args:
    print('{"status":"completed"}')
"""
    )
    docker.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "src"))
    monkeypatch.delenv("PREFLIGHT_ERROR", raising=False)
    monkeypatch.delenv("LEADOPT_GPU_IMAGE", raising=False)
    monkeypatch.delenv("BASE_IMAGE", raising=False)
    monkeypatch.setenv("LEADOPT_DB_VOLUME", "screening-db")
    inputs = ["target.pdb", "seed.sdf", "settings.yaml"]
    for name in inputs:
        Path(name).touch()

    def invoke(*options, mount="/data/custom", probe=0, build=False):
        result = subprocess.run(
            ["bash", str(script), *inputs, "results/run 01", *options],
            check=False,
            env=dict(os.environ, MOUNT=mount, PROBE=str(probe), BUILD=str(int(build))),
            text=True,
            capture_output=True,
        )
        calls = Path("calls.jsonl")
        lines = calls.read_text().splitlines() if calls.exists() else []
        return result, [json.loads(s) for s in lines]

    return invoke


@pytest.mark.parametrize(
    "yaml",
    ["seed: [", "schema_version: 2\nboltz2: {enabled: true, candidates_per_parent: 1}\n"],
)
def test_invalid_config_returns_the_run_cli_error_before_gpu_or_setup(launch, capsys, yaml):
    Path("settings.yaml").write_text(yaml)
    args = ["run", "--protein", "target.pdb", "--ligand", "seed.sdf", "--out", "results"]
    assert main([*args, "--config", "settings.yaml", "--json"]) == 2
    expected = capsys.readouterr().out
    assert json.loads(expected)["status"] == "invalid_input"
    result, calls = launch()
    assert result.returncode == 2, result.stderr
    assert result.stdout == expected and "Traceback" not in result.stderr
    (preflight,) = [args for args in calls if args[0] == "run"]
    assert "--network=none" in preflight and "--gpus" not in preflight
    assert not any(args[0] == "volume" or "--protein" in args for args in calls)


def test_docker_preflight_failure_is_not_an_input_error(launch, monkeypatch):
    monkeypatch.setenv("PREFLIGHT_ERROR", "1")
    result, calls = launch()
    assert result.returncode == 125 and result.stdout == ""
    assert "docker could not start the image" in result.stderr
    assert not any(args[0] == "volume" or "--protein" in args for args in calls)


def test_explicit_local_image_does_not_require_a_git_checkout(launch, monkeypatch):
    Path("bin/git").write_text("#!/bin/sh\nexit 128\n")
    monkeypatch.setenv("LEADOPT_GPU_IMAGE", "local:verified")
    result, calls = launch()
    assert result.returncode == 0, result.stderr
    assert calls[0] == ["image", "inspect", "local:verified"]
    assert not any(args[0] == "build" for args in calls)
    assert "local:verified" in calls[-1]


@pytest.mark.parametrize(
    "options",
    [
        ("--dry-run",),
        ("--resume", "--analysis-extra-hours", "0.25"),
        ("--resume", "--analysis-extra-hours=0.25"),
    ],
)
def test_cpu_only_uses_neither_gpu_nor_database(launch, options):
    result, calls = launch(*options)
    assert result.returncode == 0, result.stderr
    assert calls[-1][-len(options) :] == list(options)
    for args in calls:
        assert "--gpus" not in args and "screening-db" not in " ".join(args)
        if args[0] == "run":
            assert "--network=none" in args


def test_first_launch_builds_locally_and_only_provisions_database_online(launch):
    result, calls = launch(build=True, probe=42)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"status": "completed"}
    assert [args[1:] for args in calls if args[0] == "build"] == [
        ["leadopt:base-001122334455", "gpu"],
        ["leadopt:screening-001122334455", "leadopt:base-001122334455"],
    ]
    (setup,) = [args for args in calls if args[0] == "run" and "--network=none" not in args]
    assert "screening-db:/db" in setup and "--gpus" not in setup
    assert setup[-2:] == ["/opt/leadopt/src/leadopt/adapters/boltz_database.py", "/db"]
    assert not any(":/input/" in arg or ":/results/" in arg for arg in setup)
    assert "screening-db:/data/custom:ro" in calls[-1]
    assert "--gpus" in calls[-1] and "--network=none" in calls[-1]


def test_existing_database_is_reused_offline(launch):
    result, calls = launch("--resume", mount="/data/custom DB")
    assert result.returncode == 0, result.stderr
    assert all("--network=none" in args for args in calls if args[0] == "run")
    assert any("screening-db:/db:ro" in args for args in calls)
    assert "screening-db:/data/custom DB:ro" in calls[-1]
    assert calls[-1][-1] == "--resume"


def test_disabled_boltz2_needs_only_the_offline_gpu_image(launch):
    result, calls = launch(mount="")
    assert result.returncode == 0, result.stderr
    assert "--gpus" in calls[-1] and "--network=none" in calls[-1]
    assert not any("screening-db" in " ".join(args) for args in calls)


def test_database_volume_cannot_be_a_host_directory(launch, monkeypatch):
    monkeypatch.setenv("LEADOPT_DB_VOLUME", "/home/user")
    result, calls = launch()
    assert result.returncode == 2
    assert not any(args[0] == "volume" or "--protein" in args for args in calls)


def test_failed_probe_does_not_trigger_network_access_or_screening(launch):
    result, calls = launch(probe=125)
    assert result.returncode == 125
    assert all("--network=none" in args for args in calls if args[0] == "run")
    assert not any("--protein" in args for args in calls)


@pytest.mark.parametrize(
    "mount",
    [
        "/",
        "/input",
        "/data/../results",
        "/results/run01",
        "/opt/leadopt",
        "/db:rw",
        "/db\nx",
        "/db\tx",
        "/tmp",
        "/tmp/leadopt-cache",
    ],
)
def test_unsafe_database_mount_is_rejected_before_provisioning(launch, mount):
    Path("settings.yaml").write_text(
        "schema_version: 2\nboltz2:\n  enabled: true\n  msa_database_dir: " + json.dumps(mount)
    )
    result, calls = launch()
    assert result.returncode == 2, result.stderr
    error = json.loads(result.stdout)
    assert error["status"] == error["stop_reason"] == "invalid_input"
    assert error["run_id"] is None and error["generations_completed"] == 0
    assert not any(args[0] == "volume" or "--protein" in args for args in calls)
