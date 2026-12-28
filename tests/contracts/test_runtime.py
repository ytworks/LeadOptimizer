"""Local subprocesses and fake diagnostic binaries. No CUDA required."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from leadopt.config import Config
from leadopt.runtime import BudgetStop, DiagnosticError, Runtime


@pytest.fixture
def environment(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "leadopt.runtime.shutil.disk_usage", lambda path: SimpleNamespace(free=16 * 2**30)
    )
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")

    def tool(name, text):
        binary = tmp_path / name
        binary.write_text(f"#!/bin/sh\ncat <<'END'\n{text}\nEND\n")
        binary.chmod(0o755)

    tool("nvidia-smi", "0, GPU-A, 595.112.07\n1, GPU-B, 595.112.07")
    tool("ankyra", '{"capabilities":{"unidock2":true},"cuda_version":"13.2"}')
    tool("cufep", "stock OpenMM on GPU 0: OK\ncuPotential on GPU 0: OK (stable)")
    return tool


def config(**budget):
    return Config(resources={"gpu_count": 2, "rbfe_gpu_limit": 2, "cpu_workers": 2}, budget=budget)


def test_uuid_assignment_child_logs_and_resumed_accounting(tmp_path, environment, capsys):
    command = [
        sys.executable,
        "-c",
        (
            "import os,sys;print(os.getenv('CUDA_VISIBLE_DEVICES'),os.getenv('OMP_NUM_THREADS'));"
            "print('child', 'diagnostic',file=sys.stderr)"
        ),
    ]
    with Runtime(tmp_path, config()) as rt:
        with pytest.raises(DiagnosticError):
            rt(command, cwd=tmp_path, stage="early", gpus=1)
        info = rt.diagnose()
        assert info["gpu_uuids"] == ["GPU-B", "GPU-A"]
        assert info["driver_version"] == "595.112.07"
        assert info["cuda_version"] == "13.2"
        assert info["backend"] == "cupotential"
        assert rt(command, cwd=tmp_path, stage="cpu", gpus=0).stdout == " 2\n"
        job = rt(command, cwd=tmp_path, stage="gpu", gpus=2)
        assert job.stdout == "GPU-B,GPU-A 1\n"
        assert job.stderr == "child diagnostic\n"
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "1,0"
    before = rt.usage()
    assert before["gpu_hours"] > 0
    with Runtime(tmp_path, config()) as resumed:
        assert resumed.usage()["gpu_hours"] == before["gpu_hours"]
        assert resumed.usage()["wall_hours"] >= before["wall_hours"]
    output = capsys.readouterr()
    assert output.out == ""
    events = (tmp_path / "events.jsonl").read_text()
    assert events == output.err and "child diagnostic" not in events
    start = [json.loads(line) for line in events.splitlines()][-2]
    assert start["logical_gpus"] == {"0": "GPU-B", "1": "GPU-A"}
    assert (tmp_path / start["stdout"]).read_text() == job.stdout
    assert (tmp_path / start["stderr"]).read_text() == job.stderr


@pytest.mark.parametrize(
    "binary,text,reason",
    [
        ("nvidia-smi", "0, GPU-A, 595.112.07", "CUDA_VISIBLE_DEVICES"),
        ("nvidia-smi", "0, GPU-A, unknown", "Invalid NVIDIA"),
        ("ankyra", '{"capabilities":{"unidock2":false,"vina":true}}', "Uni-Dock2"),
        ("ankyra", '{"capabilities":{"unidock2":true},"driver_version":"530.11"}', "driver"),
        ("cufep", "stock OpenMM on GPU 0: OK", "cuPotential"),
        ("cufep", "cuPotential on GPU 0: MISMATCH", "cuPotential"),
    ],
)
def test_diagnostic_refuses_fallback_and_clears_gpu_access(
    tmp_path, environment, binary, text, reason
):
    environment(binary, text)
    with Runtime(tmp_path, config()) as rt:
        with pytest.raises(DiagnosticError, match=reason):
            rt.diagnose()
        with pytest.raises(DiagnosticError, match="inventory"):
            rt(["false"], cwd=tmp_path, stage="forbidden", gpus=1)


def test_interrupted_diagnostic_does_not_leave_gpu_inventory_enabled(tmp_path, environment):
    class Interrupted(Runtime):
        def __call__(self, argv, **kwargs):
            if kwargs["stage"] == "cufep_check":
                raise KeyboardInterrupt
            return super().__call__(argv, **kwargs)

    with Interrupted(tmp_path, config()) as rt:
        with pytest.raises(KeyboardInterrupt):
            rt.diagnose()
        with pytest.raises(DiagnosticError, match="inventory"):
            rt(["false"], cwd=tmp_path, stage="forbidden", gpus=1)


def test_missing_generator_invalidates_previous_gpu_diagnosis(tmp_path, environment, monkeypatch):
    with Runtime(tmp_path, config()) as rt:
        rt.diagnose()
        rt.config.generation.provider = "hybrid"
        monkeypatch.setattr("leadopt.runtime.shutil.which", lambda name: None)
        with pytest.raises(DiagnosticError, match="FLOWR"):
            rt.diagnose()
        with pytest.raises(DiagnosticError, match="inventory"):
            rt(["false"], cwd=tmp_path, stage="forbidden", gpus=1)


def test_cpu_exit_status_is_preserved_and_lock_is_exclusive(tmp_path):
    with Runtime(tmp_path, config()) as rt:
        with pytest.raises(DiagnosticError), Runtime(tmp_path, config()):
            pytest.fail("second writer")
        with pytest.raises(subprocess.CalledProcessError) as err:
            rt([sys.executable, "-c", "raise SystemExit(3)"], cwd=tmp_path, stage="prepare", gpus=0)
        assert err.value.returncode == 3
        assert rt.usage()["gpu_hours"] == 0


def test_small_shared_memory_rejected_before_launch(tmp_path, environment, monkeypatch):
    monkeypatch.setattr(
        "leadopt.runtime.shutil.disk_usage",
        lambda path: SimpleNamespace(free=2**26 if str(path) == "/dev/shm" else 2**34),
    )
    with Runtime(tmp_path, config()) as rt:
        with pytest.raises(DiagnosticError, match="shm-size"):
            rt.diagnose()
        assert not list((tmp_path / "logs").iterdir())


@pytest.mark.parametrize("key", ["gpu_hours", "wall_hours"])
def test_spent_budget_rejected_on_resume(tmp_path, key):
    (tmp_path / "runtime.json").write_text('{"wall_hours":1,"gpu_hours":2}')
    budget = config(**{"max_" + key: 1})
    with Runtime(tmp_path, budget) as rt, pytest.raises(BudgetStop, match="max_" + key):
        rt.check(gpus=2)


def test_interrupt_notifies_supervisor_and_restores_signal_handler(tmp_path):
    original = signal.getsignal(signal.SIGTERM)
    child = """import os,signal,time
from pathlib import Path
def checkpoint(sig, frame):
    Path("checkpoint").write_text("saved")
    raise SystemExit(143)
signal.signal(signal.SIGTERM, checkpoint)
os.kill(os.getppid(), signal.SIGTERM)
time.sleep(10)
"""
    with pytest.raises(KeyboardInterrupt, match="SIGTERM"), Runtime(tmp_path, config()) as rt:
        rt([sys.executable, "-c", child], cwd=tmp_path, stage="rbfe", gpus=0)
    assert (tmp_path / "checkpoint").read_text() == "saved"
    assert signal.getsignal(signal.SIGTERM) == original
    assert (tmp_path / "runtime.json").exists()


def test_rbfe_stops_before_cutoff_and_saves_gpu_hours(tmp_path, monkeypatch):
    class Process:
        terminated = False
        cleanup = 185  # Job shutdown, MPS command and bookkeeping.

        def poll(self):
            return None

        def wait(self, timeout):
            if not self.terminated:
                clock[0] += timeout
                raise subprocess.TimeoutExpired("fake", timeout)
            if self.cleanup == 185:
                # Repeated signals must not release the lock before cuFEP has stopped.
                signal.raise_signal(signal.SIGTERM)
            elapsed = min(timeout, self.cleanup)
            self.cleanup -= elapsed
            clock[0] += elapsed
            if self.cleanup:
                raise subprocess.TimeoutExpired("fake", timeout)

        def terminate(self):
            self.terminated = True
            self.terminated_at = clock[0]

    clock = [0.0]
    monkeypatch.setattr("leadopt.runtime.time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(
        "leadopt.runtime.os.killpg", lambda *a: pytest.fail("interrupted cuFEP cleanup")
    )
    child = Process()
    cfg = config(max_gpu_hours=0.20)
    with Runtime(tmp_path, cfg) as rt:
        rt._slots = 2
        with pytest.raises(BudgetStop, match="max_gpu_hours"):
            rt._wait(child, "rbfe")
    assert child.terminated
    assert child.terminated_at == pytest.approx(165)
    assert child.cleanup == 0
    assert rt.usage() == pytest.approx({"gpu_hours": 700 / 3600, "wall_hours": 350 / 3600})


@pytest.mark.parametrize("key", ["gpu_hours", "wall_hours"])
def test_rbfe_refuses_reservation_and_launch_without_shutdown_time(tmp_path, monkeypatch, key):
    # After resume exactly 195 seconds remain. Work cannot start in the cleanup reserve.
    monkeypatch.setattr("leadopt.runtime.time", SimpleNamespace(monotonic=lambda: 0.0))
    (tmp_path / "runtime.json").write_text('{"wall_hours":1,"gpu_hours":2}')
    rate = 2 if key == "gpu_hours" else 1
    budget = config(**{"max_" + key: rate * (1 + 195 / 3600)})
    with Runtime(tmp_path, budget) as rt:
        rt._uuids = ["GPU-A", "GPU-B"]
        rt.check(gpus=2)
        with pytest.raises(BudgetStop, match="max_" + key):
            rt.check_rbfe(gpus=2)
        with pytest.raises(BudgetStop, match="max_" + key):
            rt(["never-start-this"], cwd=tmp_path, stage="rbfe", gpus=2)
    assert not list((tmp_path / "logs").iterdir())


def test_each_requested_device_passes_a_masked_cupotential_probe(tmp_path, environment):
    binary = tmp_path / "cufep"
    binary.write_text(
        "#!/bin/sh\n"
        'echo "$CUDA_VISIBLE_DEVICES" >> probed\n'
        'test "$CUDA_VISIBLE_DEVICES" = GPU-B && echo "cuPotential on GPU 0: OK"\n'
        "exit 0\n"
    )
    with Runtime(tmp_path, config()) as rt:
        with pytest.raises(DiagnosticError, match="GPU-A"):
            rt.diagnose()
        with pytest.raises(DiagnosticError, match="inventory"):
            rt(["false"], cwd=tmp_path, stage="production", gpus=1)
    assert (tmp_path / "probed").read_text().splitlines() == ["GPU-B", "GPU-A"]


def test_native_preflight_uses_cpu_workers_while_cuda_stays_visible(tmp_path, environment):
    with Runtime(tmp_path, config()) as rt:
        rt.diagnose()
        probe = rt(
            [
                sys.executable,
                "-c",
                (
                    "import os; print(*(os.environ[k] for k in ['CUDA_VISIBLE_DEVICES', "
                    "'OPENMM_CPU_THREADS', 'OMP_NUM_THREADS']))"
                ),
            ],
            cwd=tmp_path,
            stage="prepare",
            gpus=2,
        )
    assert probe.stdout.strip() == "GPU-B,GPU-A 2 1"


def test_requested_generator_is_actually_probed(tmp_path, environment):
    cfg = config()
    cfg.generation.provider = "hybrid"
    lock = json.loads(
        (Path(__file__).resolve().parents[2] / "docker/dependencies.lock.json").read_text()
    )
    report = {
        "device": "cuda:0",
        "revision": lock["repositories"]["jule-c/flowr_root"],
        "checkpoint_sha256": lock["flowr_checkpoint"]["sha256"],
    }
    environment("leadopt-flowr", json.dumps(report))
    with Runtime(tmp_path, cfg) as rt:
        result = rt.diagnose()
    assert result["generator"] == "hybrid" and result["weights"] == [report]
    environment("leadopt-flowr", '{"device": "cpu"}')
    with Runtime(tmp_path, cfg) as rt, pytest.raises(DiagnosticError, match="FLOWR"):
        rt.diagnose()


def test_boltz_and_msa_budget_parts_survive_resume(tmp_path, monkeypatch):
    cfg = Config(boltz2={"enabled": True})
    now = [0]
    monkeypatch.setattr("leadopt.runtime.time.monotonic", lambda: now[0])
    with Runtime(tmp_path, cfg) as rt:
        rt._stage = "boltz2_msa"
        now[0] += 3600
        rt._save()
        rt._stage, rt._slots = "boltz2", 4
        now[0] += 1800
    with Runtime(tmp_path, cfg) as rt:
        assert rt.usage() == {
            "gpu_hours": 2,
            "wall_hours": 1.5,
            "boltz2_wall_hours": 0.5,
            "boltz2_gpu_hours": 2,
            "msa_wall_hours": 1,
        }
