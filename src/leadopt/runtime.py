"""Stage-exclusive subprocesses with isolated output and resumable time budgets."""

import fcntl
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from leadopt.config import Config
from leadopt.sampling_progress import sample_progress
from leadopt.telemetry import DeviceActivity, History, remaining_work, workload
from leadopt.workers import cpu_workers

# Pinned cuFEP scheduler.stop_jobs gives its job groups a shared 120 s.
# MpsDaemon.stop can then take 60 s. Leave one heartbeat to persist state.
_HEARTBEAT = 15.0
_RBFE_GRACE = 120.0 + 60.0 + _HEARTBEAT


class DiagnosticError(EnvironmentError):
    """No certified GPU execution path is available."""


class BudgetStop(Exception):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


class PendingExecution(RuntimeError):
    """An admitted calculation needs recovery before choosing any new parents."""


@dataclass(frozen=True)
class AnalysisRecovery:
    work: Path
    stop_reason: str
    extra_hours: float


def _visible(inventory: str, count: int) -> tuple[list[str], str]:
    devices, drivers = {}, set()
    for line in inventory.splitlines():
        if not line.strip():
            continue
        index, uid, driver = (s.strip() for s in line.split(","))
        if (
            not index.isdigit()
            or not uid.startswith("GPU-")
            or index in devices
            or uid in devices.values()
            or not re.fullmatch(r"\d+(?:\.\d+)+", driver)
        ):
            raise DiagnosticError("Invalid NVIDIA inventory")
        devices[index] = uid
        drivers.add(driver)
    uuids = list(devices.values())
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        uuids = []
        for token in mask.split(","):
            token = token.strip()
            matches = [
                u
                for i, u in devices.items()
                if i == token or (token.startswith("GPU-") and u.startswith(token))
            ]
            if len(matches) != 1 or matches[0] in uuids:
                raise DiagnosticError("Invalid or ambiguous CUDA_VISIBLE_DEVICES")
            uuids.append(matches[0])
    if len(uuids) < count:
        raise DiagnosticError(f"Expected {count} visible GPUs, found {len(uuids)}")
    if len(drivers) != 1:
        raise DiagnosticError("Inconsistent NVIDIA driver versions")
    return uuids[:count], drivers.pop()


def _interrupt(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


class Runtime:
    def __init__(self, out: Path, config: Config, *, defer_accounting: bool = False):
        self.out = out.resolve()
        self._accounting = not defer_accounting
        self.config = config
        self._state = self.out / "runtime.json"
        self._uuids = []
        self._account = {"gpu_hours": 0.0, "wall_hours": 0.0}
        self._stage = ""
        if config.boltz2.enabled:
            self._account.update(boltz2_gpu_hours=0.0, boltz2_wall_hours=0.0, msa_wall_hours=0.0)
        self._start = None
        self._slots = 0
        self._previous = None
        self._history = History()
        self._generation = None
        self.pending_rbfe = None
        self.replaying = False
        self.analysis_only: AnalysisRecovery | None = None
        self._wall_cap = config.budget.max_wall_hours

    def __enter__(self):
        try:
            (self.out / "logs").mkdir(parents=True, exist_ok=True)
            lock = (self.out / ".runtime.lock").open("a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if self._state.exists():
                    self._history.load(self.out / "events.jsonl")
                    usage = json.loads(self._state.read_text())
                    if "analysis_extra_hours" in usage:
                        self._account["analysis_extra_hours"] = 0.0
                    for key in self._account:
                        value = float(usage[key])
                        if not math.isfinite(value) or value < 0:
                            raise ValueError("Invalid recorded usage")
                        self._account[key] = value
                self._start = time.monotonic()
                self._lock = lock
                if threading.current_thread() is threading.main_thread():
                    self._previous = signal.signal(signal.SIGTERM, _interrupt)
                return self
            except BaseException:
                lock.close()
                raise
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise DiagnosticError(f"Cannot open or lock {self.out}: {exc}") from exc

    def __exit__(self, *args):
        try:
            if self._accounting:
                self._save()
            self._start = None
        finally:
            if self._previous is not None:
                signal.signal(signal.SIGTERM, self._previous)
            self._lock.close()

    def start_accounting(self):
        """Commit to this run only after validating its resume request under lock."""
        self._accounting = True
        self._save()

    def resume_analysis(self, work: Path, extra_hours: float, *, previous_stop: str = ""):
        """Restrict recovery to one CPU analysis when a limit prevents normal resume."""
        if not (work / "production.json").is_file():
            raise ValueError("Missing production result for pending analysis")
        remaining = self._remaining()
        gpu_spent = remaining["gpu_hours"] == 0
        wall_stopped = previous_stop == "max_wall_hours" or remaining["wall_hours"] == 0
        if not (gpu_spent or wall_stopped or extra_hours):
            return
        if not math.isfinite(extra_hours) or extra_hours < 0:
            raise ValueError("Invalid extra analysis hours")
        if self._wall_cap is None:
            if not gpu_spent:
                raise ValueError("Expected a wall limit for extra analysis hours")
            extra_hours = 0.0
        if extra_hours:
            total = self._account.get("analysis_extra_hours", 0.0) + extra_hours
            cap = max(self._wall_cap, self._account["wall_hours"]) + extra_hours
            if not math.isfinite(total) or not math.isfinite(cap):
                raise ValueError("Invalid extra analysis hours")
            self._account["analysis_extra_hours"] = total
            self._wall_cap = cap
        reason = "max_gpu_hours" if gpu_spent and not wall_stopped else "max_wall_hours"
        self.analysis_only = AnalysisRecovery(work, reason, extra_hours)

    def _usage_at(self, now):
        elapsed = 0 if self._start is None else (now - self._start) / 3600
        account = self._account.copy()
        account["gpu_hours"] += elapsed * self._slots
        account["wall_hours"] += elapsed
        if self._stage in {"boltz2", "boltz2_check"}:
            account["boltz2_gpu_hours"] += elapsed * self._slots
            account["boltz2_wall_hours"] += elapsed
        elif self._stage == "boltz2_msa":
            account["msa_wall_hours"] += elapsed
        return account

    def usage(self) -> dict:
        return self._usage_at(time.monotonic())

    def _save(self):
        now = time.monotonic()
        self._account = self._usage_at(now)
        self._start = now
        tmp = self._state.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._account, allow_nan=False) + "\n")
        tmp.replace(self._state)

    def _remaining(self):
        usage = self.usage()
        return {
            key: None if cap is None else max(0.0, cap - usage[key])
            for key, cap in (
                ("wall_hours", self._wall_cap),
                ("gpu_hours", self.config.budget.max_gpu_hours),
            )
        }

    def emit(self, stage: str, **kwargs):
        if stage == "generation":
            self._generation = kwargs.get("generation")
        event = {
            "stage": stage,
            "time": datetime.now(UTC).isoformat(),
            "remaining": {
                **self._remaining(),
                **remaining_work(self.out / "state.sqlite", self._generation, self.config),
            },
            "eta_seconds": None,
        }
        event.update(kwargs)
        self._history.observe(event)
        line = json.dumps(event, ensure_ascii=False, allow_nan=False, default=str)
        with (self.out / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(line, file=sys.stderr, flush=True)

    def _deadline(self, gpus):
        if self.analysis_only is not None and gpus:
            return 0, self.analysis_only.stop_reason
        limits = []
        for key, remaining in self._remaining().items():
            rate = gpus if key == "gpu_hours" else 1
            if remaining is not None and rate:
                limits.append((3600 * remaining / rate, "max_" + key))
        return min(limits, default=(math.inf, ""))

    def check(self, gpus: int = 0):
        seconds, reason = self._deadline(gpus)
        if seconds <= 0:
            raise BudgetStop(reason)

    def check_rbfe(self, gpus: int, *, work: Path | None = None):
        """Call before reserving an MD path. Recheck before launching cuFEP."""
        seconds, reason = self._deadline(gpus)
        needed = _RBFE_GRACE
        if work is not None:
            folder = work / "map/cufep"
            devices = self._uuids[:gpus]
            stages = {}
            if (
                not (folder / "report.json").is_file()
                or not (folder.parent / "common/charges/cufep.json").is_file()
            ):
                stages["prepare"] = workload("prepare", work, devices)
            stages["rbfe"] = workload("rbfe", folder, devices)
            estimates = {
                name: self._history.estimate(name, inputs) for name, inputs in stages.items()
            }
            durations = [e.get("estimated_seconds") for e in estimates.values()]
            # Never treat a partial checkpoint or missing observations as a
            # prediction for an entire route. The hard clock still applies.
            duration = sum(durations) if None not in durations else None
            if duration is not None:
                needed += duration
            self.emit(
                "rbfe_estimate",
                network=work.name,
                stages=estimates,
                estimated_seconds=duration,
                estimated_gpu_hours=None if duration is None else duration * gpus / 3600,
                shutdown_seconds=_RBFE_GRACE,
                reason=reason if seconds <= needed else None,
            )
        if seconds <= needed or math.isclose(seconds, needed, rel_tol=1e-12):
            raise BudgetStop(reason)

    def _stop(self, process, stage, deadline):
        previous = {}
        try:
            # Do not release the output lock on a second interrupt mid-shutdown.
            if threading.current_thread() is threading.main_thread():
                for sig in (signal.SIGTERM, signal.SIGINT):
                    previous[sig] = signal.signal(sig, signal.SIG_IGN)
            with suppress(ProcessLookupError):
                if stage == "rbfe":
                    # cuFEP creates separate process groups and owns their shutdown.
                    process.terminate()
                else:
                    os.killpg(process.pid, signal.SIGTERM)
            while process.poll() is None:
                seconds = deadline - time.monotonic()
                if seconds <= 0:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    return
                try:
                    process.wait(timeout=min(_HEARTBEAT, seconds))
                    return
                except subprocess.TimeoutExpired:
                    with suppress(OSError):
                        self._save()
                        self.emit(stage, status="stopping", usage=self.usage())
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)

    def _wait(self, process, stage, cwd=None, *, activity=None, estimate=None, started=None):
        remaining, reason = self._deadline(self._slots)
        grace = _RBFE_GRACE if stage == "rbfe" else min(5, remaining * 0.1)
        deadline = time.monotonic() + remaining
        stop = deadline - grace
        # Query during the process. A short phase may end before its first sample.
        interval = 2.0 if activity is not None else _HEARTBEAT
        try:
            while process.poll() is None:
                seconds = stop - time.monotonic()
                if seconds <= 0:
                    raise BudgetStop(reason)
                try:
                    process.wait(timeout=min(interval, seconds))
                except subprocess.TimeoutExpired:
                    interval = _HEARTBEAT
                    self._save()
                    detail = sample_progress(cwd) if stage == "rbfe" and cwd is not None else {}
                    if activity is not None and stop - time.monotonic() > 2.0:
                        activity.sample()
                        detail["gpu_activity"] = activity.summary()
                    if estimate is not None and detail.get("eta_seconds") is None:
                        left = estimate - (time.monotonic() - started)
                        if left > 0:
                            detail.update(eta_seconds=math.ceil(left), eta_scope="stage_history")
                    self.emit(stage, status="running", usage=self.usage(), **detail)
        except BaseException:
            if process.poll() is None:
                self._stop(process, stage, min(deadline, time.monotonic() + grace))
            raise

    def __call__(
        self, argv: list[str], *, cwd: Path, stage: str, gpus: int, first_gpu: int = 0
    ) -> subprocess.CompletedProcess[str]:
        if self.analysis_only is not None and (
            gpus
            or stage != "analyze"
            or cwd != self.analysis_only.work / "map/cufep"
            or argv != ["./analyze.sh"]
        ):
            raise BudgetStop(self.analysis_only.stop_reason)
        if min(gpus, first_gpu) < 0 or first_gpu + gpus > len(self._uuids):
            raise DiagnosticError("Requested GPUs exceed the diagnosed inventory")
        check = self.check_rbfe if stage == "rbfe" else self.check
        check(gpus)
        devices = self._uuids[first_gpu : first_gpu + gpus]
        workers = cpu_workers(self.config.resources.cpu_workers)
        threads = str(workers) if not gpus else "1"
        # FastMapper checks both hybrid endpoints with OpenMM's CPU platform,
        # even though CUDA must be visible to prepare the production systems.
        openmm_threads = threads
        if stage == "prepare":
            openmm_threads = str(
                min(8, workers) if self.config.resources.cpu_workers == "auto" else workers
            )
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=",".join(devices),
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            OMP_NUM_THREADS=threads,
            OPENBLAS_NUM_THREADS=threads,
            MKL_NUM_THREADS=threads,
            OPENMM_CPU_THREADS=openmm_threads,
            RDK_USE_LEGACY_STEREO_PERCEPTION="1",
        )
        prefix = self.out / "logs" / uuid4().hex
        stdout, stderr = prefix.with_suffix(".stdout"), prefix.with_suffix(".stderr")
        estimate = self._history.estimate(stage, workload(stage, cwd, devices))
        duration = estimate.get("estimated_seconds")
        activity = DeviceActivity(devices) if devices else None
        self.emit(
            stage,
            status="starting",
            argv=argv,
            logical_gpus=dict(enumerate(devices)),
            stdout=str(stdout.relative_to(self.out)),
            stderr=str(stderr.relative_to(self.out)),
            eta_seconds=math.ceil(duration) if duration is not None else None,
            eta_scope="stage_history" if duration is not None else None,
            **estimate,
        )
        self._save()
        check(gpus)
        started = self._start
        self._slots = gpus
        self._stage = stage
        try:
            with stdout.open("xb") as out, stderr.open("xb") as err:
                process = subprocess.Popen(
                    argv,
                    cwd=cwd,
                    env=env,
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                )
                self._wait(
                    process, stage, cwd, activity=activity, estimate=duration, started=started
                )
        except BaseException as exc:
            elapsed = time.monotonic() - started
            self.emit(
                stage,
                status="stopped",
                reason=str(exc),
                elapsed_seconds=elapsed,
                allocated_gpu_hours=elapsed * gpus / 3600,
                gpu_activity=activity.summary() if activity else None,
                **estimate,
            )
            raise
        finally:
            self._save()
            self._slots = 0
            self._stage = ""
        result = subprocess.CompletedProcess(
            argv,
            process.returncode,
            stdout.read_text(encoding="utf-8", errors="replace"),
            stderr.read_text(encoding="utf-8", errors="replace"),
        )
        self.emit(
            stage,
            status="failed" if result.returncode else "completed",
            returncode=result.returncode,
            elapsed_seconds=self._start - started,
            allocated_gpu_hours=(self._start - started) * gpus / 3600,
            gpu_activity=activity.summary() if activity else None,
            **estimate,
            usage=self.usage(),
        )
        result.check_returncode()
        return result

    def diagnose(self) -> dict:
        self._uuids = []
        provider = self.config.generation.provider
        weights = []
        if provider != "rdkit_local" and not shutil.which("leadopt-flowr"):
            raise DiagnosticError(f"{provider} requires the FLOWR.ROOT image with verified weights")
        try:
            disk = shutil.disk_usage(self.out).free
            shm = shutil.disk_usage("/dev/shm").free
            if disk < 2**30 or shm < 2**30:
                raise DiagnosticError(
                    f"Insufficient free space (results={disk}, /dev/shm={shm}); use --shm-size=16g"
                )
            with TemporaryDirectory(dir=self.out) as tmp:
                (Path(tmp) / "probe").write_text("ok")
            inventory = self(
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                cwd=self.out,
                stage="inventory",
                gpus=0,
            )
            self._uuids, driver = _visible(inventory.stdout, self.config.resources.gpu_count)
            if self.config.boltz2.enabled:
                from leadopt.adapters.boltz import diagnose

                weights.append(diagnose(self))
            if provider != "rdkit_local":
                from leadopt.adapters.flowr import verify

                model = self(
                    ["leadopt-flowr", "--check"], cwd=self.out, stage="flowr_check", gpus=1
                )
                weights.append(verify(json.loads(model.stdout)))
            doctor = self(
                ["ankyra", "doctor", "--json"], cwd=self.out, stage="ankyra_doctor", gpus=1
            )
            report = json.loads(doctor.stdout)
            if (
                not isinstance(report, dict)
                or report.get("ok", True) is not True
                or report["capabilities"]["unidock2"] is not True
            ):
                raise DiagnosticError("Uni-Dock2 unavailable")
            if report.get("driver_version") not in (None, driver):
                raise DiagnosticError("NVIDIA driver differs between ankyra and nvidia-smi")
            # Each probe owns just one card, visible to cuFEP as logical device 0.
            checked = self._uuids[: self.config.resources.rbfe_gpu_limit]
            for index, uuid in enumerate(checked):
                try:
                    probe = self(
                        ["cufep", "check-env"],
                        cwd=self.out,
                        stage="cufep_check",
                        gpus=1,
                        first_gpu=index,
                    )
                except subprocess.CalledProcessError as exc:
                    raise DiagnosticError(f"cuFEP check-env failed for {uuid}") from exc
                if not re.search(
                    r"^cuPotential on GPU 0: OK(?:\s|$)", probe.stdout, flags=re.MULTILINE
                ):
                    raise DiagnosticError(f"cuPotential on {uuid} did not pass check-env")
        except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError) as exc:
            self._uuids = []
            raise DiagnosticError(f"GPU diagnostic failed: {exc}") from exc
        except BaseException:
            # The inventory remains provisional until every device passes the probes.
            self._uuids = []
            raise
        return {
            "gpu_uuids": self._uuids.copy(),
            "driver_version": driver,
            "cupotential_verified": checked,
            "cuda_version": report.get("cuda_version"),
            "disk_free_bytes": disk,
            "shm_free_bytes": shm,
            "docking": "unidock2",
            "backend": "cupotential",
            "generator": provider,
            "weights": weights,
        }
