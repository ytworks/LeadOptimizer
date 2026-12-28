"""Provision the CPU-search databases in a dedicated Docker volume (Python 3.12)."""

import fcntl
import gzip
import hashlib
import json
import os
import shutil
import stat
import sys
import tarfile
import threading
import urllib.error
import urllib.request
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import contextmanager
from http.client import IncompleteRead
from pathlib import Path

# Fixed multipart ETags. Request each original S3 part and check the combined
# checksum before extracting. Never mount a target or ligand during setup.
PART = 16 * 1024**2
ASSETS = {
    "uniref30_2302.db": [106729528496, "3a352948c55458e2c5ecb45526655764-6362"],
    "uniref30_2302_newtaxonomy": [1975608472, "db1c69f4837766cc5a370f2d352a6c87-236"],
    "colabfold_envdb_202108.db": [128576661224, "7699de1c4547b450673ab755a7c92702-7664"],
}
VERSION = {"archives": ASSETS, "mmseqs": "18-8cc5c", "colabfold": "1.6.3"}
MANIFEST = "LEADOPT_DB.json"
# Expected extracted sizes for exactly the multipart archive revisions above.
# The taxonomy update replaces UniRef's mapping and taxonomy files.
COMPONENTS = {
    "uniref30_2302_db": 8737721556,
    "uniref30_2302_db.index": 833527570,
    "uniref30_2302_db.dbtype": 4,
    "uniref30_2302_db_aln": 27652568723,
    "uniref30_2302_db_aln.index": 833745236,
    "uniref30_2302_db_aln.dbtype": 4,
    "uniref30_2302_db_h": 4400678360,
    "uniref30_2302_db_h.index": 849484835,
    "uniref30_2302_db_h.dbtype": 4,
    "uniref30_2302_db_seq": 134187960766,
    "uniref30_2302_db_seq.index": 9067667758,
    "uniref30_2302_db_seq.dbtype": 4,
    "uniref30_2302_db_seq_h": 43200163261,
    "uniref30_2302_db_seq_h.index": 8910693488,
    "uniref30_2302_db_seq_h.dbtype": 4,
    "uniref30_2302_db.lookup": 1439030968,
    "uniref30_2302_db.GPU_READY": 0,
    "uniref30_2302_db_mapping": 5820218761,
    "uniref30_2302_db_taxonomy": 685624453,
    "colabfold_envdb_202108_db": 38269691744,
    "colabfold_envdb_202108_db.index": 5123470946,
    "colabfold_envdb_202108_db.dbtype": 4,
    "colabfold_envdb_202108_db_aln": 48167910209,
    "colabfold_envdb_202108_db_aln.index": 5082428674,
    "colabfold_envdb_202108_db_aln.dbtype": 4,
    "colabfold_envdb_202108_db_h": 9584855450,
    "colabfold_envdb_202108_db_h.index": 4898131461,
    "colabfold_envdb_202108_db_h.dbtype": 4,
    "colabfold_envdb_202108_db_seq": 130858705931,
    "colabfold_envdb_202108_db_seq.index": 19118858828,
    "colabfold_envdb_202108_db_seq.dbtype": 4,
    "colabfold_envdb_202108_db_seq_h": 25108896515,
    "colabfold_envdb_202108_db_seq_h.index": 18036930897,
    "colabfold_envdb_202108_db_seq_h.dbtype": 4,
    "colabfold_envdb_202108_db.lookup": 8201100965,
    "colabfold_envdb_202108_db.GPU_READY": 0,
}
LEGACY_COMPONENTS = tuple(
    prefix + suffix + extension
    for prefix in ("uniref30_2302_db", "colabfold_envdb_202108_db")
    for suffix in ("", "_seq", "_aln")
    for extension in ("", ".index", ".dbtype")
)


class _Transfers:
    """Share the first failure across both archive and part executors."""

    def __init__(self):
        self.stopped = threading.Event()
        self._lock = threading.Lock()
        self._error = None

    def check(self):
        if self.stopped.is_set():
            raise CancelledError()

    def _stop(self, exc):
        with self._lock:
            if self._error is None:
                self._error = exc
                self.stopped.set()

    @contextmanager
    def ordered(self, workers, function, items):
        def run(item):
            self.check()
            try:
                return function(item)
            except BaseException as exc:
                # Signal before this thread can pick up the next queued item.
                self._stop(exc)
                raise

        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            futures = []
            for item in items:
                self.check()
                futures.append(pool.submit(run, item))
            yield (task.result() for task in futures)
        except BaseException as exc:
            self._stop(exc)
            if self._error is not exc:
                raise self._error from None
            raise
        finally:
            # Join active writers before closing the archive descriptor.
            pool.shutdown(wait=True, cancel_futures=True)

    def backoff(self, attempt):
        self.stopped.wait(2**attempt)


def _fetch(request, start, end, size, transfers):
    expected = f"bytes {start}-{end - 1}/{size}"
    for attempt in range(6):
        transfers.check()
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError("Server did not honor requested range")
                data = bytearray()
                while len(data) <= end - start:
                    transfers.check()
                    chunk = response.read(min(2**20, end - start + 1 - len(data)))
                    if not chunk:
                        break
                    data.extend(chunk)
            if len(data) != end - start:
                raise OSError(f"Incomplete response for {expected}")
            return data
        except urllib.error.HTTPError as exc:
            exc.close()
            if attempt == 5 or (exc.code != 429 and not 500 <= exc.code < 600):
                raise
        except (OSError, IncompleteRead):
            if attempt == 5:
                raise
        transfers.backoff(attempt)


def download(root, name, transfers=None):
    transfers = transfers or _Transfers()
    size, etag = ASSETS[name]
    url = f"https://steineggerlab.s3.amazonaws.com/colabfold/{name}.tar.gz"
    path = root / f"{name}.tar.gz"
    parts = int(etag.split("-")[1])
    step = PART // 2 if size < 2**32 else PART
    if (size + step - 1) // step != parts:
        raise ValueError(f"Invalid multipart layout for {name}")
    done = root / f"{name}.parts"
    done.mkdir(exist_ok=True)
    if not path.exists():
        path.touch()
    with path.open("r+b") as archive:
        archive.truncate(size)
        fd = archive.fileno()

        def get(i):
            start = step * i
            end = min(size, start + step)
            marker = done / str(i)
            if marker.is_file():
                data = os.pread(fd, end - start, start)
                digest = hashlib.md5(data, usedforsecurity=False).digest()
                if digest == marker.read_bytes():
                    return digest
                marker.unlink()
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={start}-{end - 1}", "If-Match": f'"{etag}"'}
            )
            data = _fetch(req, start, end, size, transfers)
            remaining = memoryview(data)
            while remaining:
                transfers.check()
                written = os.pwrite(fd, remaining, end - len(remaining))
                if written <= 0:
                    raise OSError("Incomplete archive write")
                remaining = remaining[written:]
            digest = hashlib.md5(data, usedforsecurity=False).digest()
            marker.write_bytes(digest)
            return digest

        checksum = hashlib.md5(usedforsecurity=False)
        with transfers.ordered(24, get, range(parts)) as digests:
            for i, digest in enumerate(digests, 1):
                checksum.update(digest)
                if i % 100 == 0 or i == parts:
                    print(name, i, "/", parts, flush=True)
        if checksum.hexdigest() + f"-{parts}" != etag:
            # Each part may match its own local marker, but the combined digest
            # is authoritative. Do not replay the same bad data indefinitely.
            for i in range(parts):
                (done / str(i)).unlink(missing_ok=True)
            raise ValueError(f"Invalid multipart digest for {name}")
    return path


def _files(root):
    files = {}
    for name, size in COMPONENTS.items():
        try:
            info = (root / name).lstat()
        except FileNotFoundError as exc:
            raise ValueError(f"Missing database components: {name}") from exc
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise ValueError(f"Invalid database components: {name}")
        files[name] = info.st_size
    return files


def _setup_paths(root):
    for name in COMPONENTS:
        yield root / name
    for name in ASSETS:
        yield root / f"{name}.tar.gz"
        yield root / f".{name}.ready"
        parts = root / f"{name}.parts"
        if not parts.is_symlink() and parts.is_dir():
            yield parts
            yield from (p for p in parts.iterdir() if p.name.isdecimal())


def _check_space(root):
    # A partial archive is sparse. Only its allocated blocks, and the files
    # already extracted into this volume, count toward the original estimate.
    allocated = {}
    for path in _setup_paths(root):
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode):
            allocated[info.st_dev, info.st_ino] = info.st_blocks * 512
    used = sum(allocated.values())
    if shutil.disk_usage(root).free + used < 940 * 10**9:
        raise OSError("Insufficient storage for local MSA databases")


def verify(root):
    saved = json.loads((root / MANIFEST).read_text())
    if not isinstance(saved, dict) or saved.get("version") != VERSION:
        raise ValueError("Use a separate volume for a different database version")
    # Preserve the fingerprint of a read-only v1 volume after checking *all*
    # its components against the same pinned release.
    files = _files(root)
    legacy = {name: files[name] for name in LEGACY_COMPONENTS}
    if saved.get("files") not in (files, legacy):
        raise ValueError("Local database components differ from the manifest")
    return saved


class _ArchiveStream:
    """Stop a long extraction if a different archive fails mid-member."""

    def __init__(self, source, transfers):
        self.source = source
        self.transfers = transfers

    def read(self, size):
        self.transfers.check()
        return self.source.read(size)


def _cleanup(root, name):
    (root / f"{name}.tar.gz").unlink(missing_ok=True)
    parts = root / f"{name}.parts"
    if parts.exists():
        shutil.rmtree(parts)


def setup(root):
    manifest = root / MANIFEST
    if manifest.is_file():
        verify(root)
        return
    pending = []
    for name in ASSETS:
        if (root / f".{name}.ready").is_file():
            _cleanup(root, name)
        else:
            pending.append(name)
    _check_space(root)
    # Download independent archives concurrently. Extract in order because
    # the taxonomy update replaces files in the UniRef database.
    transfers = _Transfers()
    with transfers.ordered(2, lambda name: download(root, name, transfers), pending) as paths:
        for name, path in zip(pending, paths, strict=True):
            transfers.check()
            print("Extracting", name, flush=True)
            with (
                _reader(path) as source,
                tarfile.open(
                    fileobj=_ArchiveStream(source, transfers), mode="r|", bufsize=2**20
                ) as tar,
            ):
                tar.extractall(root, filter="data")
            (root / f".{name}.ready").touch()
            _cleanup(root, name)
    files = _files(root)
    # The archives can carry restrictive modes. Screening runs as the caller.
    for name in files:
        (root / name).chmod(0o644)
    temp = root / f"{MANIFEST}.tmp"
    temp.write_text(json.dumps({"version": VERSION, "files": files}, sort_keys=True))
    temp.chmod(0o644)
    temp.replace(manifest)


def _reader(path):
    try:
        import rapidgzip
    except ImportError:
        return gzip.open(path, "rb")
    return rapidgzip.open(str(path), parallelization=min(16, len(os.sched_getaffinity(0))))


if __name__ == "__main__":
    os.umask(0o022)
    directory = Path(sys.argv[1])
    with (directory / ".setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        setup(directory)
