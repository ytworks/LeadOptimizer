"""Provision the CPU-search databases in a dedicated Docker volume (Python 3.12)."""

import fcntl
import gzip
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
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
COMPONENTS = tuple(
    prefix + suffix + extension
    for prefix in ("uniref30_2302_db", "colabfold_envdb_202108_db")
    for suffix in ("", "_seq", "_aln")
    for extension in ("", ".index", ".dbtype")
)


def download(root, name):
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
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={start}-{end - 1}", "If-Match": f'"{etag}"'}
            )
            for attempt in range(6):
                try:
                    with urllib.request.urlopen(req, timeout=120) as response:
                        if response.status != 206 or response.headers.get("Content-Range") != (
                            f"bytes {start}-{end - 1}/{size}"
                        ):
                            raise ValueError("Server did not honor requested range")
                        data = response.read(end - start + 1)
                    if len(data) != end - start:
                        raise OSError(f"Incomplete response for {name}, part {i}")
                    break
                except (OSError, IncompleteRead):
                    if attempt == 5:
                        raise
                    time.sleep(2**attempt)
            if os.pwrite(fd, data, start) != len(data):
                raise OSError("Incomplete archive write")
            digest = hashlib.md5(data, usedforsecurity=False).digest()
            marker.write_bytes(digest)
            return digest

        checksum = hashlib.md5(usedforsecurity=False)
        with ThreadPoolExecutor(max_workers=24) as pool:
            for i, digest in enumerate(pool.map(get, range(parts)), 1):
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
    for name in COMPONENTS:
        path = root / name
        if not path.is_file() or not (size := path.stat().st_size):
            raise ValueError(f"Missing or empty database component {name}")
        files[name] = size
    return files


def _check_space(root):
    # A partial archive is sparse. Only its allocated blocks, and the files
    # already extracted into this volume, count toward the original estimate.
    names = [*COMPONENTS, *(f"{name}.tar.gz" for name in ASSETS)]
    used = sum(
        path.stat().st_blocks * 512
        for name in names
        if (path := root / name).is_file() and not path.is_symlink()
    )
    if shutil.disk_usage(root).free + used < 940 * 10**9:
        raise OSError("Insufficient storage for local MSA databases")


def verify(root):
    saved = json.loads((root / MANIFEST).read_text())
    if not isinstance(saved, dict) or saved.get("version") != VERSION:
        raise ValueError("Use a separate volume for a different database version")
    if saved.get("files") != _files(root):
        raise ValueError("Local database components differ from the manifest")
    return saved


def setup(root):
    manifest = root / MANIFEST
    if manifest.is_file():
        verify(root)
        return
    _check_space(root)
    # Download independent archives concurrently. Extract in order because
    # the taxonomy update replaces files in the UniRef database.
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {
            name: pool.submit(download, root, name)
            for name in ASSETS
            if not (root / f".{name}.ready").is_file()
        }
        for name, task in pending.items():
            path = task.result()
            print("Extracting", name, flush=True)
            with (
                _reader(path) as source,
                tarfile.open(fileobj=source, mode="r|", bufsize=2**20) as tar,
            ):
                tar.extractall(root, filter="data")
            (root / f".{name}.ready").touch()
            path.unlink()
    files = _files(root)
    temp = root / f"{MANIFEST}.tmp"
    temp.write_text(json.dumps({"version": VERSION, "files": files}, sort_keys=True))
    temp.replace(manifest)


def _reader(path):
    try:
        import rapidgzip
    except ImportError:
        return gzip.open(path, "rb")
    return rapidgzip.open(str(path), parallelization=min(16, len(os.sched_getaffinity(0))))


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    with (directory / ".setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        setup(directory)
