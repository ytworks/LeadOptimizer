"""Exercise provisioning and interrupted S3 transfers without downloading databases."""

import hashlib
import importlib.util
import io
import json
import tarfile
import threading
from http.client import IncompleteRead
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest


@pytest.fixture
def setup_db(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "src/leadopt/adapters/boltz_database.py"
    spec = importlib.util.spec_from_file_location("setup_db", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module._Transfers, "backoff", lambda self, attempt: None)
    monkeypatch.setattr(module.urllib.request, "urlopen", pytest.fail)
    return module


@pytest.mark.parametrize("partial", [True, False])
def test_disk_space_check_rejects_a_nearly_full_volume(setup_db, monkeypatch, tmp_path, partial):
    if partial:
        (tmp_path / "uniref30_2302.db.parts").mkdir()
    monkeypatch.setattr(setup_db.shutil, "disk_usage", lambda _: SimpleNamespace(free=1024))
    monkeypatch.setattr(setup_db, "download", lambda *_: pytest.fail("Started a download"))
    with pytest.raises(OSError, match="Insufficient storage"):
        setup_db.setup(tmp_path)


def test_space_check_counts_durable_bytes_but_not_sparse_holes(setup_db, monkeypatch, tmp_path):
    path = tmp_path / "uniref30_2302.db.tar.gz"
    with path.open("wb") as stream:
        stream.write(b"x" * 65536)
        stream.truncate(10**6)
    needed = 940 * 10**9 - path.stat().st_blocks * 512
    monkeypatch.setattr(setup_db.shutil, "disk_usage", lambda _: SimpleNamespace(free=needed))
    setup_db._check_space(tmp_path)
    needed -= 1
    with pytest.raises(OSError, match="Insufficient storage"):
        setup_db._check_space(tmp_path)


def test_resume_counts_only_allocated_database_and_transfer_blocks(setup_db, monkeypatch, tmp_path):
    parts = tmp_path / "uniref30_2302.db.parts"
    parts.mkdir()
    paths = [parts / "0", tmp_path / "uniref30_2302_db_taxonomy", tmp_path / "uniref30_2302_db_h"]
    for path in paths:
        path.write_bytes(b"x" * 65536)
    (tmp_path / "other").write_bytes(b"y" * 65536)
    (tmp_path / "uniref30_2302_db_seq").symlink_to(tmp_path / "other")
    (tmp_path / "uniref30_2302_db_mapping").hardlink_to(paths[1])
    needed = 940 * 10**9 - sum(p.stat().st_blocks * 512 for p in [parts, *paths])
    monkeypatch.setattr(setup_db.shutil, "disk_usage", lambda _: SimpleNamespace(free=needed))
    setup_db._check_space(tmp_path)
    needed -= 1
    with pytest.raises(OSError, match="Insufficient storage"):
        setup_db._check_space(tmp_path)


@pytest.fixture
def installed(setup_db, monkeypatch, tmp_path):
    sizes = {}
    for prefix in ("uniref30_2302_db", "colabfold_envdb_202108_db"):
        for suffix in ("", "_seq", "_aln", "_h", "_seq_h"):
            for extension in ("", ".index", ".dbtype"):
                sizes[prefix + suffix + extension] = 4
        sizes[prefix + ".lookup"] = 4
        sizes[prefix + ".GPU_READY"] = 0
    sizes.update(uniref30_2302_db_mapping=4, uniref30_2302_db_taxonomy=4)
    assert set(setup_db.COMPONENTS) == set(sizes)
    monkeypatch.setattr(setup_db, "COMPONENTS", sizes)

    def archive(root, name, *_):
        path = root / f"{name}.tar.gz"
        markers = root / f"{name}.parts"
        markers.mkdir()
        (markers / "0").write_bytes(b"verified")
        with tarfile.open(path, "w:gz") as tar:
            for component, size in sizes.items():
                source = component.split("_db")[0] + ".db"
                if component.endswith(("_mapping", "_taxonomy")):
                    source = "uniref30_2302_newtaxonomy"
                if source == name:
                    info = tarfile.TarInfo(component)
                    info.size = size
                    info.mode = 0o600
                    tar.addfile(info, io.BytesIO(b"data"))
        return path

    monkeypatch.setattr(setup_db.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**12))
    monkeypatch.setattr(setup_db, "download", archive)
    setup_db.setup(tmp_path)
    monkeypatch.setattr(setup_db, "download", lambda *_: pytest.fail("Downloaded again"))
    return tmp_path / setup_db.MANIFEST


def test_manifest_allows_offline_reuse_only_at_the_same_version(setup_db, installed):
    content = installed.read_bytes()
    assert not list(installed.parent.glob("*.tar.gz"))
    assert not list(installed.parent.glob("*.parts"))
    setup_db.setup(installed.parent)
    assert installed.read_bytes() == content
    data = json.loads(content)
    assert len(data["files"]) == 36
    assert data["files"]["uniref30_2302_db.GPU_READY"] == 0
    assert all((installed.parent / name).stat().st_mode & 0o004 for name in data["files"])
    data["version"]["mmseqs"] = "different"
    installed.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="different database version"):
        setup_db.setup(installed.parent)


@pytest.mark.parametrize("component", ["database", "manifest"])
def test_incomplete_local_install_cannot_appear_ready(setup_db, installed, component):
    if component == "database":
        (installed.parent / "colabfold_envdb_202108_db_seq.index").write_bytes(b"x")
    else:
        data = json.loads(installed.read_text())
        data["files"] = {}
        installed.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="database components"):
        setup_db.setup(installed.parent)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    "name",
    [
        "uniref30_2302_db_taxonomy",
        "uniref30_2302_db_mapping",
        "uniref30_2302_db_h",
        "colabfold_envdb_202108_db_seq_h.index",
        "colabfold_envdb_202108_db.lookup",
        "colabfold_envdb_202108_db.GPU_READY",
    ],
)
def test_verify_checks_all_files_even_with_legacy_manifest(setup_db, installed, name, legacy):
    saved = json.loads(installed.read_text())
    if legacy:
        saved["files"] = {
            prefix + suffix + ext: 4
            for prefix in ("uniref30_2302_db", "colabfold_envdb_202108_db")
            for suffix in ("", "_seq", "_aln")
            for ext in ("", ".index", ".dbtype")
        }
        installed.write_text(json.dumps(saved))
    before = installed.read_bytes()
    assert setup_db.verify(installed.parent) == saved
    assert installed.read_bytes() == before
    path = installed.parent / name
    path.write_bytes(b"!")
    with pytest.raises(ValueError, match="database components"):
        setup_db.verify(installed.parent)
    path.unlink()
    with pytest.raises(ValueError, match="database components"):
        setup_db.verify(installed.parent)


def _md5(data):
    return hashlib.md5(data, usedforsecurity=False)


def _asset(module, data, width):
    parts = [_md5(data[i : i + width]).digest() for i in range(0, len(data), width)]
    etag = f"{_md5(b''.join(parts)).hexdigest()}-{len(parts)}"
    module.ASSETS["example"] = len(data), etag
    return etag


def _server(payload, etag, calls):
    def get(request, timeout):
        assert request.get_header("If-match") == f'"{etag}"'
        requested = request.get_header("Range").removeprefix("bytes=")
        start, end = map(int, requested.split("-"))
        calls.append(start)
        stream = io.BytesIO(payload[start : end + 1])
        stream.status = 206
        stream.headers = {"Content-Range": f"bytes {requested}/{len(payload)}"}
        return stream

    return get


def test_failed_checksum_can_recover_on_next_invocation(setup_db, monkeypatch, tmp_path):
    etag = _asset(setup_db, b"good", 4)
    monkeypatch.setattr(setup_db.urllib.request, "urlopen", _server(b"bad!", etag, []))
    with pytest.raises(ValueError, match="Invalid multipart digest"):
        setup_db.download(tmp_path, "example")
    monkeypatch.setattr(setup_db.urllib.request, "urlopen", _server(b"good", etag, []))
    assert setup_db.download(tmp_path, "example").read_bytes() == b"good"


def test_wrong_range_is_rejected_before_the_part_is_marked(setup_db, monkeypatch, tmp_path):
    etag = _asset(setup_db, b"good", 4)

    def get(request, timeout):
        stream = _server(b"good", etag, [])(request, timeout)
        stream.headers["Content-Range"] = "bytes 1-3/4"
        return stream

    monkeypatch.setattr(setup_db.urllib.request, "urlopen", get)
    with pytest.raises(ValueError, match="range"):
        setup_db.download(tmp_path, "example")
    assert not (tmp_path / "example.parts/0").exists()


def test_interrupted_http_response_is_retried(setup_db, monkeypatch, tmp_path):
    etag = _asset(setup_db, b"good", 4)
    responses = iter([IncompleteRead(b"go"), _server(b"good", etag, [])])

    def get(request, timeout):
        reply = next(responses)
        if isinstance(reply, Exception):
            raise reply
        return reply(request, timeout)

    monkeypatch.setattr(setup_db.urllib.request, "urlopen", get)
    assert setup_db.download(tmp_path, "example").read_bytes() == b"good"


def test_resume_uses_only_verified_parts(setup_db, monkeypatch, tmp_path):
    setup_db.PART = 8
    data = b"abcdefghijklmn"
    etag = _asset(setup_db, data, 4)
    calls = []
    monkeypatch.setattr(setup_db.urllib.request, "urlopen", _server(data, etag, calls))
    (tmp_path / "example.tar.gz").write_bytes(b"abcdBAD!ijkl")
    parts = tmp_path / "example.parts"
    parts.mkdir()
    (parts / "0").write_bytes(_md5(b"abcd").digest())
    (parts / "1").write_bytes(_md5(b"efgh").digest())
    assert setup_db.download(tmp_path, "example").read_bytes() == data
    assert sorted(calls) == [4, 8, 12]


@pytest.mark.parametrize("code", [403, 404, 412, 429, 500, 503])
def test_only_retry_transient_http_errors(setup_db, monkeypatch, tmp_path, code):
    etag = _asset(setup_db, b"good", 4)
    calls = []

    def fetch(request, timeout):
        calls.append(request)
        if len(calls) == 1:
            raise HTTPError(request.full_url, code, "HTTP error", {}, None)
        return _server(b"good", etag, [])(request, timeout)

    monkeypatch.setattr(setup_db.urllib.request, "urlopen", fetch)
    if code in (429, 500, 503):
        assert setup_db.download(tmp_path, "example").read_bytes() == b"good"
        assert len(calls) == 2
    else:
        with pytest.raises(HTTPError) as failure:
            setup_db.download(tmp_path, "example")
        assert failure.value.code == code and len(calls) == 1
        assert not (tmp_path / "example.parts/0").exists()


@pytest.mark.parametrize("stalled", [False, True])
def test_short_write_finishes_locally_before_marking_the_part(
    setup_db, monkeypatch, tmp_path, stalled
):
    etag = _asset(setup_db, b"data", 4)
    calls = []
    monkeypatch.setattr(setup_db.urllib.request, "urlopen", _server(b"data", etag, calls))
    write = setup_db.os.pwrite
    offsets = []

    def partial(fd, data, offset):
        offsets.append(offset)
        if stalled and offset:
            return 0
        return write(fd, data[:2], offset)

    monkeypatch.setattr(setup_db.os, "pwrite", partial)
    marker = tmp_path / "example.parts/0"
    if stalled:
        with pytest.raises(OSError, match="archive write"):
            setup_db.download(tmp_path, "example")
        assert not marker.exists()
    else:
        assert setup_db.download(tmp_path, "example").read_bytes() == b"data"
        assert marker.read_bytes() == _md5(b"data").digest()
    assert calls == [0] and offsets == [0, 2]


@pytest.mark.parametrize("failing", [0, 1])
def test_worker_failure_cancels_other_archive_and_queued_downloads(
    setup_db, monkeypatch, tmp_path, failing
):
    # Rendezvous makes the failing archive deterministic regardless of scheduling.
    names = list(setup_db.ASSETS)
    entered = threading.Barrier(2)
    started = []

    def download(root, name, transfers):
        started.append(name)
        if name == names[2]:
            pytest.fail("Started a queued archive")
        entered.wait()
        if name == names[failing]:
            raise ValueError("first archive failure")
        transfers.stopped.wait()
        transfers.check()

    monkeypatch.setattr(setup_db.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**12))
    monkeypatch.setattr(setup_db, "download", download)
    with pytest.raises(ValueError, match="first archive failure"):
        setup_db.setup(tmp_path)
    assert sorted(started) == sorted(names[:2])


def test_extraction_failure_interrupts_other_parts_and_keeps_resume_data(
    setup_db, monkeypatch, tmp_path
):
    monkeypatch.setattr(setup_db.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**12))
    monkeypatch.setattr(setup_db._Transfers, "backoff", lambda self, _: self.stopped.wait())
    monkeypatch.setattr(setup_db, "_reader", lambda path: setup_db.gzip.open(path, "rb"))
    setup_db.ASSETS.clear()
    _asset(setup_db, b"data", 4)
    setup_db.ASSETS["other"] = setup_db.ASSETS["example"]
    setup_db.ASSETS["last"] = setup_db.ASSETS["example"]
    etag = setup_db.ASSETS["example"][1]
    fetching = threading.Event()
    attempts = []

    def fetch(request, timeout):
        if "example.tar.gz" in request.full_url:
            fetching.wait()
            return _server(b"data", etag, [])(request, timeout)
        attempts.append(request.full_url)
        fetching.set()
        raise IncompleteRead(b"da")

    monkeypatch.setattr(setup_db.urllib.request, "urlopen", fetch)
    with pytest.raises(OSError, match="Not a gzipped file"):
        setup_db.setup(tmp_path)
    assert (tmp_path / "example.parts/0").read_bytes() == _md5(b"data").digest()
    assert not (tmp_path / ".example.ready").exists()
    assert not (tmp_path / setup_db.MANIFEST).exists()
    assert 1 <= len(attempts) <= 2 and len(set(attempts)) == len(attempts)


def test_ready_archive_cleanup_on_restart(setup_db, installed):
    root = installed.parent
    name = next(iter(setup_db.ASSETS))
    parts = root / f"{name}.parts"
    parts.mkdir(exist_ok=True)
    (parts / "0").write_bytes(b"verified")
    path = root / f"{name}.tar.gz"
    path.write_bytes(b"old")
    installed.unlink()
    setup_db.setup(root)
    assert installed.exists() and not parts.exists() and not path.exists()


def test_failed_repair_does_not_leave_a_stale_verification_marker(setup_db, monkeypatch, tmp_path):
    etag = _asset(setup_db, b"data", 4)
    (tmp_path / "example.tar.gz").write_bytes(b"bad!")
    parts = tmp_path / "example.parts"
    parts.mkdir()
    (parts / "0").write_bytes(_md5(b"data").digest())
    monkeypatch.setattr(setup_db.urllib.request, "urlopen", _server(b"data", etag, []))
    monkeypatch.setattr(setup_db.os, "pwrite", lambda *_: 0)
    with pytest.raises(OSError, match="archive write"):
        setup_db.download(tmp_path, "example")
    assert not (parts / "0").exists()


def test_later_part_failure_interrupts_retry_before_ordered_checksum(
    setup_db, monkeypatch, tmp_path
):
    setup_db.PART = 8
    _asset(setup_db, b"12345678", 4)
    first_attempt = threading.Event()
    requests = []

    def fetch(request, timeout):
        header = request.get_header("Range")
        requests.append(header)
        if header == "bytes=0-3":
            first_attempt.set()
            raise IncompleteRead(b"1")
        first_attempt.wait()
        raise HTTPError(request.full_url, 412, "changed", {}, None)

    monkeypatch.setattr(setup_db._Transfers, "backoff", lambda self, _: self.stopped.wait())
    monkeypatch.setattr(setup_db.urllib.request, "urlopen", fetch)
    with pytest.raises(HTTPError, match="412"):
        setup_db.download(tmp_path, "example")
    assert sorted(requests) == ["bytes=0-3", "bytes=4-7"]
