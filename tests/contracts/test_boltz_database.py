"""Exercise provisioning and interrupted S3 transfers without downloading databases."""

import hashlib
import importlib.util
import io
import json
import tarfile
from http.client import IncompleteRead
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def setup_db(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "src/leadopt/adapters/boltz_database.py"
    spec = importlib.util.spec_from_file_location("setup_db", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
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


@pytest.fixture
def installed(setup_db, monkeypatch, tmp_path):
    def archive(root, name):
        path = root / f"{name}.tar.gz"
        with tarfile.open(path, "w:gz") as tar:
            if name.endswith(".db"):
                for suffix in ("", "_seq", "_aln"):
                    for extension in ("", ".index", ".dbtype"):
                        info = tarfile.TarInfo(name[:-3] + "_db" + suffix + extension)
                        info.size = 4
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
    setup_db.setup(installed.parent)
    assert installed.read_bytes() == content
    data = json.loads(content)
    assert len(data["files"]) == 18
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
