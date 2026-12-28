"""Validate the isolated model's image layer and its import probe."""

from pathlib import Path


def test_rdkit_graphics_libraries_are_available_only_to_the_worker():
    directory = Path(__file__).resolve().parents[2] / "docker" / "flowr"
    dockerfile = (directory / "Dockerfile").read_text()
    wrapper = (directory / "entrypoint.sh").read_text()
    for library in ("libXrender.so.1", "libXext.so.6", "libX11.so.6", "libxcb.so.1"):
        assert dockerfile.index(library) < dockerfile.index("RUN leadopt-flowr --verify-install")
    assert "LD_LIBRARY_PATH=/opt/flowr/x11" in wrapper
    assert "LD_LIBRARY_PATH=/opt/conda/" not in wrapper


def test_torch_cache_does_not_require_the_host_uid_to_exist_in_passwd(tmp_path):
    import os
    import subprocess

    entrypoint = Path(__file__).resolve().parents[2] / "docker/flowr/entrypoint.sh"
    wrapper = entrypoint.read_text().split("exec /opt/flowr/env/bin/python", 1)[0]
    test = (
        wrapper
        + 'test -n "${USER:-}" && test -n "${LOGNAME:-}" && test -w "${TORCHINDUCTOR_CACHE_DIR:-/nonexistent}"'
    )
    probe = subprocess.run(
        ["/bin/sh", "-c", test], check=False, env={"PATH": os.defpath, "TMPDIR": str(tmp_path)}
    )
    assert probe.returncode == 0
