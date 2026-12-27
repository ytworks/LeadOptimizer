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
