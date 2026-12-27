# Local test layer only. The production image and its entrypoint stay unchanged.
ARG BASE_IMAGE=leadopt:dev-gpu
FROM ${BASE_IMAGE}
USER root
WORKDIR /opt/leadopt
# Use the base image's own lock. Keep the installed runtime and its mapper .pth.
RUN uv sync --locked --only-group dev --inexact --no-install-project --no-install-package ruff \
 && env/bin/python -I -c 'import pytest; from leadopt.adapters import native'
COPY tests/fixtures/tyk2/ligands.sdf tests/fixtures/tyk2/
COPY docker/flowr/build.sh docker/flowr/
COPY tests/integration/test_docking_replay.py tests/integration/test_replay*.py tests/integration/test_tyk2_bridge.py tests/integration/
COPY tests/contracts/test_flowr_worker.py tests/contracts/
USER 1000:1000
RUN --network=none env/bin/python -m pytest -q -p no:cacheprovider tests
ENTRYPOINT ["/opt/leadopt/env/bin/python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
