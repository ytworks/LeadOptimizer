# syntax=docker/dockerfile:1
ARG BASE_IMAGE=leadopt:dev-gpu
# Keep the CUDA 12 PyTorch wheel, Triton and NumPy 1.x out of the cuFEP and
# LeadOptimizer environments. The lock targets CPython 3.11 on Linux x86_64.
FROM python:3.11-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254 AS boltz-tools
RUN pip install --no-cache-dir uv==0.8.22

FROM boltz-tools AS boltz-runtime
COPY docker/boltz2/boltz.lock /tmp/boltz.lock
ENV UV_PYTHON_INSTALL_DIR=/opt/boltz-python
RUN uv python install 3.11.13 && uv venv --managed-python --python 3.11.13 /opt/boltz \
    && uv pip install --no-cache --python /opt/boltz/bin/python --require-hashes -r /tmp/boltz.lock \
    && /opt/boltz/bin/boltz --help

FROM boltz-tools AS boltz-weights
WORKDIR /opt/boltz-cache
COPY --from=weights /boltz2_aff.ckpt /boltz2_conf.ckpt /mols.tar ./
# Never import an existing directory of unverified pickled molecules.
RUN --mount=type=bind,source=src/leadopt/adapters/boltz_worker.py,target=/tmp/worker.py \
    python -I /tmp/worker.py --prepare-cache && chmod -R a+rX /opt/boltz-cache

FROM ${BASE_IMAGE}
USER root
# Triton compiles its CUDA driver module at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*
COPY --link --from=boltz-runtime /opt/boltz-python /opt/boltz-python
COPY --link --from=boltz-runtime /opt/boltz /opt/boltz
COPY --link --from=boltz-weights /opt/boltz-cache /opt/boltz-cache
COPY --chmod=755 docker/boltz2/entrypoint.sh /usr/local/bin/leadopt-boltz2
# MMseqs2 Release 18, matching the prebuilt ColabFold databases. Keep the
# search-only environment separate from both Boltz and LeadOptimizer.
ADD --checksum=sha256:bd9b0234da5949ad528d5b5f9ea4cda9c1e23dce14b46c0791d4d919a76e61ce https://github.com/soedinglab/MMseqs2/releases/download/18-8cc5c/mmseqs-linux-avx2.tar.gz /tmp/mmseqs.tar.gz
COPY docker/boltz2/msa.lock /tmp/msa.lock
RUN tar -xzf /tmp/mmseqs.tar.gz -C /usr/local/bin --strip-components=2 mmseqs/bin/mmseqs \
 && mmseqs version && rm /tmp/mmseqs.tar.gz \
 && uv venv --python /usr/bin/python3.12 /opt/msa \
 && uv pip install --python /opt/msa/bin/python --require-hashes -r /tmp/msa.lock \
 && ln -s /opt/msa/bin/colabfold_search /usr/local/bin/colabfold_search \
 && colabfold_search --help
WORKDIR /work
USER 1000:1000
# Exercise Numba's import-time cache as a non-root user. Do not bake a cache
# owned by the build UID into the image used by other numerical UIDs.
RUN --mount=type=tmpfs,target=/tmp /opt/boltz/bin/boltz --help && leadopt-boltz2 --verify-install
