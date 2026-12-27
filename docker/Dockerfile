# syntax=docker/dockerfile:1
# scripts/build-docker.sh supplies the pinned cuFEP base, FastMapper and BioIsosterHopping.
ARG CUFEP_IMAGE=leadopt-cufep:d2fe912b2a01
FROM ${CUFEP_IMAGE} AS md
FROM ghcr.io/ytworks/ankyra@sha256:276b1b295179a96cc494d8a6c634ea96306e29d41d42f9c801454952d7a85400 AS python_env
USER root
HEALTHCHECK NONE
WORKDIR /opt/leadopt
# Keep ankyra's venv and its /src editable source completely intact.
ENV UV_PROJECT_ENVIRONMENT=/opt/leadopt/env UV_COMPILE_BYTECODE=0 \
    PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HOME=/home/leadopt \
    RDK_USE_LEGACY_STEREO_PERCEPTION=1
COPY --from=ghcr.io/astral-sh/uv:0.12.23@sha256:61d393e44e249f2e4b526b6c7ddcecce245946826e608e11c93ad4f5bba55b21 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project \
 && mkdir -p /home/leadopt /licenses /work && chmod 1777 /home/leadopt /work \
 && cp /src/LICENSE /licenses/ankyra-LICENSE && cp LICENSE /licenses/leadopt-LICENSE
COPY --from=mapper_src /src/fastmapper ./mapper/fastmapper
COPY --from=mapper_src /LICENSE /licenses/FastMapper-LICENSE
COPY --from=biohop_src /src/biohop ./biohop/src/biohop
COPY --from=biohop_src /LICENSE /licenses/BioIsosterHopping-LICENSE
RUN printf '%s\n' /opt/leadopt/src /opt/leadopt/mapper /opt/leadopt/biohop/src > env/lib/python3.12/site-packages/leadopt.pth \
 && env/bin/python -I -c 'from biohop.catalog import Catalog; from biohop.generate import select; db=Catalog(); db.validate(); assert len(list(select(db))) == 239 and len(list(select(db, extended=True, reverse=True))) == 528' \
 && printf '%s\n' '#!/bin/sh' 'exec /opt/leadopt/env/bin/python -I -m leadopt.cli "$@"' > /usr/local/bin/leadopt \
 && printf '%s\n' '#!/bin/sh' 'unset CONDA_PREFIX AMBERHOME OPENMM_PLUGIN_DIR PYTHONPATH' \
    'export PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin:/opt/micromamba/envs/ud2/bin' \
    'exec /opt/venv/bin/python "$@"' > /usr/local/bin/ankyra-python \
 && chmod 755 /usr/local/bin/leadopt /usr/local/bin/ankyra-python
COPY docker/dependencies.lock.json ./docker/
ENTRYPOINT ["/usr/local/bin/leadopt"]
CMD ["--help"]

FROM python_env AS tools
COPY examples ./examples
COPY src ./src
RUN leadopt schema --config examples/leadopt.example.yaml --json >/dev/null \
 && env/bin/python -I -c 'from leadopt.chemistry.biohop import catalog_report; from leadopt.config import Config; catalog_report(Config(biohop={"enabled": True}))' \
 && env/bin/python -c 'import fastmapper, rdkit; assert fastmapper.__version__ == "0.2.2" and rdkit.__version__ == "2026.09.3"' \
 && ankyra-python -I -c 'import ankyra'
USER 1000:1000
WORKDIR /work

FROM python_env AS gpu
USER root
# Retain cuFEP's forward compatibility libraries on CUDA 13.x drivers.
COPY --from=md /usr/local/cuda-13.4/ /usr/local/cuda-13.4/
RUN ln -s /usr/local/cuda-13.4 /usr/local/cuda \
 && printf '%s\n' /usr/local/cuda-13.4/compat /usr/local/cuda/lib64 > /etc/ld.so.conf.d/cuda.conf \
 && ldconfig
COPY --from=md /opt/conda/envs/cufep /opt/conda/envs/cufep
COPY --from=md /opt/cufep /opt/cufep
COPY --from=md /licenses /licenses
ENV PATH=/opt/conda/envs/cufep/bin:${PATH} \
    CUFEP_DATA=/opt/cufep CONDA_PREFIX=/opt/conda/envs/cufep \
    AMBERHOME=/opt/conda/envs/cufep OPENMM_PLUGIN_DIR=/opt/conda/envs/cufep/lib/plugins \
    MPLBACKEND=Agg \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
RUN printf '%s\n' /opt/leadopt/mapper > "$CONDA_PREFIX/lib/python3.12/site-packages/fastmapper.pth" \
 && printf '%s\n' '#!/bin/sh' 'exec /opt/conda/envs/cufep/bin/python -m fastmapper.fep "$@"' > /usr/local/bin/fastmapper-fep \
 && chmod 755 /usr/local/bin/fastmapper-fep \
 && ln -s "$CONDA_PREFIX/bin/python" /usr/local/bin/cufep-python \
 && test "$(cat /licenses/cuPotential-COMMIT)" = "92c0a4f298c44a612e984cd0143cce025c6406dc" \
 && HOME=/tmp/check cufep-python -c 'from fastmapper.fep import _check_environment; _check_environment("cufep")' \
 && HOME=/tmp/check fastmapper-fep --help >/dev/null
COPY docker/patch_ud2_sdf.py docker/check_ud2_sdf.py ./docker/
RUN /opt/micromamba/envs/ud2/bin/python docker/patch_ud2_sdf.py \
 && /opt/micromamba/envs/ud2/bin/python docker/check_ud2_sdf.py
COPY examples ./examples
COPY src ./src
RUN leadopt schema --config examples/leadopt.example.yaml --json >/dev/null \
 && env/bin/python -I -c 'from leadopt.chemistry.biohop import catalog_report; from leadopt.config import Config; catalog_report(Config(biohop={"enabled": True}))' \
 && env/bin/python -c 'from leadopt.adapters import native; import rdkit; assert rdkit.__version__ == "2026.09.3"' \
 && ankyra-python -I -c 'import ankyra'
WORKDIR /work
LABEL org.opencontainers.image.title="LeadOptimizer" org.opencontainers.image.source="https://github.com/ytworks/LeadOptimizer" org.opencontainers.image.licenses="NOASSERTION"
# Let the caller's UID create its own caches, after the root-only import probes.
ENV MPLCONFIGDIR=/tmp/leadopt-matplotlib XDG_CACHE_HOME=/tmp/leadopt-cache
USER 1000:1000
