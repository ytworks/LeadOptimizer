# syntax=docker/dockerfile:1
ARG BASE_IMAGE=leadopt:dev-gpu
FROM ${BASE_IMAGE}
USER root
WORKDIR /opt/flowr/src
COPY --from=flowr_src /pyproject.toml /uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    HOME=/root UV_PROJECT_ENVIRONMENT=/opt/flowr/env UV_HTTP_TIMEOUT=300 \
      uv sync --locked --extra gpu --no-install-project --python /opt/leadopt/env/bin/python \
 && printf '%s\n' /opt/flowr/src > /opt/flowr/env/lib/python3.12/site-packages/flowr.pth
COPY --from=flowr_src /flowr ./flowr
COPY --from=flowr_src /posebusters ./posebusters
COPY --from=flowr_src /LICENSE /licenses/FLOWR.ROOT-LICENSE
COPY --from=flowr_src /REVISION /opt/flowr/REVISION
COPY --from=weights /flowr_root_base_spindr.ckpt /opt/flowr/
COPY --chmod=755 docker/flowr/entrypoint.sh /usr/local/bin/leadopt-flowr
# ProLIF imports RDKit Draw even for headless inference. Expose only X11
# libraries from the pinned base so CUDA, Python and libstdc++ stay isolated.
RUN mkdir /opt/flowr/x11 && cd /opt/conda/envs/cufep/lib && for lib in \
        libXrender.so.1 libXext.so.6 libX11.so.6 libxcb.so.1 libXau.so.6 libXdmcp.so.6 ; do \
      test -s "$lib" && ln -s "$PWD/$lib" /opt/flowr/x11/ || exit 1 ; \
    done
# Match the worker, lock and orchestrator from the same GPU base image.
RUN leadopt-flowr --verify-install
WORKDIR /work
USER 1000:1000
