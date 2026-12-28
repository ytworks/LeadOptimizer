#!/bin/sh
set -eu
unset CONDA_PREFIX AMBERHOME OPENMM_PLUGIN_DIR PYTHONPATH
# docker --user can supply a numeric UID with no /etc/passwd entry.
# Torch asks getpass for a display name even in inference-only runs.
export USER=leadopt LOGNAME=leadopt
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/leadopt-inductor-$(id -u)"
mkdir -p -m 700 "$TORCHINDUCTOR_CACHE_DIR"
export LD_LIBRARY_PATH=/opt/flowr/x11${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=/opt/flowr/env/bin:/usr/local/bin:/usr/bin:/bin
export FLOWR_DEVICE=cuda:0 WANDB_MODE=disabled HF_HUB_OFFLINE=1
exec /opt/flowr/env/bin/python -I /opt/leadopt/src/leadopt/adapters/flowr_worker.py "$@"
