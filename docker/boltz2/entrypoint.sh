#!/bin/sh
set -eu
unset CONDA_PREFIX AMBERHOME OPENMM_PLUGIN_DIR PYTHONPATH
export PATH=/opt/boltz/bin:/usr/local/bin:/usr/bin:/bin
# The container can run under a numerical UID without a passwd entry.
export USER=leadopt LOGNAME=leadopt HOME="${TMPDIR:-/tmp}/leadopt-boltz-$(id -u)"
mkdir -p -m 700 "$HOME"
export XDG_CACHE_HOME="$HOME/.cache" NUMBA_CACHE_DIR="$HOME/numba" MPLCONFIGDIR="$HOME/matplotlib"
export HF_HUB_OFFLINE=1 PYTHONHASHSEED=0
exec /opt/boltz/bin/python -I /opt/leadopt/src/leadopt/adapters/boltz_worker.py "$@"
