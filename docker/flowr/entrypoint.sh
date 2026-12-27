#!/bin/sh
set -eu
unset CONDA_PREFIX AMBERHOME OPENMM_PLUGIN_DIR PYTHONPATH
export PATH=/opt/flowr/env/bin:/usr/local/bin:/usr/bin:/bin
export FLOWR_DEVICE=cuda:0 WANDB_MODE=disabled HF_HUB_OFFLINE=1
exec /opt/flowr/env/bin/python -I /opt/leadopt/src/leadopt/adapters/flowr_worker.py "$@"
