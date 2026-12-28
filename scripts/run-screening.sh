#!/usr/bin/env bash
# One-time image/database setup without exposing input molecules to a network.
set -euo pipefail
if (( $# < 4 )); then
  echo "Usage: $0 protein.pdb seed.sdf config.yaml results [--resume] [--analysis-extra-hours N]" >&2
  exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
revision=$(git -C "$root" rev-parse --short=12 HEAD)
image=${LEADOPT_GPU_IMAGE:-leadopt:screening-$revision}
volume=${LEADOPT_DB_VOLUME:-leadopt-colabfold-v1}
if [[ ! $volume =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]+$ ]]; then
  echo 'LEADOPT_DB_VOLUME must be a named Docker volume' >&2
  exit 2
fi
for file in "$1" "$2" "$3"; do
  if [[ ! -f $file ]]; then
    echo "Missing input file $file" >&2
    exit 2
  fi
done
protein=$(realpath "$1")
seed=$(realpath "$2")
config=$(realpath "$3")
out=$(realpath -m "$4")
shift 4
if ! docker image inspect "$image" >/dev/null 2>&1; then
  if [[ -n ${LEADOPT_GPU_IMAGE:-} ]]; then
    echo "No local image $image" >&2
    exit 2
  fi
  base=${BASE_IMAGE:-leadopt:base-$revision}
  if [[ -z ${BASE_IMAGE:-} ]]; then
    TARGET=gpu IMAGE="$base" "$root/scripts/build-docker.sh" >&2
  fi
  BASE_IMAGE="$base" IMAGE="$image" "$root/docker/boltz2/build.sh" >&2
fi
# Validate the YAML before incurring the database setup cost. Use only the
# resolved database mount point, never use settings as host shell commands.
uid="$(id -u):$(id -g)"
offline=(--rm --pull=never --network=none --user "$uid" -v "$config:/input/constraints.yaml:ro")
mount=$(docker run "${offline[@]}" --entrypoint /opt/leadopt/env/bin/python "$image" -I -c '
from leadopt.config import load_config
from pathlib import Path
cfg = load_config(Path("/input/constraints.yaml"))
if cfg.boltz2.enabled:
    print(cfg.boltz2.msa_database_dir)')
options=(--gpus all)
for arg in "$@"; do
  if [[ $arg == --dry-run ]]; then
    mount=""
    options=()
  fi
done
if [[ -n $mount ]]; then
  if [[ $mount == *:* || $mount == *$'\n'* ]]; then
    echo 'Invalid container database directory' >&2
    exit 2
  fi
  docker volume create "$volume" >/dev/null
  db=(-v "$volume:/db" --entrypoint /opt/msa/bin/python)
  # Only a missing manifest permits network-enabled provisioning.
  if ! docker run --rm --pull=never --network=none "${db[@]}" "$image" -I -c \
      'from pathlib import Path; raise SystemExit(not Path("/db/LEADOPT_DB.json").is_file())'; then
    docker run --rm --init --pull=never --user 0:0 "${db[@]}" \
      -v "$root/docker/boltz2/database.py:/setup.py:ro" "$image" -I /setup.py /db >&2
  fi
  options+=(-v "$volume:$mount:ro")
fi
mkdir -p "$out"
exec docker run "${offline[@]}" --init --stop-timeout 210 --shm-size=16g "${options[@]}" \
  -v "$protein:/input/target.pdb:ro" -v "$seed:/input/seed.sdf:ro" -v "$out:/results/run01" \
  "$image" run --protein /input/target.pdb --ligand /input/seed.sdf \
  --config /input/constraints.yaml --out /results/run01 --json "$@"
