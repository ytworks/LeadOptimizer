#!/usr/bin/env bash
# One-time image/database setup without exposing input molecules to a network.
set -euo pipefail
if (( $# < 4 )); then
  echo "Usage: $0 protein.pdb seed.sdf config.yaml results [--dry-run] [--resume] [--analysis-extra-hours N]" >&2
  exit 2
fi
image=${LEADOPT_GPU_IMAGE:-}
if [[ -z $image ]]; then
  root=$(cd "$(dirname "$0")/.." && pwd)
  revision=$(git -C "$root" rev-parse --short=12 HEAD)
  image=leadopt:screening-$revision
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
out=$4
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
uid="$(id -u):$(id -g)"
offline=(--rm --pull=never --network=none --user "$uid" -v "$config:/input/constraints.yaml:ro")
options=(--init --stop-timeout 210 --shm-size=16g)
# The CLI validates recovery flags and restricts extra hours to saved CPU analysis.
cpu_only=false
for arg in "$@"; do
  case "$arg" in
    --dry-run|--analysis-extra-hours|--analysis-extra-hours=*) cpu_only=true ;;
  esac
done
mount=""
if [[ $cpu_only == false ]]; then
  options+=(--gpus all)
  # Validate the YAML before provisioning. Keep the original path out of shell code.
  mount=$(docker run "${offline[@]}" --entrypoint /opt/leadopt/env/bin/python "$image" -I -c '
from leadopt.config import load_config
from pathlib import Path
try:
    cfg = load_config(Path("/input/constraints.yaml"))
    if cfg.boltz2.enabled:
        # Reject Docker volume syntax, traversal and shadowing inputs or runtime directories.
        raw = cfg.boltz2.msa_database_dir
        path = Path(raw)
        reserved = "input results opt usr proc sys dev etc bin sbin lib lib64 work home root run var tmp"
        if (
            not raw.isprintable() or ":" in raw or path.anchor != "/" or len(path.parts) == 1
            or ".." in path.parts or path.parts[1] in reserved.split()
        ):
            raise ValueError("Invalid container database directory (boltz2.msa_database_dir)")
        print(path)
except (OSError, ValueError, ImportError) as exc:
    from leadopt.cli import report_error
    raise SystemExit(report_error("run", exc, compact=True))') || {
    code=$?
    # A config error printed its JSON into the substitution. Preserve Docker errors too.
    if [[ -n $mount ]]; then
      printf '%s\n' "$mount"
    fi
    exit "$code"
  }
fi
if [[ -n $mount ]]; then
  volume=${LEADOPT_DB_VOLUME:-leadopt-colabfold-v1}
  if [[ ! $volume =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]+$ ]]; then
    echo 'LEADOPT_DB_VOLUME must be a named Docker volume' >&2
    exit 2
  fi
  docker volume create "$volume" >/dev/null
  db=(--rm --pull=never --entrypoint /opt/msa/bin/python)
  # Only confirmed absence permits network access. Propagate Docker and I/O failures.
  probe=0
  docker run "${db[@]}" --network=none -v "$volume:/db:ro" "$image" -I -c '
from pathlib import Path
try:
    Path("/db/LEADOPT_DB.json").stat()
except FileNotFoundError:
    raise SystemExit(42)' || probe=$?
  if (( probe == 42 )); then
    docker run "${db[@]}" --init --user 0:0 -v "$volume:/db" \
      "$image" -I /opt/leadopt/src/leadopt/adapters/boltz_database.py /db >&2
  elif (( probe != 0 )); then
    exit "$probe"
  fi
  options+=(-v "$volume:$mount:ro")
fi
mkdir -p -- "$out"
out=$(realpath "$out")
exec docker run "${offline[@]}" "${options[@]}" \
  -v "$protein:/input/target.pdb:ro" -v "$seed:/input/seed.sdf:ro" -v "$out:/results/run01" \
  "$image" run --protein /input/target.pdb --ligand /input/seed.sdf \
  --config /input/constraints.yaml --out /results/run01 --json "$@"
