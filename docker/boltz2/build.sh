#!/usr/bin/env bash
# Build a local GPU image. BOLTZ_CACHE, if supplied, is read-only input.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ -n ${BOLTZ_CACHE:-} ]]; then
  weights=$(cd "$BOLTZ_CACHE" && pwd)
else
  weights=$(mktemp -d)
  trap 'rm -rf "$weights"' EXIT
  for name in boltz2_conf.ckpt boltz2_aff.ckpt mols.tar; do
    curl --fail --silent --show-error --location --retry 3 --proto '=https' \
      "https://huggingface.co/boltz-community/boltz-2/resolve/main/$name" --output "$weights/$name"
  done
fi
docker build --platform linux/amd64 --build-context "weights=$weights" \
  --build-arg "BASE_IMAGE=${BASE_IMAGE:-leadopt:dev-gpu}" \
  --label "org.opencontainers.image.revision=$(git rev-parse HEAD)" \
  -f docker/boltz2/Dockerfile -t "${IMAGE:-leadopt:dev-boltz2}" .
