#!/usr/bin/env bash
# Build from pinned Git revisions. No host Python, private package index or Docker-in-Docker.
set -euo pipefail
cd "$(dirname "$0")/.."
target=${TARGET:-gpu}
case "$target" in tools|gpu) ;; *) echo "TARGET must be tools or gpu" >&2; exit 2;; esac
source_dir=$(mktemp -d)
trap 'rm -rf "$source_dir"' EXIT
checkout() {
  local name=$1 sha=$2 dir="$source_dir/$1"
  git init -q "$dir"
  git -C "$dir" fetch -q --depth=1 "https://github.com/ytworks/$name.git" "$sha"
  git -C "$dir" checkout -q --detach FETCH_HEAD
  test "$(git -C "$dir" rev-parse HEAD)" = "$sha"
}
checkout FastMapper 8aa244f228a5b3fa1554ddca71122afa368fbba2
checkout BioIsosterHopping 090a0ba2aac4fd64eddb711875aa22141a00845c
md_image=leadopt-cufep:d2fe912b2a01
if [[ "$target" == gpu ]]; then
  checkout cuFEP d2fe912b2a01f69135640e07753b3e1c7ebd88b8
  # Pin both CUDA base layers of the upstream Dockerfile and its micromamba installer.
  sed -e 's|cuda:${CUDA_VERSION}-base-ubuntu24.04 |cuda:13.4.3-base-ubuntu24.04@sha256:2de4aea22e7fab4ea9ba930d31b633d66774fb28f8e49e516439e4fba4c40adc |' \
      -e 's|cuda:${CUDA_VERSION}-devel-ubuntu24.04 |cuda:13.4.3-devel-ubuntu24.04@sha256:cd530dd9b42a4866c2480b21cad7db0ff7b9c5b48c36455e7284328922963367 |' \
      -e 's|linux-64/latest|linux-64/2.10.0|' \
      "$source_dir/cuFEP/docker/Dockerfile" > "$source_dir/Dockerfile.cufep"
  docker build --platform linux/amd64 -f "$source_dir/Dockerfile.cufep" -t "$md_image" "$source_dir/cuFEP"
fi
docker build --platform linux/amd64 --build-context "mapper_src=$source_dir/FastMapper" \
  --build-context "biohop_src=$source_dir/BioIsosterHopping" \
  --build-arg "CUFEP_IMAGE=$md_image" -f docker/Dockerfile --target "$target" \
  --label "org.opencontainers.image.revision=$(git rev-parse HEAD)" -t "${IMAGE:-leadopt:dev-$target}" .
