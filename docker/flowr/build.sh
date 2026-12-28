#!/usr/bin/env bash
# Build a private, offline-capable image on top of the ordinary GPU image.
set -euo pipefail
cd "$(dirname "$0")/../.."
revision=739a33c2aab74d074dd24605b9a2e34dc809ae9c
checkpoint=flowr_root_base_spindr.ckpt
digest=78ef9ebe4459df1ce2668685785602a37288594db83d2bb5d970c8bc06e1ce9d
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git init -q "$work/source"
git -C "$work/source" fetch -q --depth 1 https://github.com/jule-c/flowr_root.git "$revision"
git -C "$work/source" checkout -q --detach FETCH_HEAD
git -C "$work/source" rev-parse HEAD > "$work/source/REVISION"
test "$(cat "$work/source/REVISION")" = "$revision"

mkdir "$work/weights"
if [[ -n ${FLOWR_CHECKPOINT:-} ]]; then
  cp "$FLOWR_CHECKPOINT" "$work/weights/$checkpoint"
else
  curl --fail --silent --show-error --location --retry 3 --proto '=https' \
    'https://drive.usercontent.google.com/download?id=16vtd6a-av5lHvuwKFOVoqdY5YlzzvX-a&export=download&confirm=t' \
    --output "$work/weights/$checkpoint"
fi
(
  cd "$work/weights"
  if command -v sha256sum >/dev/null; then
    printf '%s  %s\n' "$digest" "$checkpoint" | sha256sum -c -
  else
    printf '%s  %s\n' "$digest" "$checkpoint" | shasum -a 256 -c -
  fi
)

docker build --platform linux/amd64 --build-context "flowr_src=$work/source" \
  --build-context "weights=$work/weights" --build-arg "BASE_IMAGE=${BASE_IMAGE:-leadopt:dev-gpu}" \
  --label "org.opencontainers.image.revision=$(git rev-parse HEAD)" \
  -f docker/flowr/Dockerfile -t "${IMAGE:-leadopt:dev-flowr}" .
