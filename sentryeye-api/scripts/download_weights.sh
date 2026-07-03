#!/usr/bin/env bash
# Downloads production model weights from GitHub Releases during Docker/Render builds.
set -euo pipefail

RELEASE_TAG="${WEIGHTS_RELEASE_TAG:-v1.0.0-weights}"
REPO="${WEIGHTS_REPO:-calmcode47/image-detector-api}"
BASE_URL="https://github.com/${REPO}/releases/download/${RELEASE_TAG}"
WEIGHTS_DIR="${1:-weights}"
AUTH_HEADER=()

if [[ -n "${GITHUB_TOKEN:-}" ]]; then
  AUTH_HEADER=(-H "Authorization: Bearer ${GITHUB_TOKEN}")
fi

mkdir -p "${WEIGHTS_DIR}"

download_if_missing() {
  local filename="$1"
  local dest="${WEIGHTS_DIR}/${filename}"
  if [[ -f "${dest}" ]] && [[ -s "${dest}" ]]; then
    echo "✓ ${filename} already present"
    return 0
  fi
  echo "↓ Downloading ${filename} from release ${RELEASE_TAG}..."
  curl -fsSL --retry 3 --retry-delay 5 \
    "${AUTH_HEADER[@]}" \
    -o "${dest}" "${BASE_URL}/${filename}"
  echo "✓ ${filename} downloaded ($(du -h "${dest}" | cut -f1))"
}

download_if_missing "detector_v4_best.pth"
download_if_missing "calibration.json"
