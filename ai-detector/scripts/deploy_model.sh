#!/usr/bin/env bash
# Copy trained weights + calibration to sentryeye-api for inference.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
API_DIR="$(cd "$ROOT/../sentryeye-api" && pwd)"

WEIGHTS="${1:-$ROOT/weights/detector_v4_best.pth}"
CALIB="${2:-$ROOT/weights/calibration.json}"

if [[ ! -f "$WEIGHTS" ]]; then
  echo "❌  Weights not found: $WEIGHTS"
  exit 1
fi

mkdir -p "$API_DIR/weights"
for dest in detector_v4_best.pth model_v3.pt; do
  rm -f "$API_DIR/weights/$dest"
  cp -f "$WEIGHTS" "$API_DIR/weights/$dest"
done
cp -f "$CALIB" "$API_DIR/weights/calibration.json"

echo "✅  Deployed to sentryeye-api/weights/"
echo "    detector_v4_best.pth"
echo "    model_v3.pt (alias)"
echo "    calibration.json"
echo ""
echo "Restart the API server:"
echo "  cd $API_DIR"
echo "  ./scripts/run_api.sh"
