#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

EPOCHS="${EPOCHS:-6}"
BATCH="${BATCH:-32}"
HARD_WEIGHT="${HARD_WEIGHT:-4}"
PER_CLASS="${PER_CLASS:-4000}"
RESUME="${RESUME:-weights/detector_v4_best.pth}"
OUTPUT="weights/detector_v4_finetuned.pth"

echo "Working directory: $ROOT"
echo "Fine-tuning hard AI cases with:"
echo "  epochs      : $EPOCHS"
echo "  batch       : $BATCH"
echo "  hard_weight : $HARD_WEIGHT"
echo "  per_class   : $PER_CLASS"
echo "  resume      : $RESUME"
echo

python data/ingest_hard_ai.py --augments 24
python data/balance_and_prepare.py --per_class "$PER_CLASS"
python model/fine_tune_v4.py \
  --epochs "$EPOCHS" \
  --batch "$BATCH" \
  --hard_weight "$HARD_WEIGHT" \
  --resume "$RESUME"

python tools/calibrate.py --weights "$OUTPUT"
python tools/evaluate.py --weights "$OUTPUT"
bash scripts/deploy_model.sh "$OUTPUT" weights/calibration.json

echo
echo "Fine-tuned model deployed. Restart API with:"
echo "  cd ../sentryeye-api"
echo "  ./scripts/run_api.sh"
