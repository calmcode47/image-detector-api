#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
API_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

cd "${API_DIR}"

if ! command -v lsof >/dev/null 2>&1; then
  echo "lsof is required to check whether port ${PORT} is already in use."
  exit 1
fi

EXISTING_PID="$(lsof -tiTCP:"${PORT}" -sTCP:LISTEN || true)"
if [[ -n "${EXISTING_PID}" ]]; then
  echo "SentryEye API is already running on ${HOST}:${PORT}."
  echo "PID: ${EXISTING_PID}"
  echo "Health: http://${HOST}:${PORT}/api/v1/health"
  echo "If you changed calibration, stop this PID and start again."
  echo
  echo "To stop it:"
  echo "  kill ${EXISTING_PID}"
  exit 0
fi

if [[ ! -x "venv/bin/uvicorn" ]]; then
  echo "Virtual environment not found at ${API_DIR}/venv."
  echo "Create/install it first, then rerun this script."
  exit 1
fi

exec venv/bin/uvicorn app.main:app --host "${HOST}" --port "${PORT}"
