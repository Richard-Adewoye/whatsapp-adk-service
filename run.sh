#!/usr/bin/env bash
# Start the WhatsApp ADK service locally.
# Usage: ./run.sh [uvicorn args]
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f .env ]; then
  echo "WARNING: .env not found. Copy .env.example -> .env and fill it in." >&2
fi
# Load .env if present (simple, no envsubst needed).
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi

: "${TERMII_API_KEY:?TERMII_API_KEY must be set}"
: "${JWT_SECRET:?JWT_SECRET must be set}"

export PYTHONUNBUFFERED=1
exec uvicorn app.main:app --host 0.0.0.0 --port 8000 "$@"
