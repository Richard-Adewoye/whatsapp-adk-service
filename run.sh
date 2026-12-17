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

# These are not hard-required to boot (the service degrades gracefully and
# logs warnings), but warn loudly if missing.
[ -z "${TERMII_BASE_URL:-}" ] && echo "WARNING: TERMII_BASE_URL is empty — Termii sends will fail." >&2
[ -z "${TERMII_DEVICE_ID:-}" ] && echo "WARNING: TERMII_DEVICE_ID is empty — Termii sends will fail." >&2
[ -z "${JWT_SECRET:-}" ] && echo "WARNING: JWT_SECRET is empty — handoff links will fail." >&2
[ -z "${OPENROUTER_API_KEY:-}" ] && echo "WARNING: OPENROUTER_API_KEY is empty — agent replies will fail." >&2

export PYTHONUNBUFFERED=1
exec uvicorn app.main:app --host 0.0.0.0 --port 8000 "$@"
