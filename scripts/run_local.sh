#!/usr/bin/env bash
# Serve the chat API on http://localhost:8000 (POST /chat, GET /health).
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run uvicorn --factory raglab.handler:create_app --reload --port "${PORT:-8000}"
