#!/bin/bash
# Run CLARA backend (API + WebSocket at http://localhost:8000).
# Frontend: cd frontend && npm install && npm run dev → http://localhost:5173
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  echo "Creating virtualenv..."
  python3 -m venv .venv
  # Full stack (voice/LLM). For API-only use backend/requirements-minimal.txt.
  .venv/bin/pip install -q -r backend/requirements.txt
fi
echo "Starting CLARA backend at http://localhost:8000"
exec .venv/bin/python backend/main.py
