#!/usr/bin/env bash
# Starts the API and the web app on http://127.0.0.1:8000
#   ./run.sh              # auto: trained CNN if backend/checkpoints/ has a .pt, else demo predictor
#   ./run.sh --reload     # development mode
#   BRAIN_TUMOR_PREDICTOR=heuristic ./run.sh   # force the demo predictor
set -euo pipefail

cd "$(dirname "$0")/backend"
[[ -d .venv ]] || { echo "No virtualenv. Run ./setup.sh first."; exit 1; }
source .venv/bin/activate

[[ -f ../frontend/dist/index.html ]] || echo "note: frontend/dist is missing, so only the JSON API is served. See setup.sh."

PORT="${PORT:-8000}"
echo "Open http://127.0.0.1:${PORT}  (API docs at /docs)"
exec uvicorn app.main:app --host 127.0.0.1 --port "$PORT" "$@"
