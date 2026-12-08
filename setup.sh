#!/usr/bin/env bash
# One-time setup on a fresh machine. No sudo, nothing installed system-wide.
#   ./setup.sh              # web app only (demo predictor)
#   ./setup.sh --torch      # also install PyTorch so you can train and run the real CNN
set -euo pipefail

cd "$(dirname "$0")"
WITH_TORCH=0
[[ "${1:-}" == "--torch" ]] && WITH_TORCH=1

command -v python3 >/dev/null || { echo "python3 not found - install Python 3.10 or newer first."; exit 1; }

echo "==> Backend virtualenv"
cd backend
[[ -d .venv ]] || python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip --quiet
pip install --quiet -r requirements.txt

if [[ "$WITH_TORCH" == 1 ]]; then
  echo "==> PyTorch (needed for train.py and for serving a trained checkpoint)"
  # On Linux with an NVIDIA GPU, pin the CUDA index instead:
  #   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  pip install --quiet torch torchvision
fi
deactivate

echo "==> Frontend"
cd ../frontend
if command -v npm >/dev/null; then
  npm install --no-fund --no-audit
  npm run build
  echo "    frontend/dist rebuilt - FastAPI will serve the app at http://127.0.0.1:8000"
else
  if [[ -f dist/index.html ]]; then
    echo "    npm not found, using the bundled frontend/dist - the UI still works at http://127.0.0.1:8000"
  else
    echo "    npm and frontend/dist are both missing. Install Node 18+ and run: cd frontend && npm install && npm run build"
  fi
fi

echo
echo "Done. Start the app with:  ./run.sh"
