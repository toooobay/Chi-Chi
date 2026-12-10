#!/usr/bin/env bash
# Starts the Chi-Chi backend and opens it in the browser.
cd "$(dirname "$0")/.."
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
elif [ -f "../.venv/bin/activate" ]; then
    source ../.venv/bin/activate
fi
(sleep 4 && xdg-open http://127.0.0.1:8000 >/dev/null 2>&1) &
python -m backend.main
