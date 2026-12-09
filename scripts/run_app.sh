#!/usr/bin/env bash
# Starts the Chi-Chi backend and opens it in the browser.
# Do Part 2 of SETUP_GUIDE.md first so the .venv exists.
cd "$(dirname "$0")/.."
source .venv/bin/activate
(sleep 4 && xdg-open http://127.0.0.1:8000 >/dev/null 2>&1) &
python -m backend.main
