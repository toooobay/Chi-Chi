#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "=== Chi-Chi macOS Builder ==="
PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Error: python3 not found. Install Python 3.12 from https://www.python.org/downloads/macos/ (or: brew install python@3.12)"
    exit 1
fi

"$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3, 10), f"Need Python 3.10+, got {sys.version}"'

if [ ! -d ".venv" ]; then
    echo "Creating virtual environment (.venv) ..."
    "$PYTHON_BIN" -m venv .venv
fi

echo "Installing dependencies + PyInstaller ..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt pyinstaller pillow

echo "Building Chi-Chi.app and dist/Chi-Chi-macOS.zip ..."
.venv/bin/python build_exe.py

echo ""
echo "Done! Launch with: open dist/Chi-Chi.app"
