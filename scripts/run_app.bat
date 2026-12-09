@echo off
REM Double-click to start Chi-Chi. Do Part 2 of SETUP_GUIDE.md first so the .venv exists.
cd /d "%~dp0\.."
call .venv\Scripts\activate.bat
start "" http://127.0.0.1:8000
python -m backend.main
pause
