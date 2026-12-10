@echo off
REM Double-click to start Chi-Chi. Create a .venv in application\ (or parent Chi-Chi\) first.
cd /d "%~dp0\.."
if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
) else if exist "..\.venv\Scripts\activate.bat" (
    call "..\.venv\Scripts\activate.bat"
)
start "" http://127.0.0.1:8000
python -m backend.main
pause
