@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  echo Starting with the project environment...
  ".venv\Scripts\python.exe" app.py
) else (
  echo .venv not found, using system Python...
  python app.py
)
echo.
echo The server stopped. Press any key to close this window.
pause >nul
