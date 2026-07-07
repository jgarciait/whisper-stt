@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  python -m venv .venv
  call .venv\Scripts\pip install -r requirements.txt
)

set WHISPER_MODEL=small
set PORT=8765

echo Starting Whisper STT on http://localhost:%PORT% (model: small)
.venv\Scripts\python.exe main.py

pause
