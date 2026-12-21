@echo off
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
if exist ".venv-funasr\Scripts\python.exe" (
    ".venv-funasr\Scripts\python.exe" -m audio_transcript --open
) else (
    python -m audio_transcript --open
)
if errorlevel 1 pause
