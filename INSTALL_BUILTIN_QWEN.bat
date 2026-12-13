@echo off
cd /d "%~dp0"
title Install local Qwen model (one-time optional download)
echo Installing the optional built-in Qwen model and CPU inference engine...
echo This downloads roughly 500 MB plus llama.cpp binaries from trusted sources.
echo No API key or Ollama is needed afterwards.
if not exist ".venv\Scripts\python.exe" (
  echo Launch START_WINDOWS.bat first to install the Python runtime for this development package.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m tools.install_qwen_pack
if errorlevel 1 echo Setup failed. See message above.
pause
