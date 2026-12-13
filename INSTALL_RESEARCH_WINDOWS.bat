@echo off
setlocal
pushd "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run START_WINDOWS.bat first to create the project environment.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install --prefer-binary -r requirements_research.txt
if errorlevel 1 (
  echo Research dependency installation failed.
  pause
  exit /b 1
)
echo Research dependencies installed. No training was started.
pause
