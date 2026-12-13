@echo off
setlocal
pushd "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run START_WINDOWS.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m jupyter notebook --notebook-dir="%CD%\notebooks"
if errorlevel 1 echo Install research dependencies with INSTALL_RESEARCH_WINDOWS.bat.
pause
