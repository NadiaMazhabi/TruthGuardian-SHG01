@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run START_WINDOWS.bat first.
  pause
  exit /b 1
)
echo This runs live online searches for public Eiffel Tower examples.
choice /C YN /M "Run live check now"
if errorlevel 2 exit /b 0
set PYTHONIOENCODING=utf-8
".venv\Scripts\python.exe" -u tools\check_live_v108.py
set "RESULT=%ERRORLEVEL%"
echo Live check exit code: %RESULT%
pause
exit /b %RESULT%
