@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto MISSING
if not exist "logs" mkdir "logs"
echo Checking local AI runtime. No downloads or training.
".venv\Scripts\python.exe" -u tools\check_ai_runtime.py --strict > "logs\v1018_ai_diagnostics.txt" 2>&1
set "RESULT=%ERRORLEVEL%"
type "logs\v1018_ai_diagnostics.txt"
echo.
echo Saved report: logs\v1018_ai_diagnostics.txt
pause
exit /b %RESULT%
:MISSING
echo Run START_WINDOWS.bat first in this exact project folder.
pause
exit /b 1
