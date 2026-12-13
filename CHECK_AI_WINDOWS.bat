@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto MISSING
if not exist "logs" mkdir "logs"
echo Checking installed models. No downloads or training are performed.
".venv\Scripts\python.exe" -u tools\check_ai_runtime.py
if errorlevel 1 echo Diagnostic ended with an error; see output above.
pause
exit /b 0
:MISSING
echo Run START_WINDOWS.bat first.
pause
exit /b 1
