@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Run START_WINDOWS.bat first.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" -m pip install pytest>nul
".venv\Scripts\python.exe" -m pytest tests10 -q
if errorlevel 1 echo Tests failed. See above.
pause
