@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Run START_WINDOWS.bat once to create the isolated environment.
 pause
 exit /b 1
)
.venv\Scripts\python.exe -m pip install pytest
if errorlevel 1 goto FAIL
.venv\Scripts\python.exe -m pytest tests10 -q
if errorlevel 1 goto FAIL
.venv\Scripts\python.exe tools\run_team_scenarios.py
if errorlevel 1 goto FAIL
echo V10 smoke tests completed. Review reports folder and warnings.
pause
exit /b 0
:FAIL
echo Tests failed. Do not claim that this build passed.
pause
exit /b 1
