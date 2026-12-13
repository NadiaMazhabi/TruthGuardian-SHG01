@echo off
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" tools\install_avatar_viewer.py
if errorlevel 1 (
 echo Error installing avatar viewer. See details above.
 pause
 exit /b 1
)
echo Blender viewer assets ready. Restart or refresh Truth Guardian.
pause
