@echo off
setlocal
pushd "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Run START_WINDOWS.bat once to create the local environment.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" -m tools.smoke_v105
if errorlevel 1 (
 echo Tests failed. Screenshot this screen.
) else (
 echo Test passed. This does not test Internet, Ollama, or general benchmark accuracy.
)
pause
popd
