@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto NOT_FOUND
if not exist "logs" mkdir "logs"
"%PY%" -m pip install --prefer-binary --only-binary=:all: -r requirements.txt > "logs\repair_packages.txt" 2>&1
if errorlevel 1 goto FAILED
echo Dependencies repaired.
"%PY%" -c "import sklearn;print('scikit-learn:',sklearn.__version__)"
pause
exit /b 0
:NOT_FOUND
echo There is no project virtual environment. Use START_WINDOWS.bat instead.
pause
exit /b 1
:FAILED
echo Dependency repair failed. Details:
type "logs\repair_packages.txt"
pause
exit /b 1
