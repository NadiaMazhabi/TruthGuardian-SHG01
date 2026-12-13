@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Truth Guardian V12.0 PRO - Setup Checklist
pushd "%~dp0"
if errorlevel 1 goto PATH_ERROR
set "PY=.venv\Scripts\python.exe"
set "PYTHONIOENCODING=utf-8"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
if not defined VERITY_PORT set "VERITY_PORT=7890"
echo =====================================================
echo   TRUTH GUARDIAN V12.0 PRO - TRUTHNET WORKSPACE
echo =====================================================
echo Project folder: "%CD%"
if not exist "backend\api.py" goto WRONG_FOLDER
if not exist "requirements.txt" goto WRONG_FOLDER
if not exist "logs" mkdir "logs"
if not exist "logs" goto LOG_ERROR

echo [1/5] Checking project Python...
if not exist "%PY%" goto FIND_PYTHON
"%PY%" -c "import sys,struct; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,14) and struct.calcsize('P') == 8 else 1)" > "logs\startup_python.txt" 2>&1
if errorlevel 1 goto INVALID_ENV
goto CHECK_DEPS

:INVALID_ENV
echo Existing virtual environment cannot run. It will be preserved, not deleted.
type "logs\startup_python.txt"
set "BACKUP=.venv.previous_%RANDOM%_%RANDOM%"
if exist "%BACKUP%" goto INVALID_ENV
move ".venv" "%BACKUP%"
if errorlevel 1 goto ENV_ERROR

:FIND_PYTHON
set "CHOSEN="
call :PROBE py -3.10
if defined CHOSEN goto CREATE_ENV
call :PROBE "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if defined CHOSEN goto CREATE_ENV
call :PROBE py -3.11
if defined CHOSEN goto CREATE_ENV
call :PROBE py -3.12
if defined CHOSEN goto CREATE_ENV
call :PROBE py -3.13
if defined CHOSEN goto CREATE_ENV
call :PROBE py -3.14
if defined CHOSEN goto CREATE_ENV
call :PROBE python
if defined CHOSEN goto CREATE_ENV
call :PROBE python3
if defined CHOSEN goto CREATE_ENV
call :PROBE py
if defined CHOSEN goto CREATE_ENV
echo No compatible 64-bit Python was found automatically.
py -0p
where python
goto PY_ERROR

:CREATE_ENV
echo Selected interpreter: %CHOSEN%
%CHOSEN% -m venv ".venv"
if errorlevel 1 goto ENV_ERROR
if not exist "%PY%" goto ENV_ERROR

:CHECK_DEPS
"%PY%" -c "import sys; print('Python:',sys.version); print('Executable:',sys.executable)"
echo [2/5] Checking required libraries...
"%PY%" -c "import fastapi,uvicorn,pydantic,requests,numpy,scipy,sklearn,joblib,ddgs,langdetect,edge_tts,httpx,pytest,bs4; print('Required libraries imported successfully')" > "logs\startup_dependencies.txt" 2>&1
if not errorlevel 1 goto CHECK_APP
type "logs\startup_dependencies.txt"
echo [ ] Required libraries missing or broken. Installing project requirements...
echo Estimated initial core download: 100-300 MB depending on Python and pip cache.
echo Optional semantic and research components are offered separately after core setup.
echo Download and installation progress will be displayed below.
echo Full pip log: logs\pip_install.txt
"%PY%" -m pip --log "logs\pip_install.txt" install --prefer-binary -r "requirements.txt"
if errorlevel 1 goto PIP_ERROR
"%PY%" -c "import fastapi,uvicorn,pydantic,requests,numpy,scipy,sklearn,joblib,ddgs,langdetect,edge_tts,httpx,pytest,bs4; print('Required libraries imported successfully')" > "logs\startup_dependencies.txt" 2>&1
if errorlevel 1 goto DEPS_ERROR

:CHECK_APP
type "logs\startup_dependencies.txt"
echo [3/5] Checking backend import...
"%PY%" -c "import backend.api; print('Backend import OK')" > "logs\startup_backend.txt" 2>&1
if errorlevel 1 goto SHOW_APP_ERROR
type "logs\startup_backend.txt"

echo [4/5] Ready to start.
echo [5/5] Starting Truth Guardian V12.0. The server will print its actual local address.
echo Keep this window open while using the application.
echo.
"%PY%" -u tools\startup_checklist.py %*
set "SERVER_EXIT=%ERRORLEVEL%"
echo.
echo Server exited with code %SERVER_EXIT%.
echo If unexpected, take a screenshot of the error above.
pause
popd
exit /b %SERVER_EXIT%

:PROBE
%* -c "import sys,struct; sys.exit(0 if sys.implementation.name == 'cpython' and (3,10) <= sys.version_info[:2] <= (3,14) and struct.calcsize('P') == 8 else 1)" >nul 2>&1
if not errorlevel 1 set "CHOSEN=%*"
exit /b 0

:WRONG_FOLDER
echo ERROR: Put this BAT inside the extracted project folder, next to requirements.txt and backend.
goto FAILED
:LOG_ERROR
echo ERROR: Cannot create logs folder. Check write permissions.
goto FAILED
:PY_ERROR
echo ERROR: Compatible Python not found. Existing Python installation was not changed.
goto FAILED
:ENV_ERROR
echo ERROR: Could not prepare the project virtual environment.
goto FAILED
:PIP_ERROR
echo ERROR: Dependency installation failed. See logs\pip_install.txt.
goto FAILED
:DEPS_ERROR
echo ERROR: Libraries still fail to import after installation.
type "logs\startup_dependencies.txt"
goto FAILED
:SHOW_APP_ERROR
type "logs\startup_backend.txt"
echo ERROR: Backend import failed. See logs\startup_backend.txt.
goto FAILED
:FAILED
echo.
echo Startup failed. Copy the visible error or send a screenshot.
pause
popd
exit /b 1
:PATH_ERROR
echo ERROR: Cannot open project folder.
pause
exit /b 1
