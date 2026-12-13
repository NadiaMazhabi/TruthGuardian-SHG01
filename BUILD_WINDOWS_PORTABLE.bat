@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
 echo Run START_WINDOWS.bat first, or create .venv using Python 3.12 x64.
 exit /b 1
)
"%PY%" -m pip install "pyinstaller>=6.12,<7"
if errorlevel 1 goto FAIL
"%PY%" tools\stage_core_models.py
if errorlevel 1 goto FAIL
"%PY%" -m PyInstaller --noconfirm --clean --onedir --name TruthGuardianV10 --paths . --collect-submodules=uvicorn --collect-submodules=sklearn --collect-all=ddgs --collect-all=langdetect --collect-all=edge_tts --hidden-import=backend.v10.runtime_features --exclude-module=torch --exclude-module=transformers --exclude-module=sentence_transformers --add-data "frontend;frontend" --add-data "assets;assets" --add-data "build\core_models;models" --add-data "examples10;examples10" --add-data "data;data" tools\desktop_entry.py
if errorlevel 1 goto FAIL
"dist\TruthGuardianV10\TruthGuardianV10.exe" --self-test
if errorlevel 1 goto FAIL
echo Portable offline CORE passed its packaged self-test. Heavy NLI, Embedding, Qwen and Ollama are not included.
exit /b 0
:FAIL
echo Build or packaged self-test failed. Do not distribute this executable.
exit /b 1
