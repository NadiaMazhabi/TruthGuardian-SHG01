@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Truth Guardian - Install verified multilingual AI models
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Run START_WINDOWS.bat once to prepare the environment.
  pause
  exit /b 1
)
echo =====================================================
echo  TRUTH GUARDIAN 10.13 - NLI + MULTILINGUAL RAG
 echo  This downloads REAL MODEL WEIGHTS, not placeholders.
echo  Substantial disk space and internet connection are required.
echo =====================================================
echo [1/3] Installing PyTorch, Transformers and SentenceTransformers...
"%PY%" -m pip install --prefer-binary -r requirements_multilingual_optional.txt
if errorlevel 1 goto FAILED
echo [2/3] Downloading and locally validating both models...
"%PY%" tools\install_optional_models.py --all
if errorlevel 1 goto FAILED
echo [3/3] Checking model status...
"%PY%" -c "from backend.v10.engine import get_nli,get_encoder; a,b=get_nli(); c,d=get_encoder(); print('NLI READY:',a is not None,b); print('EMBEDDING READY:',c is not None,d); raise SystemExit(0 if a is not None and c is not None else 1)"
if errorlevel 1 goto FAILED
echo Model installation finished. Restart START_WINDOWS.bat.
pause
exit /b 0
:FAILED
echo.
echo FAILED: see the error above. Partial Hugging Face downloads may be resumed.
echo Existing app and previously installed weights were not deleted.
pause
exit /b 1
