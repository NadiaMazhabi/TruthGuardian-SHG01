#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ -f runtime/llama-server && ! -x runtime/llama-server ]]; then
    chmod u+x runtime/llama-server
fi
venv_dir="${VERITY_VENV:-.venv}"
runner="$venv_dir/bin/python"
if [[ ! -x "$runner" ]]; then
    base="${PYTHON:-python3}"
    "$base" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,14), "Python 3.10–3.14 required"'
    "$base" -m venv "$venv_dir"
fi
mkdir -p logs
if ! "$runner" -c 'import fastapi,uvicorn,pydantic,requests,numpy,scipy,sklearn,joblib,ddgs,langdetect,edge_tts,httpx,pytest,bs4; assert sklearn.__version__=="1.7.2"' >logs/startup_dependencies_linux.txt 2>&1; then
    "$runner" -m pip --log logs/pip_install_linux.txt install --prefer-binary -r requirements.txt
fi
if [[ "${1:-}" == "--check" ]]; then
    exec "$runner" -m tools.desktop_entry --self-test
fi
if [[ "${1:-}" == "--models" ]]; then
    exec "$runner" -u tools/startup_checklist.py
fi
exec "$runner" -u -m backend.api
