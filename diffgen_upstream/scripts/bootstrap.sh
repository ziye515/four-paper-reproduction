#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="/usr/lib/wsl/lib:$PATH"
if [[ ! -x env/bin/python ]]; then
    "$HOME/miniconda3/envs/d2l/bin/python" -m venv env
fi
env/bin/python -m pip install --upgrade pip
env/bin/python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
env/bin/python -m pip install -r requirements.txt
env/bin/python -m pip freeze > evidence/pip-freeze.txt
date -Is > evidence/environment-installed.txt
