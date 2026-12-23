#!/usr/bin/env bash
set -euo pipefail

USE_MIRROR="${USE_MIRROR:-true}"
VENV_DIR="${VENV_DIR:-.venv}"

if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

PIP_ARGS=()
if [ "$USE_MIRROR" = "true" ]; then
  PIP_ARGS=(-i https://pypi.tuna.tsinghua.edu.cn/simple)
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  export USE_MODELSCOPE=true
fi

pip install --upgrade pip "${PIP_ARGS[@]}"
pip install -r requirements.txt "${PIP_ARGS[@]}"
pip install -e . --no-deps

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example — please set DEEPSEEK_API_KEY before running benchmarks."
fi

echo "Setup complete! Run 'pytest' to verify the installation."
