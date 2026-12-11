#!/usr/bin/env bash
# © 2026 The MITRE Corporation. All Rights Reserved.

set -euo pipefail

# Resolve every path from this script, independently of the current directory
# and any active virtual environment (including the Gemma environment).
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
GPTOSS_ENV_DIR="$PROJECT_DIR/.venv-gptoss-grpo"
AICPSA_SOURCE_DIR="${AICPSA_SOURCE_DIR:-$PROJECT_DIR/cpsa-assistant}"

if ! command -v uv >/dev/null 2>&1; then
  echo "Install uv before running this setup script." >&2
  exit 1
fi
if [[ ! -f "$AICPSA_SOURCE_DIR/pyproject.toml" && ! -f "$AICPSA_SOURCE_DIR/setup.py" ]]; then
  echo "Clone cpsa-assistant into $PROJECT_DIR/cpsa-assistant or set AICPSA_SOURCE_DIR to its checkout." >&2
  exit 1
fi

uv venv "$GPTOSS_ENV_DIR" --python 3.12
# Resolve PyTorch and the training stack together, in this environment only.
uv pip install --python "$GPTOSS_ENV_DIR/bin/python" \
  --torch-backend=cu130 \
  --default-index https://pypi.org/simple \
  'torch==2.11.0+cu130' 'torchvision==0.26.0+cu130' \
  -r "$PROJECT_DIR/src/fine_tuning/grpo/requirements-gptoss-unsloth-grpo.txt"
uv pip check --python "$GPTOSS_ENV_DIR/bin/python"

# Keep the root project's conflicting GPU pins out of this environment.
# Check the training stack before this editable install, since cpsa-assistant's full
# project metadata describes a different environment.
uv pip install --python "$GPTOSS_ENV_DIR/bin/python" --no-deps -e "$AICPSA_SOURCE_DIR"

echo "GPT-OSS environment ready: $GPTOSS_ENV_DIR"
echo "Run: $GPTOSS_ENV_DIR/bin/python $PROJECT_DIR/src/fine_tuning/grpo/gptoss-grpo-cpsa.py --help"
