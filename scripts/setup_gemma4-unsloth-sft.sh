#!/usr/bin/env bash
# © 2026 The MITRE Corporation. All Rights Reserved.

set -euo pipefail

uv venv .venv-gemma4-sft --python 3.12
# Resolve the tested PyTorch versions together with all training dependencies
# so installing the requirements cannot silently replace them.
uv pip install --python .venv-gemma4-sft/bin/python \
  --torch-backend=cu130 \
  --default-index https://pypi.org/simple \
  'torch==2.11.0+cu130' 'torchvision==0.26.0+cu130' \
  -r src/fine_tuning/sft/requirements-gemma4-unsloth-sft.txt
uv pip check --python .venv-gemma4-sft/bin/python

# Install the cpsa-assistant package from its repository checkout.
# Assume its checkout is an existing subfolder.
uv pip install --python .venv-gemma4-sft/bin/python --no-deps -e cpsa-assistant/

echo "Run: .venv-gemma4-sft/bin/python src/fine_tuning/sft/gemma4-sft-cpsa.py --help"
