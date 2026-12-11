#!/usr/bin/env bash
# © 2026 The MITRE Corporation. All Rights Reserved.

set -euo pipefail

uv venv .venv-gemma4-grpo --python 3.12
# Resolve the tested PyTorch versions together with all training dependencies
# so installing the requirements cannot silently replace them.
uv pip install --python .venv-gemma4-grpo/bin/python \
  --torch-backend=cu130 \
  --default-index https://pypi.org/simple \
  'torch==2.11.0+cu130' 'torchvision==0.26.0+cu130' \
  -r src/fine_tuning/grpo/requirements-gemma4-unsloth-grpo.txt
uv pip check --python .venv-gemma4-grpo/bin/python

# Install the cpsa-assistant package from its repository checkout.
# Assume its checkout is an existing subfolder.
uv pip install --python .venv-gemma4-grpo/bin/python --no-deps -e cpsa-assistant/
