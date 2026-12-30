#!/usr/bin/env bash
# AiWorker Ubuntu/Debian setup: system packages + Python venv + worker requirements.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

sudo apt-get update
sudo apt-get install -y \
  build-essential cmake ninja-build git curl ca-certificates \
  python3 python3-venv python3-pip openssh-client

if [ ! -d "$REPO_DIR/.venv" ]; then
  python3 -m venv "$REPO_DIR/.venv"
fi
"$REPO_DIR/.venv/bin/pip" install --upgrade pip
"$REPO_DIR/.venv/bin/pip" install numpy

echo
echo "AiWorker dependencies installed in $REPO_DIR/.venv"
echo "Next:"
echo "  1. Edit $REPO_DIR/AiWorker/share.AiEngine (api_key, forward ssh_target/remote_port)"
echo "  2. Test run: $REPO_DIR/.venv/bin/python $REPO_DIR/GuiStart.py --no-browser"
echo
echo "Optional GPU build: install NVIDIA driver + CUDA Toolkit (nvcc on PATH),"
echo "then rebuild with: $REPO_DIR/.venv/bin/python $REPO_DIR/GuiStart.py --no-browser --rebuild"
