#!/usr/bin/env bash
# AiMainServer Ubuntu/Debian setup: Python packages + Flask app venv.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip git curl ca-certificates

if [ ! -d "$REPO_DIR/.venv" ]; then
  python3 -m venv "$REPO_DIR/.venv"
fi
"$REPO_DIR/.venv/bin/pip" install --upgrade pip
"$REPO_DIR/.venv/bin/pip" install -r "$REPO_DIR/AiMainServer/requirements.txt"

echo
echo "AiMainServer dependencies installed in $REPO_DIR/.venv"
echo "Next:"
echo "  1. Edit $REPO_DIR/AiMainServer/config.json (workers list, api_key, port)"
echo "  2. Create a login user:"
echo "       cd $REPO_DIR && .venv/bin/python -m AiMainServer.manage adduser admin"
echo "  3. Test run:"
echo "       cd $REPO_DIR && .venv/bin/python -m AiMainServer.app"
echo "  4. Put an HTTPS reverse proxy (Caddy/Nginx) in front of 127.0.0.1:8000"
echo "     and install AiMainServer/ai-main-server.service via systemd."
