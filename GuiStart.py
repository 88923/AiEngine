#!/usr/bin/env python3
# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see StartupCode/LICENSE. Do not redistribute.
"""GuiStart.py - one-command entry point for AiEngine.

Builds llama-server when missing, downloads a model when ./models is empty,
builds the affect table, starts llama-server with the affect flags and opens
the local GUI. The implementation lives in the StartupCode package:

  StartupCode/app.py     argument parsing + orchestration (main)
  StartupCode/build.py   build llama-server (MSVC + CMake + Ninja, CUDA auto)
  StartupCode/model.py   model discovery + Hugging Face download
  StartupCode/tables.py  affect table discovery + build
  StartupCode/server.py  start llama-server + health check
  StartupCode/gui.py     local web GUI (HTML + HTTP handler)
  StartupCode/spec.py    shared constants (ROOT, EMOTIONS, CHEMICALS)
  StartupCode/util.py    small HTTP helper

Usage:
    python GuiStart.py
    python GuiStart.py --help
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from StartupCode.app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
