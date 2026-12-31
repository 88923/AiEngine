# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""AiMainServer configuration loading."""

from __future__ import annotations

import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_CONFIG = {
    "host": "127.0.0.1",
    "port": 8000,
    "secret_key": "",
    "users_file": "users.json",
    "sticky_minutes": 30,
    "queue_timeout_seconds": 300,
    "health_cache_seconds": 5,
    "usage_file": "usage.json",
    "token_quota_total": 0,
    "token_quota_daily": 0,
    "workers": [
        {
            "name": "worker-1",
            "url": "http://127.0.0.1:9001",
            "api_key": "",
            "enabled": True,
        }
    ],
}


def config_path() -> Path:
    env = os.environ.get("AIENGINE_MAIN_CONFIG", "").strip()
    return Path(env) if env else (BASE_DIR / "config.json")


def load_config() -> dict:
    path = config_path()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(DEFAULT_CONFIG, indent=2) + "\n", encoding="utf-8")
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        raise SystemExit("could not read %s: %s" % (path, e))
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(loaded if isinstance(loaded, dict) else {})
    return cfg


def resolve_path(cfg: dict, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (BASE_DIR / p)
