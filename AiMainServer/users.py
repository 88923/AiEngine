# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""User store for AiMainServer (hashed passwords in JSON)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from werkzeug.security import check_password_hash, generate_password_hash

from .config import resolve_path


def users_path(cfg: dict) -> Path:
    return resolve_path(cfg, cfg.get("users_file") or "users.json")


def load_users(cfg: dict) -> dict:
    path = users_path(cfg)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_users(cfg: dict, users: dict) -> None:
    path = users_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(users, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def add_user(cfg: dict, username: str, password: str) -> None:
    username = username.strip()
    if not username:
        raise ValueError("username must not be empty")
    if not password:
        raise ValueError("password must not be empty")
    users = load_users(cfg)
    users[username] = {
        "password_hash": generate_password_hash(password),
        "created": int(time.time()),
    }
    save_users(cfg, users)


def verify_user(cfg: dict, username: str, password: str) -> bool:
    users = load_users(cfg)
    rec = users.get(username)
    if not isinstance(rec, dict):
        return False
    return check_password_hash(rec.get("password_hash", ""), password)


def bootstrap_admin(cfg: dict) -> None:
    """Create a first user from AIENGINE_ADMIN_USER / AIENGINE_ADMIN_PASSWORD when empty."""
    if load_users(cfg):
        return
    username = os.environ.get("AIENGINE_ADMIN_USER", "").strip()
    password = os.environ.get("AIENGINE_ADMIN_PASSWORD", "")
    if username and password:
        add_user(cfg, username, password)
        print("[main] created initial user %s from environment" % username)
