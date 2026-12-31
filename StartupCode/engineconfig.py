# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""config.AiEngine loader: text config for all launcher/engine options."""

from __future__ import annotations

import configparser
import os
from pathlib import Path

from .spec import ROOT, HF_DEFAULT_REPO

CONFIG_FILE = "config.AiEngine"

# key: kind  (bool = store_true flag, str/optstr = text, int/float = numbers)
OPTION_KINDS = {
    "model": "optstr",
    "server": "optstr",
    "server_port": "int",
    "gui_port": "int",
    "ctx_size": "int",
    "ngl": "int",
    "no_gpu": "bool",
    "cache_reuse": "int",
    "beta": "float",
    "temp_k": "float",
    "gain": "float",
    "clamp": "float",
    "length": "float",
    "state_file": "str",
    "table": "optstr",
    "dirs": "str",
    "probe": "float",
    "think_budget": "int",
    "repeat_last_n": "int",
    "repeat_penalty": "float",
    "presence_penalty": "float",
    "frequency_penalty": "float",
    "dry_multiplier": "float",
    "dry_base": "float",
    "dry_allowed_length": "int",
    "dry_penalty_last_n": "int",
    "attn": "float",
    "attn_tau": "float",
    "prime": "int",
    "prime_dir": "optstr",
    "think_openers": "think_openers",
    "identity_attn": "float",
    "no_identity_guard": "bool",
    "api_password": "optstr",
    "no_browser": "bool",
    "no_start_server": "bool",
    "debug": "bool",
    "configure_port": "int",
    "no_build": "bool",
    "rebuild": "bool",
    "no_cuda": "bool",
    "no_download": "bool",
    "no_table": "bool",
    "setup_only": "bool",
    "hf_repo": "str",
    "hf_file": "optstr",
    "quant": "str",
}

DEFAULT_CONFIG_TEXT = """# config.AiEngine - AiEngine launcher/engine settings (plain text)
#
# GuiStart.py creates this file automatically when it is missing.
# Lines starting with # are comments. Key names match the command-line flags
# (dashes become underscores). Command-line flags override values set here.
# Blank optional/numeric values fall back to built-in defaults.

[engine]
# paths (blank = auto: pick from models/ or download; build/binary auto)
model =
server =
table =
hf_file =

# ports (blank = use AiWorker/share.AiEngine or 8080 / 8077)
server_port =
gui_port =

# model / build
ctx_size = 8192
ngl = 99
no_gpu = false
# min prompt-cache chunk size for KV reuse (0 = off; 256 helps longer chats)
cache_reuse = 256
rebuild = false
no_build = false
no_cuda = false
no_download = false
no_table = false
setup_only = false
hf_repo = %s
quant = Q4_K_M

# affect engine
beta = 0.5
temp_k = 0.5
gain = 1.0
clamp = 1.5
length = 2.0
state_file = data/affect_state.json
dirs = directions
probe = 8.0
attn = 0.5
attn_tau = 0.0
prime = 48
prime_dir =
think_budget = 512
think_openers =
# repetition control (DRY + repetition penalty)
repeat_last_n = 256
repeat_penalty = 1.08
presence_penalty = 0.0
frequency_penalty = 0.0
dry_multiplier = 0.8
dry_base = 1.75
dry_allowed_length = 2
dry_penalty_last_n = 256
identity_attn = 1.0
no_identity_guard = false
# password for the configure page API + GET/POST /api/identity (blank = no password;
# env AIENGINE_API_PASSWORD)
api_password =

# launcher behavior
no_browser = false
no_start_server = false
# show model thinking blocks / debug details in the local GUI
debug = false
# local configure page port (0 = disabled; http://127.0.0.1:8076/)
configure_port = 8076
""" % HF_DEFAULT_REPO


def config_path(path: Path | None = None) -> Path:
    if path is not None:
        return path
    env = os.environ.get("AIENGINE_CONFIG", "").strip()
    if env:
        return Path(env)
    return ROOT / CONFIG_FILE


def ensure_config_file(path: Path | None = None, quiet: bool = False) -> Path:
    p = config_path(path)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(DEFAULT_CONFIG_TEXT, encoding="utf-8")
        if not quiet:
            print("[config] wrote default %s - edit it to change engine defaults" % p.name)
    return p


def _bool(value: str, key: str) -> bool | None:
    text = (value or "").strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    if not text:
        return None
    print("[config] WARN: %s: expected true/false, got %r - ignored" % (key, value))
    return None


def _convert(kind: str, key: str, value: str):
    value = (value or "").strip()
    if kind == "think_openers":
        if not value or value.lower() in ("default", "builtin", "built-in"):
            return None
        if value.lower() in ("off", "none", "disabled", "no"):
            return ""
        return value
    if kind == "optstr":
        return value if value else None
    if kind == "str":
        return value
    if kind == "bool":
        return _bool(value, key)
    if not value:
        return None
    try:
        if kind == "int":
            return int(value)
        if kind == "float":
            return float(value)
    except ValueError:
        print("[config] WARN: %s: expected %s, got %r - ignored" % (key, kind, value))
        return None
    return value


def load_engine_config(path: Path | None = None, quiet: bool = False) -> dict:
    p = ensure_config_file(path, quiet=quiet)
    cp = configparser.ConfigParser(interpolation=None)
    try:
        text = p.read_text(encoding="utf-8")
        if not any(line.strip().startswith("[") for line in text.splitlines()):
            text = "[engine]\n" + text
        cp.read_string(text)
    except Exception as e:
        print("[config] WARN: could not parse %s (%s) - using built-in defaults" % (p.name, e))
        return {}

    section = cp["engine"] if cp.has_section("engine") else {}
    cfg: dict = {}
    for raw_key, raw_value in section.items():
        key = raw_key.strip().lower().replace("-", "_")
        kind = OPTION_KINDS.get(key)
        if kind is None:
            print("[config] WARN: unknown option %r in %s - ignored" % (raw_key, p.name))
            continue
        val = _convert(kind, key, raw_value)
        if val is not None:
            cfg[key] = val
    return cfg


def read_config_text(path: Path | None = None) -> str:
    p = ensure_config_file(path, quiet=True)
    return p.read_text(encoding="utf-8")


def save_config_text(text: str, path: Path | None = None) -> None:
    cp = configparser.ConfigParser(interpolation=None)
    try:
        cp.read_string(text if any(l.strip().startswith("[") for l in text.splitlines()) else "[engine]\n" + text)
    except Exception as e:
        raise ValueError("invalid config.AiEngine text: %s" % e)
    p = config_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def apply_engine_config(parser, cfg: dict) -> None:
    """Apply config values as argparse defaults; explicit CLI flags still win."""
    known = {a.dest for a in parser._actions if a.dest != "help"}
    defaults = {}
    for key, value in cfg.items():
        if key in known:
            defaults[key] = value
        else:
            print("[config] WARN: option %r is not a launcher flag - ignored" % key)
    if defaults:
        parser.set_defaults(**defaults)
