# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""AiWorker share.AiEngine config loader and optional SSH reverse tunnel."""

from __future__ import annotations

import configparser
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .spec import ROOT
from .proc import popen

SHARE_FILE = "AiWorker/share.AiEngine"

DEFAULT_SHARE_TEXT = """# share.AiEngine - AiWorker configuration (plain text)
#
# GuiStart.py creates this file automatically when it is missing.
# Lines starting with # are comments. Use "key = value".
#
# Recommended secure worker setup:
#   [share]   enabled = false   (keep llama-server on 127.0.0.1 only)
#             api_key = <secret> (main server must send the same key)
#   [forward] enabled = true    (outbound SSH reverse tunnel to the main server)
#             ssh_target = user@your-main-server
#             remote_port = 9001  (unique port per worker on the main server)

[share]
# false = local only (127.0.0.1, default and safest)
# true  = bind the server to share_host below so other machines can reach it
enabled = false

# Address the API binds to when enabled:
#   0.0.0.0   every interface
#   127.0.0.1 local only (recommended with SSH reverse tunnel)
share_host = 127.0.0.1

# Ports used by llama-server (API) and the local web GUI
server_port = 8080
gui_port = 8077

# Optional shared secret. When set, clients must send:
#   Authorization: Bearer <api_key>
# The main server worker entry must use the same api_key.
api_key =

# false = web GUI/control API stays on 127.0.0.1 (recommended)
# true  = also expose the web GUI/control API on gui_host
share_gui = false
gui_host = 127.0.0.1

[forward]
# Outbound SSH reverse tunnel: opens the local API on the main server.
# Requires an OpenSSH client here and sshd on the main server.
enabled = false

# Main server login, e.g. user@example.com
ssh_target =

# SSH port and optional private key file
ssh_port = 22
identity_file =

# Where the main server will see this worker's API.
# Use a unique remote_port per worker (9001, 9002, ...).
remote_host = 127.0.0.1
remote_port = 9001
"""


@dataclass
class ShareConfig:
    enabled: bool = False
    share_host: str = "127.0.0.1"
    server_port: int = 8080
    gui_port: int = 8077
    api_key: str = ""
    share_gui: bool = False
    gui_host: str = "127.0.0.1"
    forward_enabled: bool = False
    ssh_target: str = ""
    ssh_port: int = 22
    identity_file: str = ""
    remote_host: str = "127.0.0.1"
    remote_port: int = 9001

    @property
    def server_bind_host(self) -> str:
        return (self.share_host or "0.0.0.0").strip() if self.enabled else "127.0.0.1"

    @property
    def gui_bind_host(self) -> str:
        if self.enabled and self.share_gui:
            return (self.gui_host or "0.0.0.0").strip()
        return "127.0.0.1"


def _bool(value: str, default: bool = False) -> bool:
    text = (value or "").strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", ""):
        return False
    return default


def _int(value: str, default: int) -> int:
    try:
        n = int((value or "").strip())
        return n if 0 < n < 65536 else default
    except ValueError:
        return default


def share_file_path(path: Path | None = None) -> Path:
    if path is not None:
        return path
    env = os.environ.get("AIENGINE_SHARE_CONFIG", "").strip()
    if env:
        return Path(env)
    return ROOT / SHARE_FILE


def ensure_share_file(path: Path | None = None, quiet: bool = False) -> Path:
    p = share_file_path(path)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(DEFAULT_SHARE_TEXT, encoding="utf-8")
        if not quiet:
            print("[share] wrote default %s - edit it to enable sharing/forwarding" % p)
    return p


def load_share_config(path: Path | None = None) -> ShareConfig:
    p = ensure_share_file(path)
    cp = configparser.ConfigParser(interpolation=None)
    try:
        cp.read(p, encoding="utf-8")
    except Exception as e:
        print("[share] WARN: could not parse %s (%s) - using local defaults" % (p, e))
        return ShareConfig()

    share = cp["share"] if cp.has_section("share") else {}
    forward = cp["forward"] if cp.has_section("forward") else {}

    def sv(section, key, default=""):
        try:
            return section.get(key, default).strip()
        except Exception:
            return default

    return ShareConfig(
        enabled=_bool(sv(share, "enabled", "false")),
        share_host=sv(share, "share_host", "127.0.0.1") or "127.0.0.1",
        server_port=_int(sv(share, "server_port", "8080"), 8080),
        gui_port=_int(sv(share, "gui_port", "8077"), 8077),
        api_key=sv(share, "api_key", ""),
        share_gui=_bool(sv(share, "share_gui", "false")),
        gui_host=sv(share, "gui_host", "127.0.0.1") or "127.0.0.1",
        forward_enabled=_bool(sv(forward, "enabled", "false")),
        ssh_target=sv(forward, "ssh_target", ""),
        ssh_port=_int(sv(forward, "ssh_port", "22"), 22),
        identity_file=sv(forward, "identity_file", ""),
        remote_host=sv(forward, "remote_host", "127.0.0.1") or "127.0.0.1",
        remote_port=_int(sv(forward, "remote_port", "9001"), 9001),
    )


def start_ssh_forward(cfg: ShareConfig, local_port: int) -> subprocess.Popen | None:
    if not cfg.forward_enabled:
        return None
    if not cfg.ssh_target:
        print("[forward] WARN: enabled but ssh_target is empty - skipping tunnel")
        return None
    ssh = shutil.which("ssh")
    if ssh is None:
        print("[forward] WARN: ssh client not found - install OpenSSH client, skipping tunnel")
        return None
    remote_host = cfg.remote_host or "127.0.0.1"
    cmd = [
        ssh, "-N", "-T",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3",
        "-p", str(cfg.ssh_port),
        "-R", "%s:%d:127.0.0.1:%d" % (remote_host, cfg.remote_port, local_port),
    ]
    if cfg.identity_file:
        cmd += ["-i", cfg.identity_file]
    cmd.append(cfg.ssh_target)
    print("[forward] starting SSH reverse tunnel: main server %s:%d -> local 127.0.0.1:%d"
          % (remote_host, cfg.remote_port, local_port))
    try:
        proc = popen(cmd)
    except Exception as e:
        print("[forward] WARN: could not start ssh: %s" % e)
        return None
    time.sleep(0.8)
    if proc.poll() is not None:
        print("[forward] WARN: ssh tunnel exited early (code %s) - check ssh_target / key"
              % proc.returncode)
        return None
    return proc


def stop_ssh_forward(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
