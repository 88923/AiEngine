# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""Starting llama-server and waiting for it to become healthy."""

import subprocess
import time
import urllib.request

def wait_health(base: str, proc: subprocess.Popen | None, timeout: float = 300.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise SystemExit("llama-server exited early (code %s)" % proc.returncode)
        try:
            with urllib.request.urlopen(base + "/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise SystemExit("llama-server did not become ready in time")
