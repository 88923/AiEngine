# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see StartupCode/LICENSE. Do not redistribute.
"""Small HTTP helpers."""

import json
import urllib.error
import urllib.request

def http_json(url: str, payload: dict | None = None, method: str | None = None, timeout: float = 600.0):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")
    except Exception as e:
        return 502, json.dumps({"error": str(e)})
