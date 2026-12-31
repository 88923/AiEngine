# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""Secure per-user token accounting for AiMainServer.

Usage is recorded from worker response `usage` blocks (streaming and non-streaming),
stored atomically with a process lock, and can enforce total/daily quotas for future
multi-user deployments.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from datetime import date
from pathlib import Path

from .config import resolve_path

MAX_TOKENS_PER_REPORT = 100_000_000


def _nonneg_int(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and value.is_integer() and value >= 0:
        return int(value)
    return None


def extract_usage(obj: dict) -> tuple[int, int, int] | None:
    """Return (prompt_tokens, completion_tokens, total_tokens) from an OAI response."""
    if not isinstance(obj, dict):
        return None
    u = obj.get("usage")
    if not isinstance(u, dict):
        return None
    p = _nonneg_int(u.get("prompt_tokens"))
    c = _nonneg_int(u.get("completion_tokens"))
    t = _nonneg_int(u.get("total_tokens"))
    if p is None and c is None and t is None:
        return None
    p = p or 0
    c = c or 0
    t = max(t or 0, p + c)
    return p, c, t


class UsageStore:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.path = resolve_path(cfg, cfg.get("usage_file") or "usage.json")
        self.lock = threading.Lock()
        self._data = self._load()
        self.quota_total = max(0, int(cfg.get("token_quota_total") or 0))
        self.quota_daily = max(0, int(cfg.get("token_quota_daily") or 0))

    def _empty(self) -> dict:
        return {"version": 1, "users": {}}

    def _load(self) -> dict:
        if not self.path.exists():
            return self._empty()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("users"), dict):
                raise ValueError("bad usage file shape")
            return data
        except Exception as e:
            # never silently trust corrupted accounting; keep a copy for inspection
            try:
                backup = self.path.with_suffix(self.path.suffix + ".corrupt")
                self.path.replace(backup)
                print("[usage] WARN: corrupted %s (%s) moved to %s" % (self.path, e, backup))
            except OSError:
                print("[usage] WARN: corrupted %s (%s)" % (self.path, e))
            return self._empty()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._data, indent=2, sort_keys=True) + "\n"
        fd, tmp = tempfile.mkstemp(prefix=".usage-", suffix=".tmp", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            os.replace(tmp, self.path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _user_rec(self, users: dict, username: str) -> dict:
        rec = users.get(username)
        if not isinstance(rec, dict):
            rec = {}
            users[username] = rec
        rec.setdefault("prompt_tokens", 0)
        rec.setdefault("completion_tokens", 0)
        rec.setdefault("total_tokens", 0)
        rec.setdefault("requests", 0)
        rec.setdefault("daily", {})
        return rec

    def check(self, username: str) -> tuple[bool, dict]:
        user = str(username or "").strip()
        if not user:
            return False, {"error": "invalid user"}
        with self.lock:
            rec = self._user_rec(self._data["users"], user)
            total = _nonneg_int(rec.get("total_tokens")) or 0
            today = date.today().isoformat()
            daily = rec.get("daily") if isinstance(rec.get("daily"), dict) else {}
            day_rec = daily.get(today) if isinstance(daily.get(today), dict) else {}
            used_today = _nonneg_int(day_rec.get("total_tokens")) or 0
            info = {
                "user": user,
                "total_tokens": total,
                "today_tokens": used_today,
                "quota_total": self.quota_total,
                "quota_daily": self.quota_daily,
            }
            if self.quota_total and total >= self.quota_total:
                info["error"] = "total token quota exceeded"
                return False, info
            if self.quota_daily and used_today >= self.quota_daily:
                info["error"] = "daily token quota exceeded"
                return False, info
            return True, info

    def record(self, username: str, prompt_tokens: int, completion_tokens: int,
               total_tokens: int | None = None) -> None:
        user = str(username or "").strip()
        if not user:
            return
        p = _nonneg_int(prompt_tokens) or 0
        c = _nonneg_int(completion_tokens) or 0
        t = _nonneg_int(total_tokens)
        t = max(t or 0, p + c)
        p = min(p, MAX_TOKENS_PER_REPORT)
        c = min(c, MAX_TOKENS_PER_REPORT)
        t = min(t, MAX_TOKENS_PER_REPORT)
        today = date.today().isoformat()
        with self.lock:
            rec = self._user_rec(self._data["users"], user)
            rec["prompt_tokens"] = (_nonneg_int(rec.get("prompt_tokens")) or 0) + p
            rec["completion_tokens"] = (_nonneg_int(rec.get("completion_tokens")) or 0) + c
            rec["total_tokens"] = (_nonneg_int(rec.get("total_tokens")) or 0) + t
            rec["requests"] = (_nonneg_int(rec.get("requests")) or 0) + 1
            rec["last_updated"] = int(time.time())
            daily = rec.get("daily")
            if not isinstance(daily, dict):
                daily = {}
                rec["daily"] = daily
            day = daily.get(today)
            if not isinstance(day, dict):
                day = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "requests": 0}
                daily[today] = day
            day["prompt_tokens"] = (_nonneg_int(day.get("prompt_tokens")) or 0) + p
            day["completion_tokens"] = (_nonneg_int(day.get("completion_tokens")) or 0) + c
            day["total_tokens"] = (_nonneg_int(day.get("total_tokens")) or 0) + t
            day["requests"] = (_nonneg_int(day.get("requests")) or 0) + 1
            self._save()

    def snapshot(self, username: str) -> dict:
        user = str(username or "").strip()
        with self.lock:
            rec = self._user_rec(self._data["users"], user)
            return {
                "user": user,
                "prompt_tokens": _nonneg_int(rec.get("prompt_tokens")) or 0,
                "completion_tokens": _nonneg_int(rec.get("completion_tokens")) or 0,
                "total_tokens": _nonneg_int(rec.get("total_tokens")) or 0,
                "requests": _nonneg_int(rec.get("requests")) or 0,
                "daily": rec.get("daily") if isinstance(rec.get("daily"), dict) else {},
                "quota_total": self.quota_total,
                "quota_daily": self.quota_daily,
            }
