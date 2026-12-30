# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""In-memory worker scheduler: queue, health cache, sticky user -> worker cache."""

from __future__ import annotations

import threading
import time
import urllib.request
from dataclasses import dataclass


class QueueTimeout(Exception):
    pass


@dataclass
class Worker:
    name: str
    url: str
    api_key: str = ""
    enabled: bool = True
    inflight: int = 0
    healthy: bool = True
    last_check: float = 0.0
    last_used: float = 0.0

    def headers(self) -> dict:
        h = {}
        if self.api_key:
            h["Authorization"] = "Bearer " + self.api_key
        return h


class Scheduler:
    """One active chat per worker; FIFO-ish wait, sticky session mapping in memory.

    The sticky map (sid -> worker name) is the cache that knows which worker holds
    a user's recent affect/conversation state. It lives only in the main server
    process; workers themselves do not know users.
    """

    def __init__(self, workers_cfg: list[dict], sticky_minutes: float = 30.0,
                 queue_timeout_seconds: float = 300.0, health_cache_seconds: float = 5.0):
        self.cond = threading.Condition()
        self.workers: list[Worker] = []
        for item in workers_cfg or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            url = str(item.get("url") or "").strip().rstrip("/")
            if not name or not url:
                continue
            self.workers.append(Worker(
                name=name,
                url=url,
                api_key=str(item.get("api_key") or "").strip(),
                enabled=bool(item.get("enabled", True)),
            ))
        self._by_name = {w.name: w for w in self.workers}
        self.sticky_minutes = float(sticky_minutes)
        self.queue_timeout = float(queue_timeout_seconds)
        self.health_cache = float(health_cache_seconds)
        self.sticky: dict[str, tuple[str, float]] = {}

    def _check_health(self, w: Worker, now: float) -> bool:
        if now - w.last_check < self.health_cache:
            return w.healthy
        w.last_check = now
        try:
            req = urllib.request.Request(w.url + "/health", headers=w.headers())
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                w.healthy = 200 <= resp.status < 300
        except Exception:
            w.healthy = False
        return w.healthy

    def _purge_sticky(self, now: float) -> None:
        ttl = self.sticky_minutes * 60.0
        if ttl <= 0:
            self.sticky.clear()
            return
        expired = [sid for sid, (_, ts) in self.sticky.items() if now - ts > ttl]
        for sid in expired:
            self.sticky.pop(sid, None)

    def acquire(self, sid: str):
        deadline = time.time() + self.queue_timeout
        with self.cond:
            while True:
                now = time.time()
                self._purge_sticky(now)
                if not self.workers:
                    raise QueueTimeout("no workers configured")
                if not any(w.enabled for w in self.workers):
                    raise QueueTimeout("no enabled workers")

                sticky_worker = None
                entry = self.sticky.get(sid)
                if entry:
                    w = self._by_name.get(entry[0])
                    if w is not None and w.enabled and self._check_health(w, now):
                        sticky_worker = w
                    else:
                        self.sticky.pop(sid, None)

                if sticky_worker is not None:
                    if sticky_worker.inflight == 0:
                        sticky_worker.inflight += 1
                        sticky_worker.last_used = now
                        self.sticky[sid] = (sticky_worker.name, now)
                        return sticky_worker
                else:
                    idle = [w for w in self.workers
                            if w.enabled and self._check_health(w, now) and w.inflight == 0]
                    if idle:
                        w = min(idle, key=lambda x: x.last_used)
                        w.inflight += 1
                        w.last_used = now
                        self.sticky[sid] = (w.name, now)
                        return w

                remaining = deadline - time.time()
                if remaining <= 0:
                    raise QueueTimeout("all workers are busy")
                self.cond.wait(min(remaining, 1.0))

    def release(self, name: str) -> None:
        with self.cond:
            w = self._by_name.get(name)
            if w is not None:
                if w.inflight > 0:
                    w.inflight -= 1
                w.last_used = time.time()
            self.cond.notify_all()

    def mark_unhealthy(self, name: str) -> None:
        with self.cond:
            w = self._by_name.get(name)
            if w is not None:
                w.healthy = False
                w.last_check = time.time()
            self.cond.notify_all()

    def snapshot(self) -> dict:
        with self.cond:
            now = time.time()
            self._purge_sticky(now)
            return {
                "workers": [
                    {
                        "name": w.name,
                        "url": w.url,
                        "enabled": w.enabled,
                        "healthy": w.healthy,
                        "inflight": w.inflight,
                    }
                    for w in self.workers
                ],
                "sticky_sessions": len(self.sticky),
                "sticky_minutes": self.sticky_minutes,
            }
