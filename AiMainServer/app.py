# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""AiMainServer - Flask site: login, chat UI, queue and worker proxy."""

from __future__ import annotations

import os
import secrets
import uuid
from functools import wraps

import requests
from flask import (Flask, Response, jsonify, redirect, render_template, request,
                   session, stream_with_context, url_for)

from .config import BASE_DIR, load_config
from .scheduler import QueueTimeout, Scheduler
from .users import bootstrap_admin, verify_user


def _secret_key(cfg: dict) -> str:
    env = os.environ.get("AIENGINE_SECRET_KEY", "").strip()
    if env:
        return env
    if cfg.get("secret_key"):
        return str(cfg["secret_key"])
    path = BASE_DIR / ".secret_key"
    try:
        if path.exists():
            key = path.read_text(encoding="utf-8").strip()
            if key:
                return key
        key = secrets.token_hex(32)
        path.write_text(key + "\n", encoding="utf-8")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        return key
    except OSError:
        return secrets.token_hex(32)


def _csrf() -> str:
    token = session.get("_csrf")
    if not token:
        token = secrets.token_hex(24)
        session["_csrf"] = token
    return token


def _csrf_ok() -> bool:
    token = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token")
    return bool(token) and token == session.get("_csrf")


def _login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("user"):
            if request.path.startswith("/api/"):
                return jsonify({"error": "login required"}), 401
            return redirect(url_for("login"))
        return fn(*args, **kwargs)
    return wrapper


def create_app(cfg: dict | None = None) -> Flask:
    cfg = cfg or load_config()
    app = Flask(__name__,
                template_folder=str(BASE_DIR / "templates"),
                static_folder=str(BASE_DIR / "static"))
    app.secret_key = _secret_key(cfg)
    app.config.update(
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("AIENGINE_COOKIE_SECURE", "0") == "1",
        MAX_CONTENT_LENGTH=int(cfg.get("max_request_bytes") or 2 * 1024 * 1024),
    )
    app.config["MAIN_CFG"] = cfg

    scheduler = Scheduler(
        cfg.get("workers") or [],
        sticky_minutes=cfg.get("sticky_minutes", 30),
        queue_timeout_seconds=cfg.get("queue_timeout_seconds", 300),
        health_cache_seconds=cfg.get("health_cache_seconds", 5),
    )
    app.extensions["scheduler"] = scheduler
    bootstrap_admin(cfg)

    app.jinja_env.globals["csrf_token"] = _csrf

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        return resp

    @app.get("/healthz")
    def healthz():
        return jsonify({"ok": True})

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            if not _csrf_ok():
                return jsonify({"error": "bad csrf token"}), 400
            username = (request.form.get("username") or "").strip()
            password = request.form.get("password") or ""
            if verify_user(cfg, username, password):
                session.clear()
                session["user"] = username
                session["sid"] = uuid.uuid4().hex
                session["_csrf"] = secrets.token_hex(24)
                return redirect(url_for("index"))
            return render_template("login.html", error="Invalid username or password",
                                   csrf_token=_csrf()), 401
        return render_template("login.html", error=None, csrf_token=_csrf())

    @app.post("/logout")
    def logout():
        if not _csrf_ok():
            return jsonify({"error": "bad csrf token"}), 400
        session.clear()
        return redirect(url_for("login"))

    @app.get("/")
    @_login_required
    def index():
        return render_template("index.html", user=session.get("user"),
                               csrf_token=_csrf())

    @app.get("/api/health")
    @_login_required
    def api_health():
        return jsonify({"ok": True, "scheduler": scheduler.snapshot()})

    @app.post("/api/chat")
    @_login_required
    def api_chat():
        if not _csrf_ok():
            return jsonify({"error": "bad csrf token"}), 400
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "expected JSON object"}), 400

        sid = session.get("sid") or session.get("user") or "anonymous"
        try:
            worker = scheduler.acquire(sid)
        except QueueTimeout as e:
            return jsonify({"error": str(e)}), 503

        url = worker.url + "/v1/chat/completions"
        headers = {"Content-Type": "application/json"}
        headers.update(worker.headers())
        stream = bool(payload.get("stream"))

        if stream:
            try:
                upstream = requests.post(url, json=payload, headers=headers,
                                         stream=True, timeout=(10, 3600))
            except requests.RequestException as e:
                scheduler.mark_unhealthy(worker.name)
                scheduler.release(worker.name)
                return jsonify({"error": "worker unreachable: %s" % e}), 502
            if not (200 <= upstream.status_code < 300):
                body = upstream.content
                status = upstream.status_code
                ctype = upstream.headers.get("Content-Type", "application/json")
                upstream.close()
                scheduler.release(worker.name)
                return Response(body, status=status, content_type=ctype)

            def generate():
                try:
                    for chunk in upstream.iter_content(chunk_size=None):
                        if chunk:
                            yield chunk
                except Exception:
                    scheduler.mark_unhealthy(worker.name)
                finally:
                    try:
                        upstream.close()
                    except Exception:
                        pass
                    scheduler.release(worker.name)

            return Response(
                stream_with_context(generate()),
                status=upstream.status_code,
                content_type=upstream.headers.get("Content-Type", "text/event-stream"),
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            upstream = requests.post(url, json=payload, headers=headers,
                                     timeout=(10, 3600))
            body = upstream.content
            status = upstream.status_code
            ctype = upstream.headers.get("Content-Type", "application/json")
        except requests.RequestException as e:
            scheduler.mark_unhealthy(worker.name)
            return jsonify({"error": "worker unreachable: %s" % e}), 502
        finally:
            scheduler.release(worker.name)
        return Response(body, status=status, content_type=ctype)

    return app


app = create_app()


if __name__ == "__main__":
    cfg = app.config["MAIN_CFG"]
    app.run(host=cfg.get("host", "127.0.0.1"),
            port=int(cfg.get("port", 8000)),
            threaded=True)
