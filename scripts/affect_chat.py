#!/usr/bin/env python3
# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""Console chat harness for the engine-level affect sampler.

Talks to llama-server over its OpenAI-compatible HTTP API. Start the server
with the affect flags (or let this script spawn it with --server + --model).

Usage:
    python scripts/affect_chat.py --url http://127.0.0.1:8080
    python scripts/affect_chat.py --server build/bin/llama-server.exe \
        --model models/model.gguf --table models/model.affect.bin --beta 0.5
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request


def http_json(url: str, payload: dict | None = None, timeout: float = 300.0):
    data = None
    headers = {"Content-Type": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_for_server(base: str, proc: subprocess.Popen | None, timeout: float = 300.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise SystemExit("server exited early with code %s" % proc.returncode)
        try:
            http_json(base + "/health", timeout=2.0)
            return
        except Exception:
            time.sleep(0.5)
    raise SystemExit("server did not become ready in time")


def main() -> int:
    ap = argparse.ArgumentParser(description="chat harness for the affect sampler")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--server", help="path to llama-server executable (spawn it)")
    ap.add_argument("--model", help="model gguf (with --server)")
    ap.add_argument("--table", help="affect table .bin (with --server)")
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--temp-k", type=float, default=0.5)
    ap.add_argument("--clamp", type=float, default=1.5)
    ap.add_argument("--ctx-size", type=int, default=8192)
    ap.add_argument("--n-gpu-layers", type=int, default=99)
    ap.add_argument("--system", default="You are a helpful assistant.")
    args = ap.parse_args()

    base = args.url.rstrip("/")
    proc = None
    if args.server:
        if not args.model:
            raise SystemExit("--server needs --model")
        cmd = [args.server, "-m", args.model, "--port", "8080",
               "--ctx-size", str(args.ctx_size), "-ngl", str(args.n_gpu_layers),
               "--affect-beta", str(args.beta), "--affect-gain", str(args.gain),
               "--affect-temp", str(args.temp_k), "--affect-clamp", str(args.clamp)]
        if args.table:
            cmd += ["--affect-table", args.table]
        print("[starting]", " ".join(cmd))
        proc = subprocess.Popen(cmd)
        wait_for_server(base, proc)
        print("[server ready]", base)

    messages = [{"role": "system", "content": args.system}]
    print("affect chat ready. commands: /reset /system <text> /quit")

    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/reset":
            messages = messages[:1]
            print("[conversation reset]")
            continue
        if line.startswith("/system "):
            messages[:1] = [{"role": "system", "content": line[len("/system "):]}]
            print("[system message set]")
            continue
        if line == "/help":
            print("commands: /reset /system <text> /quit")
            continue

        messages.append({"role": "user", "content": line})
        try:
            resp = http_json(base + "/v1/chat/completions", {"messages": messages, "stream": False})
        except Exception as e:
            print("[request failed: %s]" % e)
            continue

        msg = resp["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content")
        if reasoning:
            print("think> " + reasoning.strip().replace("\n", "\n       "))
        print("bot> " + content.strip())
        messages.append({"role": "assistant", "content": content})

    if proc is not None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
