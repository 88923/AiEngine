#!/usr/bin/env python3
"""Interactive chat + affect test harness for the engine-level affect sampler.

Talks to llama-server over its OpenAI-compatible HTTP API. The server must be
started with the affect sampler enabled (--affect-beta / --affect-table ...);
this script can also spawn the server for you with --server + --model.

After every reply the script replays the affect state machine (the same decay +
per-token update the C++ sampler runs) over the tokenized reply and prints the
estimated state, so the effect of the engine flags can be observed directly.

Usage:
    python scripts/affect_chat.py --url http://127.0.0.1:8080
    python scripts/affect_chat.py --server build/bin/llama-server.exe \
        --model models/model.gguf --table models/model.affect.bin --beta 0.5
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def http_json(url: str, payload: dict | None = None, timeout: float = 300.0):
    data = None
    headers = {"Content-Type": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_table(path: str | None) -> list[float]:
    if not path:
        return []
    raw = Path(path).read_bytes()
    if len(raw) % 12 != 0:
        raise SystemExit(f"affect table size {len(raw)} is not a multiple of 12 bytes (vocab * 3 floats)")
    import array

    arr = array.array("f")
    arr.frombytes(raw)
    return list(arr)


def clamp(x: float) -> float:
    return max(-1.0, min(1.0, x))


class AffectState:
    """Python mirror of llama_sampler_affect (src/llama-sampler.cpp)."""

    def __init__(self, table: list[float], gain: float, half_life: float,
                 state: tuple[float, float, float], baseline: tuple[float, float, float]):
        self.table = table
        self.n_vocab = len(table) // 3
        self.gain = gain
        self.half_life = half_life
        self.v, self.a, self.d = state
        self.bv, self.ba, self.bd = baseline
        self.t_last = time.monotonic()

    def decay(self) -> None:
        now = time.monotonic()
        dt = now - self.t_last
        self.t_last = now
        if self.half_life > 0.0 and dt > 0.0:
            k = 0.5 ** (dt / self.half_life)
            self.v = self.bv + (self.v - self.bv) * k
            self.a = self.ba + (self.a - self.ba) * k
            self.d = self.bd + (self.d - self.bd) * k

    def accept_token(self, token: int) -> None:
        if not self.table or token < 0 or token >= self.n_vocab:
            return
        self.v = clamp(self.v + self.gain * self.table[token * 3 + 0])
        self.a = clamp(self.a + self.gain * self.table[token * 3 + 1])
        self.d = clamp(self.d + self.gain * self.table[token * 3 + 2])

    def bias(self, token: int, beta: float, clamp_abs: float = 1.5) -> float:
        if not self.table or token < 0 or token >= self.n_vocab:
            return 0.0
        base = token * 3
        b = beta * (self.v * self.table[base + 0] +
                    self.a * self.table[base + 1] +
                    self.d * self.table[base + 2])
        if clamp_abs > 0.0:
            b = max(-clamp_abs, min(clamp_abs, b))
        return b

    def reset(self) -> None:
        self.v, self.a, self.d = self.bv, self.ba, self.bd
        self.t_last = time.monotonic()

    def __str__(self) -> str:
        return f"v={self.v:+.3f} a={self.a:+.3f} d={self.d:+.3f}"


def wait_for_server(base: str, proc: subprocess.Popen | None, timeout: float = 120.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise SystemExit(f"server exited early with code {proc.returncode}")
        try:
            http_json(base + "/health", timeout=2.0)
            return
        except Exception:
            time.sleep(0.5)
    raise SystemExit("server did not become ready in time")


def main() -> int:
    ap = argparse.ArgumentParser(description="chat + affect test harness")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--server", help="path to llama-server executable (spawn it)")
    ap.add_argument("--model", help="model gguf (with --server)")
    ap.add_argument("--table", help="affect table .bin (for the state estimate)")
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--gain", type=float, default=0.02)
    ap.add_argument("--half-life", type=float, default=300.0)
    ap.add_argument("--clamp", type=float, default=1.5)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--valence", type=float, default=0.0)
    ap.add_argument("--arousal", type=float, default=0.0)
    ap.add_argument("--dominance", type=float, default=0.0)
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
               "--affect-half-life", str(args.half_life), "--affect-clamp", str(args.clamp),
               "--affect-temp", str(args.temp),
               "--affect-valence", str(args.valence),
               "--affect-arousal", str(args.arousal),
               "--affect-dominance", str(args.dominance)]
        if args.table:
            cmd += ["--affect-table", args.table]
        print("[starting]", " ".join(cmd))
        proc = subprocess.Popen(cmd)
        wait_for_server(base, proc)
        print("[server ready]", base)

    table = load_table(args.table)
    state = AffectState(table, args.gain, args.half_life,
                        (args.valence, args.arousal, args.dominance),
                        (0.0, 0.0, 0.0))

    messages: list[dict] = [{"role": "system", "content": args.system}]

    print("affect chat ready. commands: /reset /system <text> /state /beta <n> /quit")
    print(f"engine flags: beta={args.beta} gain={args.gain} half-life={args.half_life} clamp={args.clamp} temp={args.temp}")
    if table:
        print(f"affect table: {state.n_vocab} tokens")
    else:
        print("affect table: (none, state estimate disabled)")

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
            state.reset()
            print("[conversation reset]", state)
            continue
        if line.startswith("/system "):
            messages[:1] = [{"role": "system", "content": line[len("/system "):]}]
            print("[system message set]")
            continue
        if line.startswith("/beta "):
            try:
                args.beta = float(line[len("/beta "):])
                print(f"[beta = {args.beta}] (note: engine keeps its own --affect-beta; restart server to change it)")
            except ValueError:
                print("[bad number]")
            continue
        if line == "/state":
            print("[state]", state)
            continue
        if line == "/help":
            print("commands: /reset /system <text> /state /beta <n> /quit")
            continue

        messages.append({"role": "user", "content": line})
        try:
            resp = http_json(base + "/v1/chat/completions", {
                "messages": messages,
                "stream": False,
            })
        except Exception as e:
            print(f"[request failed: {e}]")
            continue

        msg = resp["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content")
        if reasoning:
            print("think> " + reasoning.strip().replace("\n", "\n       "))
        print("bot> " + content.strip())
        messages.append({"role": "assistant", "content": content})

        if table:
            try:
                toks = http_json(base + "/tokenize", {"content": content})["tokens"]
                state.decay()
                for t in toks:
                    state.accept_token(t)
                print("[affect ~]", state)
            except Exception as e:
                print(f"[tokenize failed: {e}]")

    if proc is not None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
