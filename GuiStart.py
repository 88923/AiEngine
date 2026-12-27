#!/usr/bin/env python3
"""GuiStart.py - one-command launcher and web GUI for AiEngine.

What it does:
  - finds llama-server and a model (or takes --model)
  - starts llama-server with the affect sampler flags
  - serves a small local web GUI (chat + emotion/chemical state bars)
  - opens the browser

Usage:
  python GuiStart.py
  python GuiStart.py --model models/DeepSeek-V4-Pro-Qwen3.5-9B-MTP-Q4_K_M.gguf --beta 0.5
  python GuiStart.py --no-gpu --beta 0.5 --no-browser

Python stdlib only. The GUI talks to the local proxy built into this script,
which forwards to llama-server on http://127.0.0.1:8080.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent

EMOTIONS = [
    "joy", "sadness", "anger", "fear", "anxiety", "disgust", "surprise",
    "curiosity", "excitement", "affection", "gratitude", "pride", "shame",
    "guilt", "hope", "calm", "boredom", "loneliness", "envy", "amusement",
    "embarrassment",
]

CHEMICALS = [
    "dopamine", "serotonin", "noradrenaline", "adrenaline", "cortisol",
    "oxytocin", "endorphin", "gaba", "glutamate", "acetylcholine",
    "testosterone", "melatonin", "vasopressin", "endocannabinoid",
    "dynorphin", "npy", "crh", "adenosine", "orexin", "glucose",
    "cytokines", "bdnf", "histamine", "prolactin",
]


def find_server() -> Path:
    for rel in ("build/bin/llama-server.exe", "build/bin/llama-server",
                "build/bin/Release/llama-server.exe"):
        p = ROOT / rel
        if p.exists():
            return p
    raise SystemExit("llama-server not found under build/bin - build it first (see README.md)")


def find_model(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            raise SystemExit(f"model not found: {p}")
        return p
    models = sorted((ROOT / "models").glob("*.gguf")) if (ROOT / "models").is_dir() else []
    if not models:
        raise SystemExit("no model given and no .gguf in ./models - pass --model path/to/model.gguf")
    for m in models:
        if "deepseek" in m.name.lower():
            return m
    return models[0]


def find_table(model: Path, explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = ROOT / p
        return p if p.exists() else None
    for cand in (model.with_suffix(".affect.bin"),
                 model.parent / (model.stem + ".affect.bin")):
        if cand.exists():
            return cand
    return None


def wait_health(base: str, proc: subprocess.Popen | None, timeout: float = 300.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise SystemExit(f"llama-server exited early (code {proc.returncode})")
        try:
            with urllib.request.urlopen(base + "/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise SystemExit("llama-server did not become ready in time")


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


INDEX_HTML = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>AiEngine affect console</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-monospace, Consolas, monospace; background: #101418; color: #d6e0ea; }
  .wrap { display: flex; height: 100vh; }
  .chat { flex: 1 1 auto; display: flex; flex-direction: column; min-width: 0; }
  .head { padding: 8px 12px; border-bottom: 1px solid #23303c; font-size: 13px; color: #8fa6ba; }
  .log { flex: 1 1 auto; overflow-y: auto; padding: 12px; }
  .msg { margin: 8px 0; padding: 8px 10px; border-radius: 6px; white-space: pre-wrap; word-break: break-word; font-size: 14px; }
  .user { background: #1d2b3a; margin-left: 15%; }
  .bot  { background: #18212a; margin-right: 10%; }
  .think { color: #7f93a6; font-size: 12px; border-left: 2px solid #33475a; padding-left: 8px; margin-bottom: 6px; white-space: pre-wrap; }
  .compose { display: flex; gap: 8px; padding: 10px; border-top: 1px solid #23303c; }
  textarea { flex: 1; height: 54px; resize: vertical; background: #0c1116; color: #d6e0ea; border: 1px solid #2b3a49; border-radius: 6px; padding: 8px; font: inherit; }
  button { background: #2b5d8a; color: #fff; border: 0; border-radius: 6px; padding: 8px 14px; cursor: pointer; font: inherit; }
  button:disabled { opacity: .45; cursor: default; }
  button.small { padding: 4px 8px; font-size: 12px; background: #2a3a49; }
  .side { width: 340px; flex: 0 0 340px; border-left: 1px solid #23303c; overflow-y: auto; padding: 10px 12px; font-size: 12px; }
  .side h3 { margin: 14px 0 6px; font-size: 12px; text-transform: uppercase; letter-spacing: .08em; color: #7f93a6; }
  .stat { display: flex; justify-content: space-between; margin: 2px 0; color: #b6c6d6; }
  .row { display: grid; grid-template-columns: 96px 1fr 34px; gap: 6px; align-items: center; margin: 2px 0; }
  .bar { height: 9px; background: #1a242e; border-radius: 3px; overflow: hidden; }
  .bar > i { display: block; height: 100%; width: 0%; background: #3d8bd4; }
  .bar.neg > i { background: #d45c5c; }
  .val { text-align: right; color: #93a7ba; }
  .note { color: #8a9b86; margin: 6px 0; white-space: pre-wrap; }
  .err { color: #d98a8a; white-space: pre-wrap; }
  @media (max-width: 860px) { .wrap { flex-direction: column; } .side { width: auto; flex: 0 0 auto; border-left: 0; border-top: 1px solid #23303c; } }
</style>
</head>
<body>
<div class="wrap">
  <div class="chat">
    <div class="head" id="head">AiEngine affect console</div>
    <div class="log" id="log"></div>
    <div class="compose">
      <textarea id="input" placeholder="type a message and press Ctrl+Enter"></textarea>
      <button id="send" onclick="send()">Send</button>
      <button class="small" onclick="resetChat()">Reset chat</button>
    </div>
  </div>
  <div class="side">
    <div class="stat"><span>charge</span><span id="s-charge">-</span></div>
    <div class="stat"><span>temperature</span><span id="s-temp">-</span></div>
    <div class="stat"><span>affect endpoint</span><span id="s-aff">-</span></div>
    <h3>Emotions</h3>
    <div id="emo"></div>
    <h3>Chemicals</h3>
    <div id="chem"></div>
    <div class="note" id="note"></div>
  </div>
</div>
<script>
let history = [];
let busy = false;

function el(id) { return document.getElementById(id); }

function addMsg(cls, text) {
  const d = document.createElement("div");
  d.className = "msg " + cls;
  d.textContent = text;
  el("log").appendChild(d);
  el("log").scrollTop = el("log").scrollHeight;
  return d;
}

function makeBars(container, names, prefix) {
  const root = el(container);
  root.innerHTML = "";
  for (const n of names) {
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML = '<span>' + n + '</span><div class="bar" id="' + prefix + n + '"><i></i></div><span class="val" id="v' + prefix + n + '">0</span>';
    root.appendChild(row);
  }
}

function setBars(names, prefix, obj) {
  if (!obj) return;
  for (const n of names) {
    let v = Array.isArray(obj) ? obj[names.indexOf(n)] : (obj[n] !== undefined ? obj[n] : 0);
    v = Math.max(0, Math.min(1, Number(v) || 0));
    const bar = el(prefix + n);
    if (bar) bar.querySelector("i").style.width = (v * 100).toFixed(1) + "%";
    const val = el("v" + prefix + n);
    if (val) val.textContent = v.toFixed(2);
  }
}

async function refreshConfig() {
  const r = await fetch("/api/config");
  const c = await r.json();
  makeBars("emo", c.emotions, "emo-");
  makeBars("chem", c.chemicals, "chem-");
  el("head").textContent = "AiEngine affect console  |  model: " + c.model + "  |  beta=" + c.beta + "  temp_k=" + c.temp_k;
}

async function refreshAffect() {
  try {
    const r = await fetch("/api/affect");
    const a = await r.json();
    if (a.available === false) {
      el("s-aff").textContent = "not available yet";
      el("note").textContent = a.note || "engine /affect endpoint is not implemented yet";
      return;
    }
    el("s-aff").textContent = "ok";
    el("s-charge").textContent = (a.charge !== undefined ? Number(a.charge).toFixed(3) : "-");
    el("s-temp").textContent = (a.temperature !== undefined ? Number(a.temperature).toFixed(3) : "-");
    setBars(EMOTIONS, "emo-", a.emotions);
    setBars(CHEMICALS, "chem-", a.chemicals);
    el("note").textContent = a.last_event || "";
  } catch (e) {
    el("s-aff").textContent = "error";
  }
}

async function send() {
  if (busy) return;
  const inp = el("input");
  const text = inp.value.trim();
  if (!text) return;
  inp.value = "";
  busy = true;
  el("send").disabled = true;
  addMsg("user", text);
  history.push({ role: "user", content: text });
  const bot = addMsg("bot", "thinking...");
  try {
    const r = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: history, stream: false }),
    });
    const j = await r.json();
    if (j.error) {
      bot.textContent = "error: " + (j.error.message || JSON.stringify(j.error));
    } else {
      const m = j.choices[0].message;
      bot.textContent = "";
      if (m.reasoning_content) {
        const t = document.createElement("div");
        t.className = "think";
        t.textContent = m.reasoning_content.trim();
        bot.appendChild(t);
      }
      const body = document.createElement("div");
      body.textContent = (m.content || "").trim();
      bot.appendChild(body);
      history.push({ role: "assistant", content: m.content || "" });
    }
  } catch (e) {
    bot.textContent = "request failed: " + e;
  }
  busy = false;
  el("send").disabled = false;
  el("log").scrollTop = el("log").scrollHeight;
  refreshAffect();
}

function resetChat() {
  history = [];
  el("log").innerHTML = "";
  refreshAffect();
}

el("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); send(); }
});

const EMOTIONS = __EMOTIONS__;
const CHEMICALS = __CHEMICALS__;

refreshConfig().then(() => refreshAffect());
setInterval(refreshAffect, 2500);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    cfg: dict = {}

    def log_message(self, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:
            pass

    def _read_body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n > 0 else b""

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            html = (INDEX_HTML
                    .replace("__EMOTIONS__", json.dumps(EMOTIONS))
                    .replace("__CHEMICALS__", json.dumps(CHEMICALS)))
            self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/config":
            self._send(200, json.dumps({
                "emotions": EMOTIONS,
                "chemicals": CHEMICALS,
                "model": self.cfg.get("model", ""),
                "beta": self.cfg.get("beta", 0),
                "temp_k": self.cfg.get("temp_k", 0),
            }).encode())
            return
        if path == "/api/health":
            code, body = http_json(self.cfg["server_url"] + "/health", timeout=10)
            self._send(code, body.encode())
            return
        if path == "/api/affect":
            code, body = http_json(self.cfg["server_url"] + "/affect", timeout=10)
            if 200 <= code < 300:
                try:
                    j = json.loads(body)
                except Exception:
                    j = {"raw": body}
                j["available"] = True
                self._send(200, json.dumps(j).encode())
            elif code == 404:
                self._send(200, json.dumps({
                    "available": False,
                    "note": "llama-server has no /affect endpoint yet (phase 2 of the affect plan)",
                }).encode())
            else:
                self._send(200, json.dumps({"available": False, "note": f"/affect returned {code}: {body[:200]}"}).encode())
            return
        self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        raw = self._read_body()
        if path == "/api/chat":
            try:
                payload = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception:
                self._send(400, b'{"error":"bad json"}')
                return
            code, body = http_json(self.cfg["server_url"] + "/v1/chat/completions", payload)
            self._send(code, body.encode())
            return
        if path == "/api/affect":
            code, body = http_json(self.cfg["server_url"] + "/affect", json.loads(raw.decode("utf-8")) if raw else {}, method="POST")
            self._send(code, body.encode())
            return
        if path == "/api/quit":
            self._send(200, b'{"ok":true}')
            threading.Thread(target=self.cfg["quit"], daemon=True).start()
            return
        self._send(404, b'{"error":"not found"}')


def main() -> int:
    ap = argparse.ArgumentParser(description="AiEngine launcher + affect GUI")
    ap.add_argument("--model", help="path to model gguf (default: pick from models/)")
    ap.add_argument("--server", help="path to llama-server executable")
    ap.add_argument("--server-port", type=int, default=8080)
    ap.add_argument("--gui-port", type=int, default=8077)
    ap.add_argument("--ctx-size", type=int, default=8192)
    ap.add_argument("--ngl", type=int, default=99, help="number of GPU layers (-ngl)")
    ap.add_argument("--no-gpu", action="store_true", help="run CPU only (-ngl 0)")
    ap.add_argument("--beta", type=float, default=0.5, help="affect logit bias strength (0 = off)")
    ap.add_argument("--temp-k", type=float, default=0.5, help="affect temperature modulation")
    ap.add_argument("--gain", type=float, default=0.5, help="affect stimulus gain")
    ap.add_argument("--clamp", type=float, default=1.5, help="affect max abs logit bias")
    ap.add_argument("--table", help="affect table .bin (default: next to the model)")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-start-server", action="store_true", help="connect to an already running llama-server")
    args = ap.parse_args()

    server_url = f"http://127.0.0.1:{args.server_port}"
    proc = None
    ngl = 0 if args.no_gpu else args.ngl

    if not args.no_start_server:
        server_exe = Path(args.server) if args.server else find_server()
        model = find_model(args.model)
        table = find_table(model, args.table)

        cmd = [str(server_exe), "-m", str(model),
               "--port", str(args.server_port),
               "--ctx-size", str(args.ctx_size),
               "-ngl", str(ngl)]
        if args.beta != 0.0:
            cmd += ["--affect-beta", str(args.beta), "--affect-temp", str(args.temp_k),
                    "--affect-gain", str(args.gain), "--affect-clamp", str(args.clamp)]
            if table:
                cmd += ["--affect-table", str(table)]
        print("starting:", " ".join(cmd))
        proc = subprocess.Popen(cmd)
        wait_health(server_url, proc)
        print("llama-server ready at", server_url)
    else:
        model = Path(args.model) if args.model else Path("")
        print("using already running server at", server_url)

    gui_url = f"http://127.0.0.1:{args.gui_port}/"
    stop_event = threading.Event()

    httpd_holder = {}

    def quit_all():
        stop_event.set()
        try:
            httpd_holder["httpd"].shutdown()
        except Exception:
            pass

    Handler.cfg = {
        "server_url": server_url,
        "model": model.name if model is not None else "",
        "beta": args.beta,
        "temp_k": args.temp_k,
        "quit": quit_all,
    }

    httpd = ThreadingHTTPServer(("127.0.0.1", args.gui_port), Handler)
    httpd_holder["httpd"] = httpd
    print("GUI at", gui_url)

    if not args.no_browser:
        try:
            webbrowser.open(gui_url)
        except Exception:
            pass

    try:
        httpd.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            httpd.server_close()
        except Exception:
            pass
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
