#!/usr/bin/env python3
"""GuiStart.py - one-command launcher, builder and web GUI for AiEngine.

What it does (all automatic):
  1. builds llama-server if it is not built yet (finds MSVC + cmake + ninja, CUDA auto)
  2. finds a model, or downloads one from Hugging Face if none is in ./models
  3. builds the affect table for the model if it is missing (scripts/build_affect_table.py)
  4. starts llama-server with the affect sampler flags
  5. serves a local web GUI (chat + emotion/chemical state bars) and opens the browser

Usage:
  python GuiStart.py
  python GuiStart.py --model models/model.gguf --beta 0.5
  python GuiStart.py --no-gpu --quant Q4_K_M
  python GuiStart.py --setup-only          (build + model + table only)

Python stdlib only. GUI proxies to llama-server on http://127.0.0.1:8080.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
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

sys.path.insert(0, str(ROOT / "scripts"))
try:
    import identity as identity_mod
except Exception:
    identity_mod = None

HF_DEFAULT_REPO = "Jackrong/DeepSeek-V4-Pro-Qwen3.5-9B-MTP-GGUF"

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


# ----------------------------------------------------------------------------- build

def find_server() -> Path | None:
    for rel in ("build/bin/llama-server.exe", "build/bin/llama-server",
                "build/bin/Release/llama-server.exe"):
        p = ROOT / rel
        if p.exists():
            return p
    return None


def find_vcvars() -> Path | None:
    if os.name != "nt":
        return None
    roots: list[Path] = []
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.exists():
        try:
            out = subprocess.run(
                [str(vswhere), "-latest", "-products", "*",
                 "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                 "-property", "installationPath", "-nologo"],
                capture_output=True, text=True, timeout=30)
            for line in out.stdout.splitlines():
                line = line.strip()
                if line:
                    roots.append(Path(line))
        except Exception:
            pass
    for base in (r"C:\Program Files\Microsoft Visual Studio\2022",
                 r"C:\Program Files (x86)\Microsoft Visual Studio\2022"):
        p = Path(base)
        if p.is_dir():
            for sub in ("BuildTools", "Community", "Professional", "Enterprise"):
                roots.append(p / sub)
    for r in roots:
        cand = r / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        if cand.exists():
            return cand
    return None


def find_cmake() -> Path | None:
    exe = shutil.which("cmake")
    if exe:
        return Path(exe)
    vcv = find_vcvars()
    if vcv is not None:
        # <install>/VC/Auxiliary/Build/vcvars64.bat -> <install>
        root = vcv.parents[3]
        cand = root / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "CMake" / "bin" / "cmake.exe"
        if cand.exists():
            return cand
    for cand in (Path(r"C:\Program Files\CMake\bin\cmake.exe"),
                 Path(r"C:\Program Files (x86)\CMake\bin\cmake.exe")):
        if cand.exists():
            return cand
    return None


def find_ninja() -> Path | None:
    exe = shutil.which("ninja")
    if exe:
        return Path(exe)
    vcv = find_vcvars()
    if vcv is not None:
        root = vcv.parents[3]
        cand = root / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "Ninja" / "ninja.exe"
        if cand.exists():
            return cand
    return None


def ensure_server(args) -> Path:
    srv = find_server()
    if srv is not None and not args.rebuild:
        return srv
    if args.no_build:
        raise SystemExit("llama-server not built and --no-build was given (run without it or build manually)")

    cmake = find_cmake()
    if cmake is None:
        raise SystemExit("cmake not found - install CMake or Visual Studio Build Tools")

    use_cuda = (not args.no_cuda) and (
        shutil.which("nvcc") is not None or bool(os.environ.get("CUDA_PATH")))

    print("[build] configuring (cuda=%s)..." % ("ON" if use_cuda else "OFF"))
    cfg = [str(cmake), "-S", str(ROOT), "-B", str(ROOT / "build"),
           "-DCMAKE_BUILD_TYPE=Release",
           "-DGGML_CUDA=" + ("ON" if use_cuda else "OFF"),
           "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_TOOLS=ON", "-DLLAMA_BUILD_COMMON=ON"]

    if os.name == "nt":
        vcv = find_vcvars()
        if vcv is None:
            raise SystemExit("no MSVC toolchain found (need Visual Studio Build Tools with C++ tools)")
        ninja = find_ninja()
        if ninja is not None:
            cfg += ["-G", "Ninja"]
        cmdline = 'call "%s" >nul && %s && "%s" --build "%s" --target llama-server' % (
            vcv, subprocess.list2cmdline(cfg), cmake, ROOT / "build")
        r = subprocess.run(["cmd", "/c", cmdline])
    else:
        if shutil.which("ninja"):
            cfg += ["-G", "Ninja"]
        r = subprocess.run(cfg)
        if r.returncode == 0:
            r = subprocess.run([str(cmake), "--build", str(ROOT / "build"), "--target", "llama-server"])
    if r.returncode != 0:
        raise SystemExit("build of llama-server failed")
    srv = find_server()
    if srv is None:
        raise SystemExit("build finished but llama-server was not found under build/bin")
    print("[build] llama-server ready:", srv)
    return srv


# ----------------------------------------------------------------------------- model download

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


def find_local_model(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            raise SystemExit("model not found: %s" % p)
        return p
    models = sorted((ROOT / "models").glob("*.gguf")) if (ROOT / "models").is_dir() else []
    models = [m for m in models if "mmproj" not in m.name.lower()]
    if not models:
        return None
    for m in models:
        if "deepseek" in m.name.lower():
            return m
    return models[0]


def hf_pick_file(repo: str, quant: str) -> str:
    url = "https://huggingface.co/api/models/%s" % repo
    req = urllib.request.Request(url, headers={"User-Agent": "AiEngine-GuiStart"})
    with urllib.request.urlopen(req, timeout=60) as r:
        info = json.loads(r.read().decode("utf-8"))
    files = [s.get("rfilename", "") for s in info.get("siblings", [])]
    ggufs = [f for f in files if f.endswith(".gguf") and "mmproj" not in f.lower()]
    if not ggufs:
        raise SystemExit("no gguf files in %s" % repo)
    hit = [f for f in ggufs if quant.lower() in f.lower()]
    if hit:
        return hit[0]
    print("[model] %s not found in repo, using %s" % (quant, ggufs[0]))
    return ggufs[0]


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "AiEngine-GuiStart"})
    print("[model] downloading %s" % url)
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        last_print = 0
        while True:
            chunk = r.read(4 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if got - last_print >= 250 * 1024 * 1024 or (total and got == total):
                last_print = got
                if total:
                    print("[model]   %.0f / %.0f MB (%.0f%%)" % (got / 1e6, total / 1e6, 100.0 * got / total))
                else:
                    print("[model]   %.0f MB" % (got / 1e6))
    tmp.replace(dest)
    print("[model] saved", dest)


def ensure_model(args) -> Path:
    m = find_local_model(args.model)
    if m is not None:
        return m
    if args.no_download:
        raise SystemExit("no model found in ./models and --no-download was given - pass --model path/to/model.gguf")
    fname = args.hf_file or hf_pick_file(args.hf_repo, args.quant)
    dest = ROOT / "models" / fname
    download_file("https://huggingface.co/%s/resolve/main/%s" % (args.hf_repo, fname), dest)
    return dest


def find_table(model: Path, explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = ROOT / p
        return p if p.exists() else None
    for cand in (model.with_suffix(".affect.bin"), model.parent / (model.stem + ".affect.bin")):
        if cand.exists():
            return cand
    return None


def ensure_table(model: Path, args) -> Path | None:
    t = find_table(model, args.table)
    if t is not None:
        return t
    script = ROOT / "scripts" / "build_affect_table.py"
    if args.no_table or not script.exists():
        return None
    # the builder needs numpy; try to install it if missing
    chk = subprocess.run([sys.executable, "-c", "import numpy"], capture_output=True)
    if chk.returncode != 0:
        print("[table] numpy missing, trying: pip install numpy")
        subprocess.run([sys.executable, "-m", "pip", "install", "--user", "numpy"])
    out = model.with_suffix(".affect.bin")
    print("[table] building %s" % out)
    r = subprocess.run([sys.executable, str(script), "--model", str(model), "--out", str(out)])
    if r.returncode != 0 or not out.exists():
        print("[table] WARN: affect table build failed - the engine will run without a table")
        return None
    return out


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
  .val { text-align: right; color: #93a7ba; }
  .note { color: #8a9b86; margin: 6px 0; white-space: pre-wrap; }
  .ctl { display: flex; gap: 4px; margin: 4px 0; align-items: center; }
  .sel, .num, .txt { background: #0c1116; color: #d6e0ea; border: 1px solid #2b3a49; border-radius: 4px; padding: 3px 5px; font: inherit; font-size: 12px; }
  .num { width: 52px; }
  .txt { flex: 1; min-width: 0; }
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
    <div class="note" id="identity"></div>
    <div class="stat"><span>charge</span><span id="s-charge">-</span></div>
    <div class="stat"><span>temperature</span><span id="s-temp">-</span></div>
    <div class="stat"><span>affect endpoint</span><span id="s-aff">-</span></div>
    <div class="stat"><span>state has data</span><span id="s-has">-</span></div>
    <h3>Controls</h3>
    <div class="ctl">
      <button class="small" onclick="resetAffect()">Reset emotions</button>
      <select id="inj-emo" class="sel"></select>
      <input id="inj-val" class="num" type="number" min="0" max="1" step="0.1" value="0.5">
      <button class="small" onclick="injectEmotion()">Inject</button>
    </div>
    <div class="ctl">
      <input id="inj-text" class="txt" placeholder="text to appraise through the table">
      <button class="small" onclick="injectText()">Appraise</button>
    </div>
    <div class="ctl">
      <button class="small" onclick="appraiseRound()">Appraise last user message</button>
    </div>
    <div class="ctl">
      <select id="inj-reg" class="sel"></select>
      <input id="reg-val" class="num" type="number" min="0" max="1" step="0.1" value="0.5">
      <button class="small" onclick="setRegard()">Set regard</button>
    </div>
    <h3>Regard (user)</h3>
    <div id="reg"></div>
    <h3>Emotions</h3>
    <div id="emo"></div>
    <h3>Chemicals</h3>
    <div id="chem"></div>
    <div class="note" id="note"></div>
  </div>
</div>
<script>
let history = [{ role: "system", content: IDENTITY }];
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
function showIdentity() {
  const i = IDENTITY_INFO || {};
  el("identity").textContent = (i.name || "?") + ", " + (i.age || "?") + " - " + (i.occupation || "?") + ", " + (i.city || "?");
}

async function refreshConfig() {
  showIdentity();
  const r = await fetch("/api/config");
  const c = await r.json();
  makeBars("emo", c.emotions, "emo-");
  makeBars("chem", c.chemicals, "chem-");
  makeBars("reg", REGARD, "reg-");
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
    el("s-has").textContent = a.has_state ? "yes" : "no";
    el("s-charge").textContent = (a.charge !== undefined ? Number(a.charge).toFixed(3) : "-");
    el("s-temp").textContent = (a.temperature !== undefined ? Number(a.temperature).toFixed(3) : "-");
    setBars(EMOTIONS, "emo-", a.emotions);
    setBars(CHEMICALS, "chem-", a.chemicals);
    setBars(REGARD, "reg-", a.regard);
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
  history = [{ role: "system", content: IDENTITY }];
  el("log").innerHTML = "";
  refreshAffect();
}
el("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); send(); }
});
const EMOTIONS = __EMOTIONS__;
const CHEMICALS = __CHEMICALS__;
const REGARD = ["trust", "respect", "affection", "familiarity"];
const IDENTITY = __IDENTITY__;
const IDENTITY_INFO = __IDENTITY_INFO__;

function fillEmoSelect() {
  const sel = el("inj-emo");
  if (!sel || sel.options.length) return;
  for (const e of EMOTIONS) {
    const o = document.createElement("option");
    o.value = e;
    o.textContent = e;
    sel.appendChild(o);
  }
  const rsel = el("inj-reg");
  if (rsel && !rsel.options.length) {
    for (const r of REGARD) {
      const o = document.createElement("option");
      o.value = r;
      o.textContent = r;
      rsel.appendChild(o);
    }
  }
}
function setRegard() {
  const name = el("inj-reg").value;
  const v = Number(el("reg-val").value) || 0;
  const reg = {}; reg[name] = v;
  affectPost({ action: "set_regard", regard: reg });
}
async function affectPost(payload) {
  try {
    const r = await fetch("/api/affect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const j = await r.json();
    el("note").textContent = j.error ? ("error: " + (j.error.message || JSON.stringify(j.error))) : JSON.stringify(j);
  } catch (e) {
    el("note").textContent = "request failed: " + e;
  }
  refreshAffect();
}
function resetAffect() { affectPost({ action: "reset" }); }
function injectEmotion() {
  const name = el("inj-emo").value;
  const v = Number(el("inj-val").value) || 0;
  const emo = {}; emo[name] = v;
  affectPost({ action: "inject_emotion", emotions: emo });
}
function injectText() {
  const t = el("inj-text").value.trim();
  if (!t) return;
  affectPost({ action: "appraise", text: t });
}
function appraiseRound() {
  for (let i = history.length - 1; i >= 0; i--) {
    if (history[i].role === "user") {
      affectPost({ action: "appraise", text: history[i].content });
      return;
    }
  }
  el("note").textContent = "no user message yet";
}

fillEmoSelect();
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
                    .replace("__CHEMICALS__", json.dumps(CHEMICALS))
                    .replace("__IDENTITY__", json.dumps(self.cfg.get("identity_prompt", "")))
                    .replace("__IDENTITY_INFO__", json.dumps(self.cfg.get("identity_info", {}))))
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
                self._send(200, json.dumps({"available": False, "note": "/affect returned %s: %s" % (code, body[:200])}).encode())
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
    ap.add_argument("--model", help="path to model gguf (default: pick from models/ or download)")
    ap.add_argument("--server", help="path to llama-server executable")
    ap.add_argument("--server-port", type=int, default=8080)
    ap.add_argument("--gui-port", type=int, default=8077)
    ap.add_argument("--ctx-size", type=int, default=8192)
    ap.add_argument("--ngl", type=int, default=99, help="number of GPU layers (-ngl)")
    ap.add_argument("--no-gpu", action="store_true", help="run CPU only (-ngl 0)")
    ap.add_argument("--beta", type=float, default=0.5, help="affect logit bias strength (0 = off)")
    ap.add_argument("--temp-k", type=float, default=0.5, help="affect temperature modulation")
    ap.add_argument("--gain", type=float, default=1.0, help="affect stimulus gain")
    ap.add_argument("--clamp", type=float, default=1.5, help="affect max abs logit bias")
    ap.add_argument("--length", type=float, default=2.0, help="affect emotion -> length control (EOS bias strength, 0 = off)")
    ap.add_argument("--state-file", default="data/affect_state.json", help="persist affect state here between runs ('' = off)")
    ap.add_argument("--table", help="affect table .bin (default: next to the model)")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-start-server", action="store_true", help="connect to an already running llama-server")
    ap.add_argument("--no-build", action="store_true", help="never build llama-server")
    ap.add_argument("--rebuild", action="store_true", help="force a rebuild of llama-server")
    ap.add_argument("--no-cuda", action="store_true", help="never enable CUDA in the build")
    ap.add_argument("--no-download", action="store_true", help="never download a model")
    ap.add_argument("--no-table", action="store_true", help="never build the affect table")
    ap.add_argument("--setup-only", action="store_true", help="build + model + table only, do not start")
    ap.add_argument("--hf-repo", default=HF_DEFAULT_REPO, help="Hugging Face repo for the model download")
    ap.add_argument("--hf-file", help="exact file name in --hf-repo (default: pick by --quant)")
    ap.add_argument("--quant", default="Q4_K_M", help="quant marker to pick the file (default Q4_K_M)")
    args = ap.parse_args()

    server_url = "http://127.0.0.1:%d" % args.server_port
    proc = None
    ngl = 0 if args.no_gpu else args.ngl
    model = None
    table = None

    # human identity: generated once into data/identity.json
    idt = {}
    idt_prompt = "I am a helpful person."
    if identity_mod is not None:
        try:
            idt = identity_mod.load_or_create()
            idt_prompt = identity_mod.prompt(idt)
            # identity temperament seeds the affect baseline (only when the state file is new)
            if args.state_file and not Path(args.state_file).exists():
                p = Path(args.state_file)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({"baselines": identity_mod.temperament_baselines(idt)}, indent=2), encoding="utf-8")
                print("[identity] %s; temperament written to %s" % (idt.get("name"), p))
        except Exception as e:
            print("[identity] failed: %s" % e)

    if not args.no_start_server:
        server_exe = Path(args.server) if args.server else ensure_server(args)
        model = ensure_model(args)
        table = ensure_table(model, args)
        if args.setup_only:
            print("[setup] done: server=%s model=%s table=%s" % (server_exe, model, table))
            return 0

        cmd = [str(server_exe), "-m", str(model),
               "--port", str(args.server_port),
               "--ctx-size", str(args.ctx_size),
               "-ngl", str(ngl)]
        if args.beta != 0.0:
            cmd += ["--affect-beta", str(args.beta), "--affect-temp", str(args.temp_k),
                    "--affect-gain", str(args.gain), "--affect-clamp", str(args.clamp)]
            if args.length:
                cmd += ["--affect-length", str(args.length)]
            if args.state_file:
                cmd += ["--affect-state", args.state_file]
            if table:
                cmd += ["--affect-table", str(table)]
        print("starting:", " ".join(cmd))
        proc = subprocess.Popen(cmd)
        wait_health(server_url, proc)
        print("llama-server ready at", server_url)
    else:
        print("using already running server at", server_url)

    gui_url = "http://127.0.0.1:%d/" % args.gui_port
    httpd_holder: dict = {}

    def quit_all():
        try:
            httpd_holder["httpd"].shutdown()
        except Exception:
            pass

    Handler.cfg = {
        "server_url": server_url,
        "model": model.name if model is not None else "",
        "beta": args.beta,
        "temp_k": args.temp_k,
        "identity_prompt": idt_prompt,
        "identity_info": {k: idt.get(k) for k in ("name", "age", "occupation", "city", "height_cm", "weight_kg") if k in idt},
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
