# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""Local web GUI: proxies llama-server, shows affect bars, offers controls."""

import hmac
import http.client
import json
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .spec import EMOTIONS, CHEMICALS
from .util import http_json

# the chat request in flight, so /api/cancel can drop it
_CHAT = {"conn": None, "cancelled": False}
_CHAT_LOCK = threading.Lock()


def chat_json(url: str, payload: dict, timeout: float = 3600.0, api_key: str | None = None):
    """POST a chat request and keep the connection, so it can be closed on /api/cancel.

    llama-server cancels a generation when the client that asked for it drops the
    connection, so shutting this socket down from another thread stops the reply.
    """
    u = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    try:
        conn.connect()
    except Exception as e:
        return 502, json.dumps({"error": {"message": str(e)}})
    with _CHAT_LOCK:
        _CHAT["conn"] = conn
        _CHAT["cancelled"] = False
    try:
        conn.request("POST", u.path or "/", body=body, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        if _CHAT["cancelled"]:
            return 499, json.dumps({"error": {"message": "cancelled"}})
        return 502, json.dumps({"error": {"message": str(e)}})
    finally:
        with _CHAT_LOCK:
            if _CHAT["conn"] is conn:
                _CHAT["conn"] = None
        try:
            conn.close()
        except Exception:
            pass


def chat_cancel() -> bool:
    """Drop the chat request in flight (no-op when there is none)."""
    with _CHAT_LOCK:
        conn = _CHAT["conn"]
        if conn is None:
            return False
        _CHAT["cancelled"] = True
    try:
        if conn.sock is not None:
            conn.sock.shutdown(socket.SHUT_RDWR)
    except Exception:
        pass
    try:
        conn.close()
    except Exception:
        pass
    return True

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
      <textarea id="input" placeholder="type a message, Enter sends (Ctrl+Enter for a new line)"></textarea>
      <button id="send" onclick="send()">Send</button>
      <button id="stop" class="small" onclick="cancelSend()" disabled>Stop</button>
      <button class="small" onclick="resetChat()">Reset chat</button>
    </div>
  </div>
  <div class="side">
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
      <select id="inj-reg" class="sel"></select>
      <input id="reg-val" class="num" type="number" min="-1" max="1" step="0.1" value="0">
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
const EMOTIONS = __EMOTIONS__;
const CHEMICALS = __CHEMICALS__;
const REGARD = ["trust", "respect", "affection", "fear", "familiarity"];
const DEBUG = __DEBUG__;
let history = [{ role: "system", content: "" }];
let selfNote = "";
let busy = false;
let abortCtl = null;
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
function setBars(names, prefix, obj, bipolar) {
  if (!obj) return;
  for (const n of names) {
    let v = Number(Array.isArray(obj) ? obj[names.indexOf(n)] : (obj[n] !== undefined ? obj[n] : 0)) || 0;
    // regard is bipolar (-1 .. +1, neutral at the middle) except familiarity (0 .. 1)
    const signed = !!bipolar && n !== "familiarity";
    if (signed) v = Math.max(-1, Math.min(1, v));
    else v = Math.max(0, Math.min(1, v));
    const frac = signed ? (v + 1) / 2 : v;
    const bar = el(prefix + n);
    if (bar) bar.querySelector("i").style.width = (frac * 100).toFixed(1) + "%";
    const val = el("v" + prefix + n);
    if (val) val.textContent = v.toFixed(2);
  }
}
// how she sees the person she is talking to, from the regard the affect engine keeps. The note
// only changes when a regard bucket flips: the system message is the KV-cache prefix, so every
// change re-reads the whole conversation
function regardVal(r, k) {
  if (!r) return 0;
  const v = Array.isArray(r) ? r[REGARD.indexOf(k)] : r[k];
  return Number(v) || 0;
}
function regardNote(r) {
  if (!r) return "";
  const parts = [];
  const fam = regardVal(r, "familiarity"), tr = regardVal(r, "trust"), re = regardVal(r, "respect");
  const af = regardVal(r, "affection"), fe = regardVal(r, "fear");
  if (fam < 0.12) parts.push("you have only just met them");
  else if (fam < 0.4) parts.push("you have talked a few times");
  else parts.push("you know them well");
  if (fe > 0.15) parts.push("they make you uneasy");
  else if (tr < -0.15) parts.push("you do not trust them");
  else if (tr > 0.15) parts.push("you trust them");
  if (re > 0.15) parts.push("you respect them");
  else if (re < -0.15) parts.push("you think little of them");
  if (af > 0.15) parts.push("you are fond of them");
  else if (af < -0.15) parts.push("they get on your nerves");
  return "About the person you are talking to: " + parts.join("; ") + ".";
}
function systemMessage() {
  return selfNote || "";
}
function applySelfNote(note) {
  if (note === selfNote) return;
  selfNote = note;
  history[0] = { role: "system", content: systemMessage() };
}

async function refreshConfig() {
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
    setBars(REGARD, "reg-", a.regard, true);
    applySelfNote(regardNote(a.regard));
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
  el("stop").disabled = false;
  const userEl = addMsg("user", text);
  history.push({ role: "user", content: text });
  const bot = addMsg("bot", "thinking...");
  abortCtl = new AbortController();
  let stopped = false;
  try {
    const r = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: history, stream: false }),
      signal: abortCtl.signal,
    });
    const j = await r.json();
    if (j.error) {
      stopped = (j.error.message === "cancelled");
      bot.textContent = stopped ? "(stopped)" : ("error: " + (j.error.message || JSON.stringify(j.error)));
    } else {
      const m = j.choices[0].message;
      bot.textContent = "";
      if (DEBUG && m.reasoning_content) {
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
    stopped = (e && e.name === "AbortError");
    bot.textContent = stopped ? "(stopped)" : ("request failed: " + e);
  }
  if (stopped) {
    // a stopped turn never happened: take both bubbles out, drop the question from the
    // history and put it back in the box (the server rolls its affect state back too)
    userEl.remove();
    bot.remove();
    history.pop();
    if (!el("input").value) el("input").value = text;
  }
  abortCtl = null;
  busy = false;
  el("send").disabled = false;
  el("stop").disabled = true;
  el("log").scrollTop = el("log").scrollHeight;
  refreshAffect();
  // the server notices the dropped connection a moment later and puts its state back
  if (stopped) setTimeout(refreshAffect, 1500);
}
async function cancelSend() {
  if (!busy) return;
  el("stop").disabled = true;
  try { await fetch("/api/cancel", { method: "POST" }); } catch (e) {}
  if (abortCtl) abortCtl.abort();
}
function resetChat() {
  history = [{ role: "system", content: systemMessage() }];
  el("log").innerHTML = "";
  refreshAffect();
}
el("input").addEventListener("keydown", (e) => {
  // Enter sends; holding Ctrl (or Shift) gives a new line
  if (e.key === "Enter" && !e.ctrlKey && !e.metaKey && !e.shiftKey) { e.preventDefault(); send(); }
});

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

    def _identity_auth_ok(self) -> bool:
        password = (self.cfg.get("api_password") or "").strip()
        if not password:
            return True
        auth = self.headers.get("Authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("X-Api-Password", "").strip()
        return hmac.compare_digest(token, password)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            html = (INDEX_HTML
                    .replace("__EMOTIONS__", json.dumps(EMOTIONS))
                    .replace("__CHEMICALS__", json.dumps(CHEMICALS))
                    .replace("__DEBUG__", json.dumps(bool(self.cfg.get("debug")))))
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
            code, body = http_json(self.cfg["server_url"] + "/health", timeout=10,
                                   api_key=self.cfg.get("api_key"))
            self._send(code, body.encode())
            return
        if path == "/api/affect":
            code, body = http_json(self.cfg["server_url"] + "/affect", timeout=10,
                                   api_key=self.cfg.get("api_key"))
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
        if path == "/api/identity":
            if not self._identity_auth_ok():
                self._send(401, b'{"error":"API password required"}')
                return
            fn = self.cfg.get("identity_get")
            if fn is None:
                self._send(503, b'{"error":"identity API unavailable"}')
                return
            code, data = fn()
            self._send(code, json.dumps(data).encode())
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
            prompt = self.cfg.get("identity_prompt") or ""
            if prompt and isinstance(payload, dict):
                msgs = payload.get("messages")
                if not isinstance(msgs, list):
                    msgs = []
                extra = ""
                if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
                    extra = str(msgs[0].get("content") or "")
                    msgs = msgs[1:]
                sys_content = prompt + (("\n" + extra) if extra else "")
                payload["messages"] = [{"role": "system", "content": sys_content}] + msgs
            code, body = chat_json(self.cfg["server_url"] + "/v1/chat/completions", payload,
                                   api_key=self.cfg.get("api_key"))
            self._send(code, body.encode())
            return
        if path == "/api/cancel":
            self._send(200, json.dumps({"ok": True, "stopped": chat_cancel()}).encode())
            return
        if path == "/api/affect":
            code, body = http_json(self.cfg["server_url"] + "/affect", json.loads(raw.decode("utf-8")) if raw else {},
                                   method="POST", api_key=self.cfg.get("api_key"))
            self._send(code, body.encode())
            return
        if path == "/api/identity":
            if not self._identity_auth_ok():
                self._send(401, b'{"error":"API password required"}')
                return
            try:
                patch = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception:
                self._send(400, b'{"error":"bad json"}')
                return
            fn = self.cfg.get("identity_update")
            if fn is None:
                self._send(503, b'{"error":"identity API unavailable"}')
                return
            code, data = fn(patch)
            self._send(code, json.dumps(data).encode())
            return
        if path == "/api/quit":
            self._send(200, b'{"ok":true}')
            threading.Thread(target=self.cfg["quit"], daemon=True).start()
            return
        self._send(404, b'{"error":"not found"}')
