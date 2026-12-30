# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""Local configure page served on http://127.0.0.1:8076/."""

from __future__ import annotations

import hmac
import json
from http.server import BaseHTTPRequestHandler

CONFIG_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AiEngine Configure</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #0d1218;
    --panel: #151d26;
    --panel-2: #111820;
    --border: #263544;
    --text: #dbe6f1;
    --muted: #8ba0b4;
    --accent: #4e9af1;
    --accent-2: #2f6ea8;
    --ok: #72c58a;
    --err: #e58b8b;
    --radius: 10px;
  }
  * { box-sizing: border-box; }
  body { margin: 0; min-height: 100vh; background: var(--bg); color: var(--text);
         font-family: ui-monospace, Consolas, "Segoe UI Mono", monospace; }
  header { position: sticky; top: 0; z-index: 10; display: flex; gap: 14px; align-items: center;
           flex-wrap: wrap; padding: 12px 20px; background: rgba(13,18,24,.94);
           border-bottom: 1px solid var(--border); backdrop-filter: blur(8px); }
  .brand { display: flex; align-items: center; gap: 10px; margin-right: auto; }
  .brand .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--accent);
                box-shadow: 0 0 12px var(--accent); }
  .brand h1 { font-size: 15px; margin: 0; letter-spacing: .02em; }
  .pill { font-size: 11px; padding: 4px 9px; border-radius: 999px; border: 1px solid var(--border);
          color: var(--muted); background: var(--panel-2); }
  .pill.ok { color: var(--ok); border-color: #2d5a3d; }
  .pill.warn { color: #d8b46a; border-color: #5b4a28; }
  .pw { display: flex; gap: 8px; align-items: center; }
  .pw input { width: 190px; }
  .pw button { padding: 6px 10px; }
  main { max-width: 1120px; margin: 0 auto; padding: 18px 20px 48px; }
  .tabs { display: flex; gap: 6px; margin-bottom: 16px; border-bottom: 1px solid var(--border);
          padding-bottom: 10px; flex-wrap: wrap; }
  .tab-btn { background: transparent; color: var(--muted); border: 1px solid transparent;
             border-radius: 8px; padding: 8px 14px; cursor: pointer; font: inherit; font-size: 12px; }
  .tab-btn:hover { color: var(--text); background: var(--panel); }
  .tab-btn.active { color: var(--text); background: var(--panel); border-color: var(--border); }
  .tab { display: none; }
  .tab.active { display: block; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
          padding: 16px; margin-bottom: 14px; }
  .card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px;
               flex-wrap: wrap; margin-bottom: 12px; }
  .card h2 { font-size: 13px; margin: 0; color: #b5c8da; letter-spacing: .03em; text-transform: uppercase; }
  .card p.desc { margin: 4px 0 0; font-size: 11px; color: var(--muted); line-height: 1.45; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }
  .grid.two { grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); }
  .field label { display: block; font-size: 11px; color: #a9bdce; margin: 0 0 4px; }
  .field .hint { font-size: 10px; color: #71879a; margin: 4px 0 0; line-height: 1.4; }
  input, textarea, select {
    width: 100%; background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 8px 9px; font: inherit; font-size: 12px; outline: none;
  }
  input:focus, textarea:focus { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(78,154,241,.18); }
  textarea { min-height: 260px; resize: vertical; line-height: 1.5; tab-size: 2; }
  button { background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
           border-radius: 7px; padding: 7px 12px; cursor: pointer; font: inherit; font-size: 12px; }
  button:hover { border-color: #3c5470; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #07111c; font-weight: 600; }
  button.primary:hover { background: #67acf7; }
  button.secondary { background: var(--panel-2); }
  button:disabled { opacity: .55; cursor: default; }
  .actions { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-top: 14px; }
  .msg { font-size: 11px; color: var(--ok); }
  .msg.err { color: var(--err); }
  .chips { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 6px; }
  .chip { font-size: 10px; padding: 4px 8px; border-radius: 999px; border: 1px solid var(--border);
          background: var(--panel-2); color: var(--muted); cursor: pointer; user-select: none; }
  .chip.on { color: #b9dcff; border-color: #356a9d; background: #14283b; }
  .traits { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 10px; }
  .trait-row { display: grid; grid-template-columns: 90px 1fr 42px; gap: 8px; align-items: center;
               background: var(--panel-2); border: 1px solid var(--border); border-radius: 7px; padding: 6px 9px; }
  .trait-row input[type=range] { padding: 0; accent-color: var(--accent); border: 0; box-shadow: none; }
  .trait-row .val { text-align: right; font-size: 11px; color: var(--muted); }
  .note { font-size: 11px; color: var(--muted); line-height: 1.45; margin-top: 10px; }
  .kbd-list { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }
  .kbd { font-size: 10px; padding: 3px 7px; border-radius: 6px; background: var(--panel-2);
         border: 1px solid var(--border); color: #9fb5c9; }
  .toast-wrap { position: fixed; right: 16px; bottom: 16px; display: flex; flex-direction: column;
                gap: 8px; z-index: 40; }
  .toast { background: var(--panel); border: 1px solid var(--border); border-left: 3px solid var(--accent);
           border-radius: 8px; padding: 9px 12px; font-size: 11px; color: var(--text);
           box-shadow: 0 8px 24px rgba(0,0,0,.35); max-width: 360px; }
  .toast.err { border-left-color: var(--err); }
  @media (max-width: 640px) {
    header { padding: 10px 12px; }
    main { padding: 14px 12px 40px; }
    .pw input { width: 140px; }
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="dot"></span>
    <h1>AiEngine Configure</h1>
  </div>
  <span id="statusPill" class="pill">connecting...</span>
  <div class="pw">
    <input id="pw" type="password" autocomplete="off" placeholder="API password (if set)">
    <button class="secondary" onclick="reloadAll()">Refresh</button>
  </div>
</header>

<main>
  <nav class="tabs">
    <button class="tab-btn active" data-tab="identity" onclick="showTab('identity')">Identity</button>
    <button class="tab-btn" data-tab="engine" onclick="showTab('engine')">Engine config</button>
    <button class="tab-btn" data-tab="share" onclick="showTab('share')">Worker share</button>
  </nav>

  <div id="tab-identity" class="tab active">
    <div class="card">
      <div class="card-head">
        <div>
          <h2>Identity</h2>
          <p class="desc">Persona stored in <code>data/identity.json</code>. Randomize a starting point, then change anything you like.</p>
        </div>
        <div class="actions" style="margin:0">
          <button class="secondary" onclick="randomIdentity()">🎲 Randomize</button>
          <button class="primary" onclick="saveIdentity()">Save identity</button>
        </div>
      </div>

      <h3 style="font-size:11px;color:#8ba0b4;margin:4px 0 10px;text-transform:uppercase">Basics</h3>
      <div class="grid">
        <div class="field">
          <label>Name</label>
          <input id="id-name" list="dl-name" placeholder="Sofia Sandoval">
          <div class="hint">Full name; pick a suggestion or write your own.</div>
        </div>
        <div class="field">
          <label>Age (calculated from birthday)</label>
          <input id="id-age" type="number" min="1" max="120" placeholder="29" readonly>
          <div class="hint">Auto-calculated from Birthday — edit Birthday to change age.</div>
        </div>
        <div class="field">
          <label>Gender</label>
          <input id="id-gender" list="dl-gender" placeholder="female">
          <div class="hint">female, male, non-binary, or a custom label.</div>
        </div>
        <div class="field">
          <label>Birthday</label>
          <input id="id-birthday" placeholder="07-14-1997">
          <div class="hint">MM-DD-YYYY format.</div>
        </div>
        <div class="field">
          <label>Height (cm)</label>
          <input id="id-height_cm" type="number" min="1" placeholder="157">
          <div class="hint">Number in centimetres.</div>
        </div>
        <div class="field">
          <label>Weight (kg)</label>
          <input id="id-weight_kg" type="number" min="1" placeholder="67">
          <div class="hint">Number in kilograms.</div>
        </div>
        <div class="field">
          <label>City</label>
          <input id="id-city" list="dl-city" placeholder="Ghent">
          <div class="hint">City or town; pick one or type custom.</div>
        </div>
        <div class="field">
          <label>Occupation</label>
          <input id="id-occupation" list="dl-occupation" placeholder="bakery owner">
          <div class="hint">Job / role; suggestion or custom text.</div>
        </div>
        <div class="field">
          <label>Pets</label>
          <input id="id-pets" list="dl-pets" placeholder="two budgies, Pip and Squeak">
          <div class="hint">Free text, or “no pets”.</div>
        </div>
      </div>

      <div class="card" style="background:var(--panel-2);margin:14px 0 0">
        <div class="field">
          <label>Languages the persona understands</label>
          <input id="id-languages" list="dl-languages" placeholder="English,Swedish">
          <div class="hint">Comma separated. English → <code>data/en</code>, Swedish → <code>data/sv</code>, two or more → <code>data/multi</code>. Any other language is refused.</div>
          <div id="langChips" class="chips"></div>
        </div>
      </div>

      <h3 style="font-size:11px;color:#8ba0b4;margin:18px 0 10px;text-transform:uppercase">Family</h3>
      <div class="grid">
        <div class="field">
          <label>Mother</label>
          <input id="id-family-mother" list="dl-mother" placeholder="Ilse">
          <div class="hint">Name or short description.</div>
        </div>
        <div class="field">
          <label>Father</label>
          <input id="id-family-father" list="dl-father" placeholder="Hector">
          <div class="hint">Name or short description.</div>
        </div>
        <div class="field">
          <label>Siblings</label>
          <input id="id-family-siblings" list="dl-siblings" placeholder="a younger brother named Leo">
          <div class="hint">e.g. “an older sister named Ada” or “only child”.</div>
        </div>
        <div class="field">
          <label>Partner</label>
          <input id="id-family-partner" list="dl-partner" placeholder="single">
          <div class="hint">e.g. “single” or “married to Sasha for 6 years”.</div>
        </div>
      </div>

      <h3 style="font-size:11px;color:#8ba0b4;margin:18px 0 10px;text-transform:uppercase">Likes &amp; dislikes</h3>
      <div class="grid two">
        <div class="field">
          <label>Likes</label>
          <input id="id-likes" list="dl-likes" placeholder="long walks at dusk,mountain hikes,black coffee">
          <div class="hint">Comma separated short phrases (2–4 suggested).</div>
        </div>
        <div class="field">
          <label>Dislikes</label>
          <input id="id-dislikes" list="dl-dislikes" placeholder="being rushed,fluorescent lights">
          <div class="hint">Comma separated short phrases (1–3 suggested).</div>
        </div>
      </div>

      <h3 style="font-size:11px;color:#8ba0b4;margin:18px 0 10px;text-transform:uppercase">Traits</h3>
      <div id="traits" class="traits"></div>
      <div class="note">Each trait is −1.0 to 1.0. They seed the affect chemical baselines (cheerful raises serotonin, anxious raises cortisol, calm raises GABA, etc.).</div>
      <div class="actions">
        <button class="primary" onclick="saveIdentity()">Save identity</button>
        <span id="id-msg" class="msg"></span>
      </div>
      <div class="note">Saving updates the prompt for new chats after reload. Changing languages needs a GuiStart.py restart so language data/table reload.</div>
    </div>
  </div>

  <div id="tab-engine" class="tab">
    <div class="card">
      <div class="card-head">
        <div>
          <h2>Engine config</h2>
          <p class="desc">Plain-text <code>config.AiEngine</code> at the repo root. Every launcher option is here.</p>
        </div>
        <button class="primary" onclick="saveText('engine')">Save engine config</button>
      </div>
      <div class="kbd-list">
        <span class="kbd">ctx_size</span><span class="kbd">ngl</span><span class="kbd">think_budget</span>
        <span class="kbd">beta</span><span class="kbd">temp_k</span><span class="kbd">probe</span>
        <span class="kbd">attn</span><span class="kbd">prime</span><span class="kbd">rebuild</span>
        <span class="kbd">no_gpu</span><span class="kbd">api_password</span><span class="kbd">configure_port</span>
      </div>
      <textarea id="engine-text" spellcheck="false" style="margin-top:12px"></textarea>
      <div class="actions">
        <button class="primary" onclick="saveText('engine')">Save engine config</button>
        <span id="engine-msg" class="msg"></span>
      </div>
      <div class="note">Changes apply on the next GuiStart.py restart.</div>
    </div>
  </div>

  <div id="tab-share" class="tab">
    <div class="card">
      <div class="card-head">
        <div>
          <h2>Worker share config</h2>
          <p class="desc">Plain-text <code>AiWorker/share.AiEngine</code>: ports, API key, SSH reverse tunnel.</p>
        </div>
        <button class="primary" onclick="saveText('share')">Save share config</button>
      </div>
      <textarea id="share-text" spellcheck="false"></textarea>
      <div class="actions">
        <button class="primary" onclick="saveText('share')">Save share config</button>
        <span id="share-msg" class="msg"></span>
      </div>
      <div class="note">Changes apply on the next GuiStart.py restart.</div>
    </div>
  </div>
</main>

<div id="toasts" class="toast-wrap"></div>

<script>
const TRAITS = ["cheerful", "calm", "anxious", "curious", "warm", "stubborn", "proud", "sad"];
let CHOICES = {};

function el(id) { return document.getElementById(id); }

function showTab(name) {
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.id === "tab-" + name));
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
}

function toast(text, err) {
  const d = document.createElement("div");
  d.className = "toast" + (err ? " err" : "");
  d.textContent = text;
  el("toasts").appendChild(d);
  setTimeout(() => d.remove(), 4200);
}

function headers() {
  const h = { "Content-Type": "application/json" };
  const pw = el("pw").value;
  if (pw) h["Authorization"] = "Bearer " + pw;
  return h;
}
function setMsg(id, text, err) {
  const e = el(id);
  e.textContent = text || "";
  e.className = "msg" + (err ? " err" : "");
  if (text) toast(text, err);
}
function splitList(v) {
  return (v || "").split(",").map(s => s.trim()).filter(Boolean);
}
async function readJson(r) {
  try { return await r.json(); } catch (e) { return {}; }
}
function addDatalist(id, values) {
  let dl = document.getElementById(id);
  if (!dl) {
    dl = document.createElement("datalist");
    dl.id = id;
    document.body.appendChild(dl);
  }
  dl.innerHTML = "";
  for (const v of (values || [])) {
    const o = document.createElement("option");
    o.value = v;
    dl.appendChild(o);
  }
}
function setupChoices(c) {
  CHOICES = c || {};
  const first = c.first_names || [];
  const last = c.last_names || [];
  const names = [];
  for (const f of first.slice(0, 12)) for (const l of last.slice(0, 8)) names.push(f + " " + l);
  addDatalist("dl-name", names);
  addDatalist("dl-gender", c.gender || []);
  addDatalist("dl-city", c.city || []);
  addDatalist("dl-occupation", c.occupation || []);
  addDatalist("dl-pets", c.pets || []);
  addDatalist("dl-mother", c.mother || []);
  addDatalist("dl-father", c.father || []);
  addDatalist("dl-siblings", c.siblings || []);
  addDatalist("dl-partner", c.partner || []);
  addDatalist("dl-languages", c.languages || []);
  addDatalist("dl-likes", c.likes || []);
  addDatalist("dl-dislikes", c.dislikes || []);
  renderLangChips();
}
function renderLangChips() {
  const root = el("langChips");
  if (!root) return;
  const current = splitList(el("id-languages").value).map(x => x.toLowerCase());
  root.innerHTML = "";
  for (const lang of (CHOICES.languages || [])) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip" + (current.includes(lang.toLowerCase()) ? " on" : "");
    b.textContent = lang;
    b.onclick = () => {
      const items = splitList(el("id-languages").value);
      const idx = items.findIndex(x => x.toLowerCase() === lang.toLowerCase());
      if (idx >= 0) items.splice(idx, 1); else items.push(lang);
      el("id-languages").value = items.join(",");
      renderLangChips();
    };
    root.appendChild(b);
  }
}
function buildTraitInputs() {
  const root = el("traits");
  root.innerHTML = "";
  for (const t of TRAITS) {
    const row = document.createElement("div");
    row.className = "trait-row";
    row.innerHTML = '<span>' + t + '</span>' +
      '<input id="id-trait-' + t + '" type="range" min="-1" max="1" step="0.01" value="0" ' +
      'oninput="setTraitVal(\'' + t + '\', this.value)">' +
      '<span class="val" id="trait-val-' + t + '">0.00</span>';
    root.appendChild(row);
  }
}
function setTraitVal(t, v) {
  el("trait-val-" + t).textContent = Number(v).toFixed(2);
}
function ageFromBirthday(text) {
  const s = (text || "").trim();
  let m = /^(\d{1,2})-(\d{1,2})-(\d{4})$/.exec(s);
  let y, mo, da;
  if (m) { mo = Number(m[1]); da = Number(m[2]); y = Number(m[3]); }
  else {
    m = /^(\d{4})-(\d{1,2})-(\d{1,2})$/.exec(s);
    if (!m) return null;
    y = Number(m[1]); mo = Number(m[2]); da = Number(m[3]);
  }
  const b = new Date(y, mo - 1, da);
  if (b.getFullYear() !== y || b.getMonth() !== mo - 1 || b.getDate() !== da) return null;
  const now = new Date();
  let age = now.getFullYear() - y;
  if (now.getMonth() + 1 < mo || (now.getMonth() + 1 === mo && now.getDate() < da)) age -= 1;
  return age >= 0 && age <= 150 ? age : null;
}
function syncAge() {
  const a = ageFromBirthday(el("id-birthday").value);
  if (a !== null) el("id-age").value = a;
}
function fillIdentity(j) {
  for (const k of ["name","age","gender","birthday","height_cm","weight_kg","city","occupation","pets"]) {
    el("id-" + k).value = j[k] !== undefined ? j[k] : "";
  }
  syncAge();
  el("id-languages").value = (j.languages || []).join(",");
  el("id-likes").value = (j.likes || []).join(",");
  el("id-dislikes").value = (j.dislikes || []).join(",");
  const fam = j.family || {};
  for (const k of ["mother","father","siblings","partner"]) {
    el("id-family-" + k).value = fam[k] !== undefined ? fam[k] : "";
  }
  const tr = j.traits || {};
  for (const t of TRAITS) {
    const v = tr[t] !== undefined ? Number(tr[t]) : 0;
    el("id-trait-" + t).value = v;
    setTraitVal(t, v);
  }
  renderLangChips();
}
function collectIdentity() {
  const out = {
    name: el("id-name").value.trim(),
    age: Number(el("id-age").value),
    gender: el("id-gender").value.trim(),
    birthday: el("id-birthday").value.trim(),
    height_cm: Number(el("id-height_cm").value),
    weight_kg: Number(el("id-weight_kg").value),
    city: el("id-city").value.trim(),
    occupation: el("id-occupation").value.trim(),
    pets: el("id-pets").value.trim(),
    languages: splitList(el("id-languages").value),
    likes: splitList(el("id-likes").value),
    dislikes: splitList(el("id-dislikes").value),
    family: {
      mother: el("id-family-mother").value.trim(),
      father: el("id-family-father").value.trim(),
      siblings: el("id-family-siblings").value.trim(),
      partner: el("id-family-partner").value.trim()
    },
    traits: {}
  };
  for (const t of TRAITS) out.traits[t] = Number(el("id-trait-" + t).value);
  return out;
}
async function loadIdentity() {
  setMsg("id-msg", "");
  const r = await fetch("/api/identity", { headers: headers() });
  const j = await readJson(r);
  if (!r.ok) { setMsg("id-msg", j.error || ("load failed (" + r.status + ")"), true); return false; }
  fillIdentity(j);
  return true;
}
async function randomIdentity() {
  setMsg("id-msg", "generating...");
  try {
    const r = await fetch("/api/identity/random", { headers: headers() });
    const j = await readJson(r);
    if (!r.ok) { setMsg("id-msg", j.error || ("random failed (" + r.status + ")"), true); return; }
    fillIdentity(j);
    setMsg("id-msg", "random loaded — edit anything, then Save identity");
  } catch (e) { setMsg("id-msg", "random failed: " + e, true); }
}
async function saveIdentity() {
  setMsg("id-msg", "saving...");
  try {
    const r = await fetch("/api/identity", {
      method: "POST", headers: headers(), body: JSON.stringify(collectIdentity())
    });
    const j = await readJson(r);
    if (!r.ok) { setMsg("id-msg", j.error || ("save failed (" + r.status + ")"), true); return; }
    fillIdentity(j);
    setMsg("id-msg", "saved");
  } catch (e) { setMsg("id-msg", "save failed: " + e, true); }
}
async function loadText(kind) {
  const url = kind === "engine" ? "/api/engine-config" : "/api/share-config";
  const r = await fetch(url, { headers: headers() });
  const j = await readJson(r);
  if (!r.ok) { setMsg(kind + "-msg", j.error || ("load failed (" + r.status + ")"), true); return; }
  el(kind + "-text").value = j.text || "";
  setMsg(kind + "-msg", "");
}
async function saveText(kind) {
  const url = kind === "engine" ? "/api/engine-config" : "/api/share-config";
  setMsg(kind + "-msg", "saving...");
  try {
    const r = await fetch(url, {
      method: "POST", headers: headers(), body: JSON.stringify({ text: el(kind + "-text").value })
    });
    const j = await readJson(r);
    if (!r.ok) { setMsg(kind + "-msg", j.error || ("save failed (" + r.status + ")"), true); return; }
    setMsg(kind + "-msg", "saved (restart GuiStart.py to apply)");
  } catch (e) { setMsg(kind + "-msg", "save failed: " + e, true); }
}
async function reloadAll() {
  const ok = await loadIdentity();
  await loadText("engine");
  await loadText("share");
  if (ok) setMsg("id-msg", "");
}
async function init() {
  buildTraitInputs();
  el("id-languages").addEventListener("input", renderLangChips);
  el("id-birthday").addEventListener("input", syncAge);
  try {
    const r = await fetch("/api/status");
    const j = await readJson(r);
    const pill = el("statusPill");
    if (j.auth_required) {
      pill.textContent = "API password required";
      pill.className = "pill warn";
    } else {
      pill.textContent = "local · no password";
      pill.className = "pill ok";
    }
  } catch (e) {}
  try {
    const rc = await fetch("/api/choices");
    setupChoices(await readJson(rc));
  } catch (e) {}
  await reloadAll();
}
init();
</script>
</body>
</html>
"""


class ConfigHandler(BaseHTTPRequestHandler):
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

    def _auth_ok(self) -> bool:
        password = (self.cfg.get("api_password") or "").strip()
        if not password:
            return True
        auth = self.headers.get("Authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("X-Api-Password", "").strip()
        return hmac.compare_digest(token, password)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/configure", "/index.html"):
            self._send(200, CONFIG_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/status":
            self._send(200, json.dumps({
                "auth_required": bool((self.cfg.get("api_password") or "").strip()),
            }).encode("utf-8"))
            return
        if path == "/api/choices":
            self._send(200, json.dumps(self.cfg.get("identity_choices") or {}).encode("utf-8"))
            return
        if path == "/api/identity/random":
            fn = self.cfg.get("identity_random")
            if fn is None:
                self._send(503, b'{"error":"not available"}')
                return
            try:
                code, data = fn()
            except Exception as e:
                code, data = 500, {"error": str(e)}
            self._send(code, json.dumps(data).encode("utf-8"))
            return
        if path in ("/api/identity", "/api/engine-config", "/api/share-config"):
            if not self._auth_ok():
                self._send(401, b'{"error":"password required"}')
                return
            if path == "/api/identity":
                fn = self.cfg.get("identity_get")
            elif path == "/api/engine-config":
                fn = self.cfg.get("engine_get")
            else:
                fn = self.cfg.get("share_get")
            if fn is None:
                self._send(503, b'{"error":"not available"}')
                return
            try:
                code, data = fn()
            except Exception as e:
                code, data = 500, {"error": str(e)}
            self._send(code, json.dumps(data).encode("utf-8"))
            return
        self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        raw = self._read_body()
        if path in ("/api/identity", "/api/engine-config", "/api/share-config"):
            if not self._auth_ok():
                self._send(401, b'{"error":"password required"}')
                return
            try:
                payload = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception:
                self._send(400, b'{"error":"bad json"}')
                return
            if path == "/api/identity":
                fn = self.cfg.get("identity_update")
            elif path == "/api/engine-config":
                fn = self.cfg.get("engine_update")
            else:
                fn = self.cfg.get("share_update")
            if fn is None:
                self._send(503, b'{"error":"not available"}')
                return
            try:
                code, data = fn(payload)
            except ValueError as e:
                code, data = 400, {"error": str(e)}
            except Exception as e:
                code, data = 500, {"error": str(e)}
            self._send(code, json.dumps(data).encode("utf-8"))
            return
        self._send(404, b'{"error":"not found"}')
