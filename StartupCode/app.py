# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""GuiStart logic: parse args, build/download, start the server, serve the GUI."""

import argparse
import json
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path

from .spec import ROOT, HF_DEFAULT_REPO
from .build import ensure_server
from .model import ensure_model
from .tables import ensure_table
from .assets import ensure_priming, ensure_directions
from .server import wait_health
from .gui import Handler

sys.path.insert(0, str(ROOT / "scripts"))
try:
    import identity as identity_mod
except Exception:
    identity_mod = None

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
    ap.add_argument("--dirs", default="directions", help="directory with per-emotion direction vectors ('' = off)")
    ap.add_argument("--probe", type=float, default=8.0, help="hidden-state probe readout strength (0 = off, builds the direction vectors on demand)")
    ap.add_argument("--think-budget", type=int, default=512, help="max tokens the model may spend thinking before it answers (-1 = unlimited, 0 = no thinking)")
    ap.add_argument("--attn", type=float, default=0.5, help="emotion -> attention salience bias strength (0 = off)")
    ap.add_argument("--attn-tau", type=float, default=0.0, help="recency decay of the attention bias in tokens (0 = flat)")
    ap.add_argument("--prime", type=int, default=48, help="KV priming prefix token budget (0 = off)")
    ap.add_argument("--prime-dir", default="data/priming", help="directory with per-emotion priming texts")
    ap.add_argument("--think-openers", default=None, help="comma separated thinking openers ('' = no restriction, default = the built-in literary set)")
    ap.add_argument("--identity-attn", type=float, default=1.0, help="identity (self) attention bias strength: keeps her self-definition in mind (0 = off)")
    ap.add_argument("--no-identity-guard", action="store_true", help="disable the identity guard sampler (blocks the \"I am an AI / assistant / language model\" completions)")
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
        # priming exemplars are plain data, written when missing
        if args.prime > 0:
            ensure_priming(args.prime_dir)
        # the probe needs the per-emotion direction vectors; build them on demand
        dirs = ensure_directions(model, args)
        if args.setup_only:
            print("[setup] done: server=%s model=%s table=%s dirs=%s" % (server_exe, model, table, dirs))
            return 0

        cmd = [str(server_exe), "-m", str(model),
               "--port", str(args.server_port),
               "--ctx-size", str(args.ctx_size),
               "-ngl", str(ngl)]
        if args.think_budget >= 0:
            cmd += ["--reasoning-budget", str(args.think_budget)]
        if args.beta != 0.0:
            cmd += ["--affect-beta", str(args.beta), "--affect-temp", str(args.temp_k),
                    "--affect-gain", str(args.gain), "--affect-clamp", str(args.clamp)]
            if args.length:
                cmd += ["--affect-length", str(args.length)]
            if args.state_file:
                cmd += ["--affect-state", args.state_file]
            if table:
                cmd += ["--affect-table", str(table)]
            dirs_dir = ROOT / args.dirs
            if args.dirs and args.probe > 0.0 and dirs_dir.is_dir() and any(dirs_dir.glob("*.gguf")):
                cmd += ["--affect-dirs", str(dirs_dir), "--affect-probe", str(args.probe)]
            if args.attn > 0.0 and table:
                cmd += ["--affect-attn", str(args.attn)]
                if args.attn_tau > 0.0:
                    cmd += ["--affect-attn-tau", str(args.attn_tau)]
            if args.prime > 0 and args.prime_dir and (ROOT / args.prime_dir).is_dir():
                cmd += ["--affect-prime", str(args.prime), "--affect-prime-dir", str(ROOT / args.prime_dir)]
        if not args.no_identity_guard:
            cmd += ["--identity-guard"]
        if args.identity_attn > 0.0:
            cmd += ["--identity-attn", str(args.identity_attn)]
        if args.think_openers is not None:
            cmd += ["--identity-think-seed", args.think_openers]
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
