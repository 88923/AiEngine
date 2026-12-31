# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""GuiStart logic: parse args, build/download, start the server, serve the GUI."""

import argparse
import json
import os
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
from .proc import popen
from .gui import Handler
from .share import (load_share_config, start_ssh_forward, stop_ssh_forward,
                    ensure_share_file, share_file_path)
from .engineconfig import (load_engine_config, apply_engine_config,
                           read_config_text, save_config_text)
from .configpage import ConfigHandler
from . import langdata

sys.path.insert(0, str(ROOT / "scripts"))
try:
    import identity as identity_mod
except Exception:
    identity_mod = None

def main() -> int:
    ap = argparse.ArgumentParser(description="AiEngine launcher + affect GUI")
    ap.add_argument("--model", help="path to model gguf (default: pick from models/ or download)")
    ap.add_argument("--server", help="path to llama-server executable")
    ap.add_argument("--server-port", type=int, default=None, help="llama-server port (default: AiWorker/share.AiEngine or 8080)")
    ap.add_argument("--gui-port", type=int, default=None, help="GUI port (default: AiWorker/share.AiEngine or 8077)")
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
    ap.add_argument("--repeat-last-n", type=int, default=64, help="last n tokens considered by repetition penalties (0 = off)")
    ap.add_argument("--repeat-penalty", type=float, default=1.0, help="repetition penalty (1.0 = off)")
    ap.add_argument("--presence-penalty", type=float, default=0.0, help="presence repetition penalty (0.0 = off)")
    ap.add_argument("--frequency-penalty", type=float, default=0.0, help="frequency repetition penalty (0.0 = off)")
    ap.add_argument("--dry-multiplier", type=float, default=0.0, help="DRY repetition multiplier (0.0 = off)")
    ap.add_argument("--dry-base", type=float, default=1.75, help="DRY base")
    ap.add_argument("--dry-allowed-length", type=int, default=2, help="DRY allowed repetition length")
    ap.add_argument("--dry-penalty-last-n", type=int, default=64, help="DRY scan window (0 = off)")
    ap.add_argument("--attn", type=float, default=0.5, help="emotion -> attention salience bias strength (0 = off)")
    ap.add_argument("--attn-tau", type=float, default=0.0, help="recency decay of the attention bias in tokens (0 = flat)")
    ap.add_argument("--prime", type=int, default=48, help="KV priming prefix token budget (0 = off)")
    ap.add_argument("--prime-dir", default=None, help="directory with per-emotion priming texts (default: language folder under data/)")
    ap.add_argument("--think-openers", default=None, help="comma separated thinking openers ('' = no restriction, default = the built-in literary set)")
    ap.add_argument("--identity-attn", type=float, default=1.0, help="identity (self) attention bias strength: keeps her self-definition in mind (0 = off)")
    ap.add_argument("--no-identity-guard", action="store_true", help="disable the identity guard sampler (blocks the \"I am an AI / assistant / language model\" completions)")
    ap.add_argument("--api-password", default="", help="password for the configure page + /api/identity API (empty = no password; env AIENGINE_API_PASSWORD)")
    ap.add_argument("--configure-port", type=int, default=8076, help="local configure page port (0 = disabled; default 8076)")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--debug", action="store_true", help="show model thinking / debug details in the local GUI")
    ap.add_argument("--no-start-server", action="store_true", help="connect to an already running llama-server")
    ap.add_argument("--no-build", action="store_true", help="never build llama-server")
    ap.add_argument("--rebuild", action="store_true", help="force a rebuild of llama-server")
    ap.add_argument("--cache-reuse", type=int, default=0, help="minimum prompt-cache chunk size for KV reuse (0 = disabled)")
    ap.add_argument("--no-cuda", action="store_true", help="never enable CUDA in the build")
    ap.add_argument("--no-download", action="store_true", help="never download a model")
    ap.add_argument("--no-table", action="store_true", help="never build the affect table")
    ap.add_argument("--setup-only", action="store_true", help="build + model + table only, do not start")
    ap.add_argument("--hf-repo", default=HF_DEFAULT_REPO, help="Hugging Face repo for the model download")
    ap.add_argument("--hf-file", help="exact file name in --hf-repo (default: pick by --quant)")
    ap.add_argument("--quant", default="Q4_K_M", help="quant marker to pick the file (default Q4_K_M)")
    engine_cfg = load_engine_config()
    apply_engine_config(ap, engine_cfg)
    args = ap.parse_args()

    share_cfg = load_share_config()
    server_port = args.server_port if args.server_port is not None else share_cfg.server_port
    gui_port = args.gui_port if args.gui_port is not None else share_cfg.gui_port
    api_key = share_cfg.api_key.strip()
    server_bind_host = share_cfg.server_bind_host
    gui_bind_host = share_cfg.gui_bind_host
    if share_cfg.enabled:
        print("[share] API listening on %s:%d%s"
              % (server_bind_host, server_port, " (api_key required)" if api_key else " (NO api_key)"))
        if not api_key and server_bind_host not in ("127.0.0.1", "localhost"):
            print("[share] WARNING: API exposed to the network without api_key - anyone can connect")

    server_url = "http://127.0.0.1:%d" % server_port
    proc = None
    forward_proc = None
    ngl = 0 if args.no_gpu else args.ngl
    model = None
    table = None

    # human identity: generated once into data/identity.json
    idt = {}
    idt_prompt = "I am a helpful person."
    languages = ["English"]
    identity_prompt_file = ROOT / "data" / "identity_prompt.txt"
    if identity_mod is not None:
        try:
            idt = identity_mod.load_or_create()
            idt_prompt = identity_mod.prompt(idt)
            identity_prompt_file.parent.mkdir(parents=True, exist_ok=True)
            identity_prompt_file.write_text(idt_prompt + "\n", encoding="utf-8")
            if idt.get("languages"):
                languages = idt.get("languages")
            # identity temperament seeds the affect baseline (only when the state file is new)
            if args.state_file and not Path(args.state_file).exists():
                p = Path(args.state_file)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({"baselines": identity_mod.temperament_baselines(idt)}, indent=2), encoding="utf-8")
                print("[identity] %s; temperament written to %s" % (idt.get("name"), p))
        except Exception as e:
            print("[identity] failed: %s" % e)

    api_password = (args.api_password or os.environ.get("AIENGINE_API_PASSWORD", "")).strip()

    def identity_get():
        if identity_mod is None:
            return 503, {"error": "identity module unavailable"}
        try:
            return 200, identity_mod.load_or_create()
        except Exception as e:
            return 500, {"error": str(e)}

    def identity_update(patch):
        if identity_mod is None:
            return 503, {"error": "identity module unavailable"}
        if not isinstance(patch, dict):
            return 400, {"error": "expected JSON object"}
        try:
            current = identity_mod.load_or_create()
            updated = identity_mod.update_fields(current, patch)
            identity_mod.save(updated)
            prompt_text = identity_mod.prompt(updated)
            identity_prompt_file.parent.mkdir(parents=True, exist_ok=True)
            identity_prompt_file.write_text(prompt_text + "\n", encoding="utf-8")
            if "identity_prompt" in Handler.cfg:
                Handler.cfg["identity_prompt"] = prompt_text
            print("[identity] updated by API: %s" % updated.get("name"))
            return 200, updated
        except ValueError as e:
            return 400, {"error": str(e)}
        except Exception as e:
            return 500, {"error": str(e)}

    identity_choices = {
        "gender": ["female", "male", "non-binary"],
        "languages": ["English", "Swedish"],
        "traits": [],
    }
    if identity_mod is not None:
        try:
            identity_choices = {
                "first_names": list(getattr(identity_mod, "FIRST_NAMES", [])),
                "last_names": list(getattr(identity_mod, "LAST_NAMES", [])),
                "gender": ["female", "male", "non-binary"],
                "city": list(getattr(identity_mod, "CITIES", [])),
                "occupation": list(getattr(identity_mod, "JOBS", [])),
                "likes": list(getattr(identity_mod, "LIKES", [])),
                "dislikes": list(getattr(identity_mod, "DISLIKES", [])),
                "mother": list(getattr(identity_mod, "MOTHERS", [])),
                "father": list(getattr(identity_mod, "FATHERS", [])),
                "siblings": list(getattr(identity_mod, "SIBLINGS", [])),
                "partner": list(getattr(identity_mod, "PARTNERS", [])),
                "pets": list(getattr(identity_mod, "PETS", [])),
                "traits": list(getattr(identity_mod, "TRAITS", [])),
                "languages": ["English", "Swedish"],
            }
        except Exception:
            pass

    def identity_random():
        if identity_mod is None:
            return 503, {"error": "identity module unavailable"}
        try:
            return 200, identity_mod.generate()
        except Exception as e:
            return 500, {"error": str(e)}

    def engine_get():
        try:
            return 200, {"text": read_config_text()}
        except Exception as e:
            return 500, {"error": str(e)}

    def engine_update(payload):
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            return 400, {"error": "expected JSON object with text"}
        try:
            save_config_text(payload["text"])
        except ValueError as e:
            return 400, {"error": str(e)}
        return 200, {"ok": True, "note": "restart GuiStart.py to apply"}

    def share_get():
        try:
            p = ensure_share_file(quiet=True)
            return 200, {"text": p.read_text(encoding="utf-8")}
        except Exception as e:
            return 500, {"error": str(e)}

    def share_update(payload):
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            return 400, {"error": "expected JSON object with text"}
        try:
            p = share_file_path()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(payload["text"], encoding="utf-8")
        except Exception as e:
            return 500, {"error": str(e)}
        return 200, {"ok": True, "note": "restart GuiStart.py to apply"}

    lang_key = langdata.language_key(languages)
    if args.prime_dir is None:
        prime_dir = langdata.priming_dir(languages)
    elif args.prime_dir:
        prime_dir = Path(args.prime_dir)
        if not prime_dir.is_absolute():
            prime_dir = ROOT / prime_dir
    else:
        prime_dir = Path("")

    if not args.no_start_server:
        print("[lang] %s -> data/%s" % (", ".join(langdata.language_codes(languages)), lang_key))
        server_exe = Path(args.server) if args.server else ensure_server(args)
        model = ensure_model(args)
        table = ensure_table(model, args)
        # priming exemplars are plain data, written when missing
        if args.prime > 0 and prime_dir:
            ensure_priming(prime_dir, lang_key)
        # the probe needs the per-emotion direction vectors; build them on demand
        dirs = ensure_directions(model, args)
        if args.setup_only:
            print("[setup] done: server=%s model=%s table=%s dirs=%s" % (server_exe, model, table, dirs))
            return 0

        cmd = [str(server_exe), "-m", str(model),
               "--host", server_bind_host,
               "--port", str(server_port),
               "--ctx-size", str(args.ctx_size),
               "-ngl", str(ngl)]
        if identity_prompt_file.exists():
            cmd += ["--identity-prompt-file", str(identity_prompt_file)]
        if api_key:
            cmd += ["--api-key", api_key]
        if args.cache_reuse and args.cache_reuse > 0:
            cmd += ["--cache-reuse", str(args.cache_reuse)]
        cmd += [
            "--repeat-last-n", str(args.repeat_last_n),
            "--repeat-penalty", str(args.repeat_penalty),
            "--presence-penalty", str(args.presence_penalty),
            "--frequency-penalty", str(args.frequency_penalty),
            "--dry-multiplier", str(args.dry_multiplier),
            "--dry-base", str(args.dry_base),
            "--dry-allowed-length", str(args.dry_allowed_length),
            "--dry-penalty-last-n", str(args.dry_penalty_last_n),
        ]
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
            if args.prime > 0 and prime_dir and prime_dir.is_dir():
                cmd += ["--affect-prime", str(args.prime), "--affect-prime-dir", str(prime_dir)]
        if not args.no_identity_guard:
            cmd += ["--identity-guard"]
        if args.identity_attn > 0.0:
            cmd += ["--identity-attn", str(args.identity_attn)]
        if args.think_openers is not None:
            cmd += ["--identity-think-seed", args.think_openers]
        print("starting:", " ".join(cmd))
        proc = popen(cmd)
        wait_health(server_url, proc)
        print("llama-server ready at", server_url)
    else:
        print("using already running server at", server_url)

    forward_proc = start_ssh_forward(share_cfg, server_port)

    gui_url = "http://127.0.0.1:%d/" % gui_port
    httpd_holder: dict = {}

    def quit_all():
        try:
            httpd_holder["httpd"].shutdown()
        except Exception:
            pass

    Handler.cfg = {
        "server_url": server_url,
        "api_key": api_key,
        "api_password": api_password,
        "identity_get": identity_get,
        "identity_update": identity_update,
        "model": model.name if model is not None else "",
        "beta": args.beta,
        "temp_k": args.temp_k,
        "debug": args.debug,
        "quit": quit_all,
    }

    httpd = ThreadingHTTPServer((gui_bind_host, gui_port), Handler)
    httpd_holder["httpd"] = httpd
    print("GUI at", gui_url)

    configure_httpd = None
    if args.configure_port and args.configure_port > 0:
        try:
            ConfigHandler.cfg = {
                "api_password": api_password,
                "identity_get": identity_get,
                "identity_update": identity_update,
                "identity_choices": identity_choices,
                "identity_random": identity_random,
                "engine_get": engine_get,
                "engine_update": engine_update,
                "share_get": share_get,
                "share_update": share_update,
            }
            configure_httpd = ThreadingHTTPServer(("127.0.0.1", args.configure_port), ConfigHandler)
            threading.Thread(target=configure_httpd.serve_forever,
                             kwargs={"poll_interval": 0.25}, daemon=True).start()
            print("Configure page at http://127.0.0.1:%d/" % args.configure_port)
        except OSError as e:
            print("[configure] WARN: could not start configure page on port %s: %s"
                  % (args.configure_port, e))
            configure_httpd = None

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
        if configure_httpd is not None:
            try:
                configure_httpd.shutdown()
                configure_httpd.server_close()
            except Exception:
                pass
        stop_ssh_forward(forward_proc)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    return 0
