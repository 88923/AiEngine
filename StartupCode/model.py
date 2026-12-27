# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""Model discovery and Hugging Face download."""

import json
import urllib.request
from pathlib import Path

from .spec import ROOT, HF_DEFAULT_REPO, HF_DEFAULT_FILE

def find_local_model(explicit: str | None, prefer: str | None = None) -> Path | None:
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
    if prefer is not None:
        # the configured model is the one we want: anything else in models/ is not a substitute
        for m in models:
            if m.name.lower() == prefer.lower():
                return m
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
    # resume an interrupted download when the server supports ranges
    have = tmp.stat().st_size if tmp.exists() else 0
    headers = {"User-Agent": "AiEngine-GuiStart"}
    if have > 0:
        headers["Range"] = "bytes=%d-" % have
    req = urllib.request.Request(url, headers=headers)
    print("[model] downloading %s" % url)
    if have > 0:
        print("[model]   resuming at %.0f MB" % (have / 1e6))
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            if have > 0 and getattr(r, "status", r.getcode()) != 206:  # range ignored: start over
                have = 0
            total = int(r.headers.get("Content-Length") or 0) + have
            got = have
            last_print = got
            with open(tmp, "ab" if have > 0 else "wb") as f:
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
            if total and got < total:
                raise IOError("download truncated at %.0f of %.0f MB - run again to resume" % (got / 1e6, total / 1e6))
    except Exception:
        # keep the partial file: the next run resumes from it
        raise
    tmp.replace(dest)
    print("[model] saved", dest)


def ensure_model(args) -> Path:
    if args.model:
        return find_local_model(args.model)

    # the file the configured repo/quant resolves to
    prefer = args.hf_file
    if prefer is None and args.hf_repo == HF_DEFAULT_REPO and args.quant.lower() in HF_DEFAULT_FILE.lower():
        prefer = HF_DEFAULT_FILE

    m = find_local_model(None, prefer)
    if m is not None:
        return m

    if args.no_download:
        m = find_local_model(None)
        if m is not None:
            print("[model] %s is not in models/ and --no-download was given: using %s"
                  % (prefer or "the default model", m.name))
            return m
        raise SystemExit("no model found in ./models and --no-download was given - pass --model path/to/model.gguf")

    if prefer is not None:
        print("[model] %s not in models/ - downloading it (other models in models/ are ignored; "
              "pass --model to force one)" % prefer)
    fname = args.hf_file or prefer or hf_pick_file(args.hf_repo, args.quant)
    dest = ROOT / "models" / fname
    if dest.exists():
        return dest
    try:
        download_file("https://huggingface.co/%s/resolve/main/%s" % (args.hf_repo, fname), dest)
    except Exception as e:
        if args.hf_file or prefer != HF_DEFAULT_FILE:
            raise
        # the pinned default file is gone from the repo: fall back to whatever the quant resolves to
        print("[model] could not download %s (%s) - resolving %s from the repo instead"
              % (fname, e, args.quant))
        fname = hf_pick_file(args.hf_repo, args.quant)
        dest = ROOT / "models" / fname
        if dest.exists():
            return dest
        download_file("https://huggingface.co/%s/resolve/main/%s" % (args.hf_repo, fname), dest)
    return dest
