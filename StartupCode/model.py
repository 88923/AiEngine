"""Model discovery and Hugging Face download."""

import json
import urllib.request
from pathlib import Path

from .spec import ROOT, HF_DEFAULT_REPO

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
