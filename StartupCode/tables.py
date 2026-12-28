# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""Affect table discovery and build."""

import subprocess
import sys
from pathlib import Path

from .spec import ROOT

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


def _lexicon_newer(table: Path) -> bool:
    lex = ROOT / "data" / "lexicon.tsv"
    try:
        return lex.exists() and lex.stat().st_mtime > table.stat().st_mtime
    except OSError:
        return False


def ensure_table(model: Path, args) -> Path | None:
    t = find_table(model, args.table)
    if t is not None and not _lexicon_newer(t):
        return t
    script = ROOT / "scripts" / "build_affect_table.py"
    if args.no_table or not script.exists():
        return t
    # the builder needs numpy; try to install it if missing
    chk = subprocess.run([sys.executable, "-c", "import numpy"], capture_output=True)
    if chk.returncode != 0:
        print("[table] numpy missing, trying: pip install numpy")
        subprocess.run([sys.executable, "-m", "pip", "install", "--user", "numpy"])
    out = t if t is not None else model.with_suffix(".affect.bin")
    print("[table] building %s%s" % (out, " (lexicon changed)" if t is not None else ""))
    r = subprocess.run([sys.executable, str(script), "--model", str(model), "--out", str(out)])
    if r.returncode != 0 or not out.exists():
        print("[table] WARN: affect table build failed - the engine will run without a table")
        return None
    return out
